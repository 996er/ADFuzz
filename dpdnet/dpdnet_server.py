#!/usr/bin/env python3
"""
DPDNET v2 Adaptive Execution Admission Server.
Implements sliding-window path profiling, delimiter-preserving head-tail
sequence encoding, lightweight 3-block 2D-CNN (and non-neural FreqHash
baseline), starvation-free reliability gating with protected novelty anchors
and epsilon-probing, novelty cooldown, and budgeted JS-divergence online
adaptation.
"""

import collections
import hashlib
import json
import math
import mmap
import os
import random
import signal
import struct
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# Shared-memory command codes (must match aicommon.h)
CMD_IDLE = 0
CMD_SCORE = 1
CMD_FEEDBACK = 2
CMD_SHUTDOWN = 9
CMD_READY = 10

DECISION_RUN = 0
DECISION_SKIP = 1
DECISION_PROBE = 2

HEADER_FMT = "<IIIIIIIIQQIIII"
HEADER_SIZE = struct.calcsize(HEADER_FMT)
assert HEADER_SIZE == 64
MAX_DATA_SIZE = 65536


def encode_sequence(raw: bytes, byte_budget: int = 1024) -> np.ndarray:
    """Head-tail fixed-budget byte encoding (L = H * W = 1024)."""
    n = len(raw)
    out = np.zeros(byte_budget, dtype=np.uint8)
    if n == 0:
        return out
    arr = np.frombuffer(raw, dtype=np.uint8)
    if n <= byte_budget:
        out[:n] = arr
    else:
        half = byte_budget // 2
        out[:half] = arr[:half]
        out[half:] = arr[-half:]
    return out


class DPDNetCNN(nn.Module):
    """Lightweight 3-block 2D-CNN (<0.03M params) for 32x32 byte matrices."""

    def __init__(self, c1: int = 16, c2: int = 32, c3: int = 64, hidden: int = 64):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, c1, kernel_size=3, padding=1),
            nn.GroupNorm(4, c1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(c1, c2, kernel_size=3, padding=1),
            nn.GroupNorm(4, c2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(c2, c3, kernel_size=3, padding=1),
            nn.GroupNorm(8, c3),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(c3, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x)).squeeze(-1)


class FreqHashDetector:
    """Non-neural baseline: head/tail & 4-gram frequency lookup under same gate."""

    def __init__(self):
        self.full_stats = {}
        self.gram_stats = {}
        self.head_stats = {}

    @staticmethod
    def _keys(enc_u8: np.ndarray):
        b = enc_u8.tobytes()
        nz = int(np.count_nonzero(enc_u8))
        len_bucket = nz // 64
        k_full = (len_bucket, hashlib.blake2b(b[:64], digest_size=8).digest(),
                  hashlib.blake2b(b[-64:], digest_size=8).digest())
        k_head = hashlib.blake2b(b[:32], digest_size=8).digest()
        # Extract up to 16 4-gram tokens from prefix for structural hash
        grams = sorted({b[i:i + 4] for i in range(0, min(252, len(b) - 3), 4)})[:16]
        k_gram = hashlib.blake2b(b"".join(grams), digest_size=8).digest()
        return k_full, k_gram, k_head

    def fit(self, X_u8: np.ndarray, y: np.ndarray):
        self.full_stats.clear()
        self.gram_stats.clear()
        self.head_stats.clear()
        for enc, label in zip(X_u8, y):
            kf, kg, kh = self._keys(enc)
            lab = int(label)
            for tbl, k in ((self.full_stats, kf), (self.gram_stats, kg), (self.head_stats, kh)):
                pos, tot = tbl.get(k, (0, 0))
                tbl[k] = (pos + lab, tot + 1)

    def score_one(self, enc_u8: np.ndarray) -> float:
        kf, kg, kh = self._keys(enc_u8)
        for tbl, k in ((self.full_stats, kf), (self.gram_stats, kg), (self.head_stats, kh)):
            st = tbl.get(k)
            if st is not None and st[1] >= 3:
                return (st[0] + 0.5) / (st[1] + 1.0)
        return 0.0

    def score_batch(self, X_u8: np.ndarray) -> np.ndarray:
        return np.array([self.score_one(x) for x in X_u8], dtype=np.float32)


class DPDNetEngine:
    def __init__(self, out_dir: str, mode: str, device_pref: str):
        self.out_dir = out_dir
        self.mode = mode  # full | no_adapt | no_gate | no_cooldown | freqhash
        self.start_wall = time.monotonic()

        # Hyperparameters (aligned 1-to-1 with paper Table 1)
        self.H = int(os.environ.get("DPDNET_H", "32"))
        self.W = int(os.environ.get("DPDNET_W", "32"))
        self.L = self.H * self.W
        self.N_warm = int(os.environ.get("DPDNET_WARMUP", "2000"))
        self.N_w = int(os.environ.get("DPDNET_WINDOW", "4000"))
        self.alpha = float(os.environ.get("DPDNET_ALPHA", "0.60"))
        self.K = int(os.environ.get("DPDNET_TOPK", "10"))
        self.tau_h = float(os.environ.get("DPDNET_TAU_H", "0.20"))
        self.tau_cov = float(os.environ.get("DPDNET_TAU_COV", "0.01"))
        self.tau_state = float(os.environ.get("DPDNET_TAU_STATE", "0.01"))
        self.tau_on = float(os.environ.get("DPDNET_TAU_ON", "0.75"))
        self.tau_cool = (
            self.tau_on if mode == "no_cooldown"
            else float(os.environ.get("DPDNET_TAU_COOL", "0.90"))
        )
        self.N_cool = int(os.environ.get("DPDNET_N_COOL", "200"))
        self.tau_prec = float(os.environ.get("DPDNET_TAU_PREC", "0.85"))
        self.tau_fpr = float(os.environ.get("DPDNET_TAU_FPR", "0.10"))
        self.epsilon = float(os.environ.get("DPDNET_EPSILON", "0.05"))
        self.m_min = int(os.environ.get("DPDNET_M_MIN", "10"))
        self.M_nov = int(os.environ.get("DPDNET_M_NOV", "512"))
        self.tau_js = float(os.environ.get("DPDNET_TAU_JS", "0.20"))
        self.N_retrain = int(os.environ.get("DPDNET_N_RETRAIN", "5000"))
        self.beta_max = float(os.environ.get("DPDNET_BETA_MAX", "0.10"))
        self.M_train = int(os.environ.get("DPDNET_M_TRAIN", "4096"))
        self.omega_nov = float(os.environ.get("DPDNET_OMEGA_NOV", "2.0"))
        self.lr = float(os.environ.get("DPDNET_LR", "0.002"))
        self.init_epochs = int(os.environ.get("DPDNET_INIT_EPOCHS", "15"))
        self.inc_epochs = int(os.environ.get("DPDNET_INC_EPOCHS", "8"))
        self.batch_size = int(os.environ.get("DPDNET_BATCH", "64"))

        # Device configuration
        if device_pref == "cpu" or not torch.cuda.is_available() or mode == "freqhash":
            self.device = torch.device("cpu")
            torch.set_num_threads(1)
            try:
                torch.set_num_interop_threads(1)
            except RuntimeError:
                pass
        else:
            self.device = torch.device("cuda")

        # Model setup
        self.is_trained = False
        if self.mode == "freqhash":
            self.hash_model = FreqHashDetector()
            self.cnn = None
            self.optimizer = None
            self.param_count = 0
        else:
            self.hash_model = None
            self.cnn = DPDNetCNN().to(self.device)
            self.optimizer = torch.optim.Adam(self.cnn.parameters(), lr=self.lr)
            self.param_count = sum(p.numel() for p in self.cnn.parameters())

        # State buffers
        self.window = collections.deque(maxlen=self.N_w)  # (enc_u8, path_hash, novelty, new_cov, new_state, exec_us)
        self.V_nov = collections.deque(maxlen=self.M_nov)  # (enc_u8, path_hash)
        self.V_nov_scores = collections.deque(maxlen=self.M_nov)  # cached float scores under current theta_t
        self.V_eval = collections.deque(maxlen=400)  # (score, path_hash, novelty)

        self.H_t = set()
        self.Q_t = {}
        self.P_t = {}
        self.d_t = 0
        self.k_t = 0
        self.h_t = 0.0
        self.r_cov = 1.0
        self.r_state = 1.0
        self.prec_hf_on = 0.0
        self.fpr_n_on = 1.0
        self.prec_hf_cool = 0.0
        self.fpr_n_cool = 1.0
        self.d_on = False
        self.d_cool = False
        self.js_div = 0.0
        self.val_score_p90 = 0.0
        self.val_score_max = 0.0

        self.active_mode = "WARMUP"
        self.cooldown_rem = 0
        self.execs_total = 0
        self.execs_since_train = 0

        # Telemetry counters
        self.rng = random.Random(42)
        self.candidates_gen = 0
        self.candidates_skip = 0
        self.candidates_run = 0
        self.probe_count = 0
        self.probe_exec_us_sum = 0
        self.all_exec_us_sum = 0
        self.cum_train_sec = 0.0
        self.cum_py_infer_sec = 0.0
        self.cum_c_ipc_infer_sec = 0.0
        self.cum_profile_sec = 0.0
        self.retrain_count = 0
        self.mode_counts = {"WARMUP": 0, "OFF": 0, "ON": 0, "COOLDOWN": 0}
        self.last_flush_wall = self.start_wall
        self.last_stats_exec = 0

    def _recompute_window_stats(self):
        t0 = time.perf_counter()
        n = len(self.window)
        if n == 0:
            return
        counts = collections.Counter(rec[1] for rec in self.window)
        self.d_t = len(counts)
        sorted_paths = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))

        # Eq. (2): dynamic head region H_t
        target_mass = self.alpha * n
        cum = 0
        head = set()
        for p, cnt in sorted_paths:
            head.add(p)
            cum += cnt
            if cum >= target_mass:
                break
        self.H_t = head
        self.k_t = len(head)

        # Eq. (7): fixed top-K concentration h_t
        k_eff = min(self.K, self.d_t)
        self.h_t = sum(cnt for _, cnt in sorted_paths[:k_eff]) / float(n)

        # Eq. (6): progress rates
        cov_sum = sum(rec[3] for rec in self.window)
        state_sum = sum(rec[4] for rec in self.window)
        self.r_cov = cov_sum / float(n)
        self.r_state = state_sum / float(n)

        # Current empirical distribution P_t
        self.P_t = {p: cnt / float(n) for p, cnt in counts.items()}
        if self.Q_t:
            self.js_div = self._compute_js(self.P_t, self.Q_t)
        self.cum_profile_sec += (time.perf_counter() - t0)

    @staticmethod
    def _compute_js(P: dict, Q: dict) -> float:
        """Eq. (11): base-2 Jensen-Shannon divergence in [0, 1]."""
        keys = set(P.keys()) | set(Q.keys())
        js = 0.0
        for k in keys:
            p = P.get(k, 0.0)
            q = Q.get(k, 0.0)
            m = 0.5 * (p + q)
            if p > 0.0:
                js += 0.5 * p * math.log2(p / m)
            if q > 0.0:
                js += 0.5 * q * math.log2(q / m)
        return max(0.0, min(1.0, js))

    def _eval_validation(self, tau: float):
        """Eq. (8): Prec_HF on V_eval and FPR_N on protected V_nov."""
        n_nov = len(self.V_nov_scores)
        if n_nov == 0 or not self.is_trained:
            return False, 0.0, 1.0
        fpr_n = sum(1 for sc in self.V_nov_scores if sc >= tau) / float(n_nov)

        pred_pos = 0
        true_pos = 0
        H = self.H_t
        for sc, ph, nov in self.V_eval:
            if sc >= tau:
                pred_pos += 1
                if (ph in H) and (nov == 0):
                    true_pos += 1
        if pred_pos < self.m_min:
            return False, 0.0, fpr_n
        prec_hf = true_pos / float(pred_pos)
        return True, prec_hf, fpr_n

    def _refresh_validation_metrics(self):
        self.d_on, self.prec_hf_on, self.fpr_n_on = self._eval_validation(self.tau_on)
        self.d_cool, self.prec_hf_cool, self.fpr_n_cool = self._eval_validation(self.tau_cool)

    def _gate_allows(self, tau: float) -> bool:
        if not self.is_trained:
            return False
        if self.mode == "no_gate":
            return True
        plateau = (self.r_cov <= self.tau_cov) and (self.r_state <= self.tau_state)
        conc = self.h_t >= self.tau_h
        if abs(tau - self.tau_on) < 1e-9:
            d_ok, prec, fpr = self.d_on, self.prec_hf_on, self.fpr_n_on
        else:
            d_ok, prec, fpr = self.d_cool, self.prec_hf_cool, self.fpr_n_cool
        rel = d_ok and (prec >= self.tau_prec) and (fpr <= self.tau_fpr)
        return plateau and conc and rel

    @torch.no_grad()
    def _score_batch_u8(self, X_u8: np.ndarray) -> np.ndarray:
        if len(X_u8) == 0:
            return np.zeros((0,), dtype=np.float32)
        if self.mode == "freqhash":
            return self.hash_model.score_batch(X_u8)
        self.cnn.eval()
        out = []
        for i in range(0, len(X_u8), 256):
            chunk = X_u8[i:i + 256].astype(np.float32) / 255.0
            t = torch.from_numpy(chunk).view(-1, 1, self.H, self.W).to(self.device)
            probs = torch.sigmoid(self.cnn(t)).cpu().numpy()
            out.append(probs)
        return np.concatenate(out, axis=0)

    @torch.no_grad()
    def _score_single_u8(self, enc_u8: np.ndarray) -> float:
        t0 = time.perf_counter()
        if self.mode == "freqhash":
            sc = self.hash_model.score_one(enc_u8)
        else:
            self.cnn.eval()
            arr = (enc_u8.astype(np.float32) / 255.0).reshape(1, 1, self.H, self.W)
            t = torch.from_numpy(arr).to(self.device)
            sc = float(torch.sigmoid(self.cnn(t)).item())
        self.cum_py_infer_sec += (time.perf_counter() - t0)
        return sc

    def _train_or_update(self, initial: bool = False):
        t0 = time.perf_counter()
        self._recompute_window_stats()
        recs = list(self.window)
        if len(recs) < 200:
            return

        # 85/15 split for training and initial held-out V_eval
        indices = list(range(len(recs)))
        self.rng.shuffle(indices)
        val_n = min(300, max(50, int(0.15 * len(recs))))
        val_idx = indices[:val_n]
        trn_idx = indices[val_n:]

        # Cap training records at M_train and mix in V_nov anchors
        if len(trn_idx) > self.M_train:
            trn_idx = trn_idx[:self.M_train]

        X_list = []
        y_list = []
        w_list = []
        H = self.H_t
        for idx in trn_idx:
            enc, ph, nov, _, _, _ = recs[idx]
            y_val = 1.0 if ((ph in H) and (nov == 0)) else 0.0
            w_val = self.omega_nov if nov == 1 else 1.0
            X_list.append(enc)
            y_list.append(y_val)
            w_list.append(w_val)

        # Mix in a calibrated sample of protected novelty anchors (capped at 10% of trn_idx)
        nov_list = list(self.V_nov)
        max_nov_mix = max(1, int(0.10 * len(trn_idx)))
        if len(nov_list) > max_nov_mix:
            nov_list = self.rng.sample(nov_list, max_nov_mix)
        for enc_nov, _ in nov_list:
            X_list.append(enc_nov)
            y_list.append(0.0)
            w_list.append(self.omega_nov)

        X_np = np.stack(X_list, axis=0)
        y_np = np.array(y_list, dtype=np.float32)
        w_np = np.array(w_list, dtype=np.float32)

        # Require both classes present
        pos_cnt = int(np.sum(y_np == 1.0))
        neg_cnt = int(np.sum(y_np == 0.0))
        if pos_cnt < 10 or neg_cnt < 10:
            self.execs_since_train = 0
            return

        if self.mode == "freqhash":
            self.hash_model.fit(X_np, y_np)
        else:
            X_t = torch.from_numpy(X_np.astype(np.float32) / 255.0).view(-1, 1, self.H, self.W)
            y_t = torch.from_numpy(y_np)
            w_t = torch.from_numpy(w_np)
            ds = TensorDataset(X_t, y_t, w_t)
            loader = DataLoader(ds, batch_size=self.batch_size, shuffle=True, drop_last=False)
            epochs = self.init_epochs if initial else self.inc_epochs
            loss_fn = nn.BCEWithLogitsLoss(reduction="none")
            self.cnn.train()
            for _ in range(epochs):
                for bx, by, bw in loader:
                    bx = bx.to(self.device)
                    by = by.to(self.device)
                    bw = bw.to(self.device)
                    self.optimizer.zero_grad()
                    logits = self.cnn(bx)
                    loss = (loss_fn(logits, by) * bw).mean()
                    loss.backward()
                    self.optimizer.step()

        self.is_trained = True
        self.Q_t = dict(self.P_t)
        self.js_div = 0.0
        self.execs_since_train = 0
        self.retrain_count += 1

        # Refresh V_eval with held-out validation split scored under updated theta_t
        val_X = np.stack([recs[i][0] for i in val_idx], axis=0)
        val_scores = self._score_batch_u8(val_X)
        if len(val_scores) > 0:
            self.val_score_p90 = float(np.percentile(val_scores, 90))
            self.val_score_max = float(np.max(val_scores))
        self.V_eval.clear()
        for sc, i in zip(val_scores, val_idx):
            _, ph, nov, _, _, _ = recs[i]
            self.V_eval.append((float(sc), ph, nov))

        # Re-score V_nov under updated theta_t
        if len(self.V_nov) > 0:
            nov_X = np.stack([item[0] for item in self.V_nov], axis=0)
            nov_scores = self._score_batch_u8(nov_X)
            self.V_nov_scores = collections.deque([float(s) for s in nov_scores], maxlen=self.M_nov)

        self._refresh_validation_metrics()
        self.cum_train_sec += (time.perf_counter() - t0)

    def handle_score(self, raw_bytes: bytes):
        self.candidates_gen += 1
        enc_u8 = encode_sequence(raw_bytes, self.L)

        if not self.is_trained:
            self.active_mode = "WARMUP"
            self.mode_counts["WARMUP"] += 1
            self.candidates_run += 1
            return DECISION_RUN, 0, enc_u8

        # Choose candidate mode & cutoff
        if self.cooldown_rem > 0:
            target_mode = "COOLDOWN"
            tau = self.tau_cool
        else:
            target_mode = "ON"
            tau = self.tau_on

        if not self._gate_allows(tau):
            self.active_mode = "OFF"
            self.mode_counts["OFF"] += 1
            self.candidates_run += 1
            return DECISION_RUN, 0, enc_u8

        self.active_mode = target_mode
        self.mode_counts[target_mode] += 1
        score = self._score_single_u8(enc_u8)
        score_i = int(max(0, min(10000, round(score * 10000.0))))

        # Eq. (10): probabilistic epsilon-probing admission rule
        if score >= tau:
            if self.rng.random() < self.epsilon:
                self.candidates_run += 1
                return DECISION_PROBE, score_i, enc_u8
            self.candidates_skip += 1
            return DECISION_SKIP, score_i, enc_u8

        self.candidates_run += 1
        return DECISION_RUN, score_i, enc_u8

    def handle_feedback(self, enc_u8: np.ndarray, path_hash: int, new_cov: int,
                        new_state: int, exec_us: int, is_probe: int, score_i: int,
                        c_ipc_infer_us: int):
        self.execs_total += 1
        self.execs_since_train += 1
        self.all_exec_us_sum += exec_us
        self.cum_c_ipc_infer_sec = c_ipc_infer_us / 1e6

        novelty = 1 if (new_cov > 0 or new_state > 0) else 0
        self.window.append((enc_u8, path_hash, novelty, new_cov, new_state, exec_us))

        if novelty == 1:
            self.V_nov.append((enc_u8, path_hash))
            if self.is_trained:
                sc = (score_i / 10000.0) if score_i > 0 else self._score_single_u8(enc_u8)
                self.V_nov_scores.append(sc)
            else:
                self.V_nov_scores.append(0.0)
            if self.mode != "no_cooldown":
                self.cooldown_rem = self.N_cool
        elif self.cooldown_rem > 0:
            self.cooldown_rem -= 1

        if is_probe == 1:
            self.probe_count += 1
            self.probe_exec_us_sum += exec_us
            self.V_eval.append((score_i / 10000.0, path_hash, novelty))

        # Initial training at end of warm-up
        if (not self.is_trained) and (self.execs_total >= self.N_warm):
            self._train_or_update(initial=True)
            self.flush_metrics(force=True)
            return

        # Periodic window stats & Eq. (12) budgeted online adaptation
        if self.is_trained and (self.execs_total - self.last_stats_exec >= 200):
            self.last_stats_exec = self.execs_total
            self._recompute_window_stats()
            self._refresh_validation_metrics()

            if self.mode != "no_adapt":
                elapsed = max(1.0, time.monotonic() - self.start_wall)
                budget_ok = (self.cum_train_sec / elapsed) <= self.beta_max
                if (self.execs_since_train >= self.N_retrain) and budget_ok:
                    trig_prec = self.d_on and (self.prec_hf_on < self.tau_prec)
                    trig_fpr = self.fpr_n_on > self.tau_fpr
                    trig_js = self.js_div > self.tau_js
                    trig_starved = not self.d_on
                    if trig_prec or trig_fpr or trig_js or trig_starved:
                        self._train_or_update(initial=False)

        self.flush_metrics(force=False)

    def flush_metrics(self, force: bool = False):
        now = time.monotonic()
        if (not force) and (now - self.last_flush_wall < 30.0):
            return
        self.last_flush_wall = now
        elapsed = max(1e-3, now - self.start_wall)
        mean_probe_ms = (
            (self.probe_exec_us_sum / self.probe_count) / 1000.0
            if self.probe_count > 0 else
            ((self.all_exec_us_sum / max(1, self.execs_total)) / 1000.0)
        )
        est_avoided_sec = self.candidates_skip * (mean_probe_ms / 1000.0)
        total_cost_sec = (
            self.cum_train_sec
            + max(self.cum_c_ipc_infer_sec, self.cum_py_infer_sec)
            + self.cum_profile_sec
        )
        net_ratio = est_avoided_sec / total_cost_sec if total_cost_sec > 1e-6 else 0.0
        payload = {
            "mode": self.mode,
            "device": str(self.device),
            "param_count": self.param_count,
            "elapsed_sec": round(elapsed, 2),
            "candidates_generated": self.candidates_gen,
            "candidates_skipped": self.candidates_skip,
            "candidates_executed": self.execs_total,
            "skip_rate_pct": round(100.0 * self.candidates_skip / max(1, self.candidates_gen), 2),
            "execs_per_sec": round(self.execs_total / elapsed, 3),
            "probe_count": self.probe_count,
            "mean_probe_exec_ms": round(mean_probe_ms, 4),
            "mean_all_exec_ms": round((self.all_exec_us_sum / max(1, self.execs_total)) / 1000.0, 4),
            "infer_ipc_ms_per_cand": round(1000.0 * self.cum_c_ipc_infer_sec / max(1, self.candidates_gen), 4),
            "cum_infer_ipc_sec": round(self.cum_c_ipc_infer_sec, 3),
            "cum_py_infer_sec": round(self.cum_py_infer_sec, 3),
            "cum_profile_sec": round(self.cum_profile_sec, 3),
            "cum_train_sec": round(self.cum_train_sec, 3),
            "retrain_count": self.retrain_count,
            "estimated_avoided_sec": round(est_avoided_sec, 3),
            "total_cost_sec": round(total_cost_sec, 3),
            "net_benefit_ratio": round(net_ratio, 3),
            "active_mode": self.active_mode,
            "mode_counts": self.mode_counts,
            "last_metrics": {
                "d_t": self.d_t,
                "k_t": self.k_t,
                "h_t": round(self.h_t, 4),
                "r_cov": round(self.r_cov, 6),
                "r_state": round(self.r_state, 6),
                "prec_hf_on": round(self.prec_hf_on, 4),
                "fpr_n_on": round(self.fpr_n_on, 4),
                "d_on": self.d_on,
                "js_div": round(self.js_div, 4),
                "val_score_p90": round(self.val_score_p90, 4),
                "val_score_max": round(self.val_score_max, 4),
                "v_nov_len": len(self.V_nov),
                "v_eval_len": len(self.V_eval),
            },
            "hyperparams": {
                "L": self.L, "H": self.H, "W": self.W,
                "N_warm": self.N_warm, "N_w": self.N_w,
                "alpha": self.alpha, "K": self.K, "tau_h": self.tau_h,
                "tau_cov": self.tau_cov, "tau_state": self.tau_state,
                "tau_on": self.tau_on, "tau_cool": self.tau_cool, "N_cool": self.N_cool,
                "tau_prec": self.tau_prec, "tau_fpr": self.tau_fpr,
                "epsilon": self.epsilon, "m_min": self.m_min,
                "M_nov": self.M_nov, "tau_js": self.tau_js,
                "N_retrain": self.N_retrain, "beta_max": self.beta_max,
                "M_train": self.M_train, "omega_nov": self.omega_nov,
                "lr": self.lr, "init_epochs": self.init_epochs, "inc_epochs": self.inc_epochs,
            },
        }
        tmp_path = os.path.join(self.out_dir, ".dpdnet_metrics.json.tmp")
        dst_path = os.path.join(self.out_dir, "dpdnet_metrics.json")
        try:
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2)
            os.replace(tmp_path, dst_path)
        except OSError:
            pass


def main():
    if len(sys.argv) < 3:
        print("Usage: dpdnet_server.py <shm_file> <out_dir>", file=sys.stderr)
        sys.exit(1)

    shm_path = sys.argv[1]
    out_dir = sys.argv[2]
    mode = os.environ.get("DPDNET_MODE", "full").strip().lower()
    device_pref = os.environ.get("DPDNET_DEVICE", "cuda").strip().lower()

    engine = DPDNetEngine(out_dir=out_dir, mode=mode, device_pref=device_pref)

    stop_requested = False

    def _on_signal(signum, frame):
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGINT, _on_signal)

    fd = os.open(shm_path, os.O_RDWR)
    mm = mmap.mmap(fd, HEADER_SIZE + MAX_DATA_SIZE, mmap.MAP_SHARED,
                   mmap.PROT_READ | mmap.PROT_WRITE)

    # Signal READY to C parent
    struct.pack_into("<I", mm, 0, CMD_READY)

    last_enc_u8 = np.zeros(engine.L, dtype=np.uint8)
    idle_spins = 0

    try:
        while not stop_requested:
            cmd = struct.unpack_from("<I", mm, 0)[0]
            if cmd == CMD_IDLE or cmd == CMD_READY:
                idle_spins += 1
                if idle_spins > 200:
                    time.sleep(0.0002)
                continue

            idle_spins = 0
            if cmd == CMD_SHUTDOWN:
                break

            (
                _cmd, _dec, score_i, data_len, path_hash,
                new_cov, new_state, is_probe, exec_us, c_ipc_us,
                fault, _r0, _r1, _r2,
            ) = struct.unpack_from(HEADER_FMT, mm, 0)

            if cmd == CMD_SCORE:
                clamped_len = min(data_len, MAX_DATA_SIZE)
                raw = mm[HEADER_SIZE:HEADER_SIZE + clamped_len]
                dec, sc_i, last_enc_u8 = engine.handle_score(raw)
                struct.pack_into("<II", mm, 4, dec, sc_i)
                struct.pack_into("<I", mm, 0, CMD_IDLE)

            elif cmd == CMD_FEEDBACK:
                engine.handle_feedback(
                    enc_u8=last_enc_u8,
                    path_hash=path_hash,
                    new_cov=new_cov,
                    new_state=new_state,
                    exec_us=exec_us,
                    is_probe=is_probe,
                    score_i=score_i,
                    c_ipc_infer_us=c_ipc_us,
                )
                struct.pack_into("<I", mm, 0, CMD_IDLE)
    finally:
        engine.flush_metrics(force=True)
        try:
            mm.close()
        except Exception:
            pass
        try:
            os.close(fd)
        except Exception:
            pass


if __name__ == "__main__":
    main()
