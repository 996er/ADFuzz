#!/usr/bin/env python3
"""
DPDNET v4.8.3 Purified Adaptive Pre-Execution High-Frequency Path Suppression Server.
Implements:
  - 3-channel (mutation-centered 3-segment M2 + pre-cached [M1,M3] session/meta + shift-aligned in_buf XOR diff) 3x1024 1D input
  - 1D sequential CNN (SeqDPDNetCNN, 25,377 params) with byte embeddings on M2/session & multi-resolution mutation-mask skip
  - Multi-scale Clipped-IPW (w_ipw=12.0, eps=0.0625) 2nd-rarest edge saturation blending short (W_short=2048) & multi-cycle (W_long=8000)
    with 50/50 balanced campaign-pool quantile semantically capped at rho_sat in [0.055, 0.36] (pi_max=0.34)
  - Hamilton dual-stratum (50/50 recent/reservoir) state-stratified 4-exec chronological block hold-out (zero active-state starvation at N=6144)
    + Horvitz-Thompson unbiased live validation ring V_live_eval (RUN w_ht=1, PROBE w_ht=1/eps=16) eliminating one-sided V_probe selection bias,
    with zero label smoothing, 0.016 logit L2, & gentle 0.92/0.08 shrink-perturb
  - State-stratified strictly disjoint unseen novelty frontier (M_nov_half=128; V_nov_train disjoint from V_val_fixed) evaluated consistently on
    2nd-rarest bottleneck saturation with slow-decaying envelope (0.995), peak_cut=max(0.24,min(0.38,1.05*rho_cut)), & ZERO rare_negs proxy backfill
    with un-scaled conservative small-sample upper bound FPR_N^eff(tau) = (1 - eps) * (fp_nov + 0.25) / (n_nov + 0.50) <= 0.065
  - Pure calibrated threshold admission (ZERO argmin tournament truncation; min_tau=0.50, s_max=0.68; SHM-synced C OOD rescues)
  - Budgeted online retraining (~1.30-1.57s full-pool on CPU, M_train=1024, inc_epochs=4, beta_max=0.015), exponential recovery backoff, & JS drift (tau_js=0.24)
  - Non-strawman 5-tier multi-granularity quantized FreqHash baseline fitted on full held-out-clean training history
  - Vectorized B<=16 micro-batch scoring (CMD_SCORE_BATCH) & lazy B=32 spatial-fragility probing (CMD_SENS)
"""

import collections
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
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

# Shared-memory constants (must match aicommon.h byte-for-byte)
CMD_IDLE = 0
CMD_SCORE = 1
CMD_FEEDBACK = 2
CMD_SCORE_BATCH = 3
CMD_SENS = 4
CMD_SHUTDOWN = 9
CMD_READY = 10

DECISION_RUN = 0
DECISION_SKIP = 1
DECISION_PROBE = 2

ENC_CH = 3
ENC_LEN = 1024
ENC_BYTES = ENC_CH * ENC_LEN  # 3072
FB_RING_SIZE = 32
MAP_SIZE = 65536
MAX_BATCH = 32
SENS_BLOCKS = 32
VAR_Q24 = 0x70000000  # >= VAR_Q24 marks confirmed nondeterministic var_bytes edge

MAIN_HDR_FMT = "<IIIIQQQQQII"
MAIN_HDR_SIZE = struct.calcsize(MAIN_HDR_FMT)
assert MAIN_HDR_SIZE == 64

FB_HDR_FMT = "<IIIIIIIHHQQQHHI"
FB_HDR_SIZE = struct.calcsize(FB_HDR_FMT)
assert FB_HDR_SIZE == 64
FB_SLOT_SIZE = FB_HDR_SIZE + ENC_BYTES
assert FB_SLOT_SIZE == 3136

LIVE_ENC_OFFSET = MAIN_HDR_SIZE
FB_RING_OFFSET = LIVE_ENC_OFFSET + ENC_BYTES
EDGE_FREQ_OFFSET = FB_RING_OFFSET + FB_RING_SIZE * FB_SLOT_SIZE
assert EDGE_FREQ_OFFSET == 103488

BATCH_HDR_OFFSET = EDGE_FREQ_OFFSET + MAP_SIZE * 4
assert BATCH_HDR_OFFSET == 365632
BLOCK_SAT_OFFSET = BATCH_HDR_OFFSET + 8
OOD_RESCUE_OFFSET = BLOCK_SAT_OFFSET + SENS_BLOCKS
assert OOD_RESCUE_OFFSET == 365672
BATCH_DEC_OFFSET = BATCH_HDR_OFFSET + 64
assert BATCH_DEC_OFFSET == 365696
BATCH_SCORE_OFFSET = BATCH_DEC_OFFSET + MAX_BATCH * 4
assert BATCH_SCORE_OFFSET == 365824
BATCH_ENC_OFFSET = BATCH_SCORE_OFFSET + MAX_BATCH * 4
assert BATCH_ENC_OFFSET == 365952
SHM_SIZE = BATCH_ENC_OFFSET + MAX_BATCH * ENC_BYTES
assert SHM_SIZE == 464256


class SeqDPDNetCNN(nn.Module):
    """1D Sequential Byte-Embedding + Content-Aware Header/Global CNN (25,377 params)."""

    def __init__(self, emb_dim: int = 4):
        super().__init__()
        self.emb0 = nn.Embedding(256, emb_dim)
        self.emb1 = nn.Embedding(256, emb_dim)
        in_ch = emb_dim * 2 + 3  # 11 channels over 1D sequence length 1024
        self.conv1 = nn.Conv1d(in_ch, 16, kernel_size=5, stride=4, padding=2)  # 1024 -> 256 (4B bins)
        self.gn1 = nn.GroupNorm(4, 16)
        self.conv2 = nn.Conv1d(16, 32, kernel_size=5, stride=4, padding=2)     # 256 -> 64
        self.gn2 = nn.GroupNorm(8, 32)
        self.conv3 = nn.Conv1d(32, 64, kernel_size=5, stride=4, padding=2)     # 64 -> 16
        self.gn3 = nn.GroupNorm(8, 64)
        self.act = nn.LeakyReLU(0.1, inplace=True)
        self.fc1 = nn.Linear(192, 48)
        self.drop = nn.Dropout(0.10)
        self.fc2 = nn.Linear(48, 1)

    def forward(self, x_int: torch.Tensor) -> torch.Tensor:
        c0 = x_int[:, 0]
        c1 = x_int[:, 1]
        c2 = x_int[:, 2]
        e0 = self.emb0(c0).permute(0, 2, 1)
        e1 = self.emb1(c1).permute(0, 2, 1)
        inv255 = 1.0 / 255.0
        raw0 = c0.to(torch.float32) * inv255
        mut_mask = (c2 != 0).to(torch.float32)
        mut_mag = c2.to(torch.float32) * inv255
        raw = torch.stack((raw0, mut_mask, mut_mag), dim=1)
        h1 = self.act(self.gn1(self.conv1(torch.cat((e0, e1, raw), dim=1))))
        h1_hdr = F.max_pool1d(h1[:, :, :16], kernel_size=4, stride=4).flatten(1)
        h2 = self.act(self.gn2(self.conv2(h1)))
        h3 = self.act(self.gn3(self.conv3(h2)))
        h_avg = h3.mean(dim=2)
        h_max = h3.amax(dim=2)
        feat = torch.cat((h_avg, h_max, h1_hdr), dim=1)
        return self.fc2(self.drop(self.act(self.fc1(feat)))).squeeze(-1)


DPDNetCNN = SeqDPDNetCNN


class FreqHashDetector:
    """Non-strawman 5-tier multi-granularity structural & 2-MSB quantized sketch baseline."""

    def __init__(self):
        self.t_fine = {}
        self.t_prefix = {}
        self.t_coarse = {}
        self.t_quant = {}
        self.t_meta = {}

    @staticmethod
    def _keys(enc_3ch: np.ndarray):
        meta = enc_3ch[1, :16]
        out_len = int(meta[0]) | (int(meta[1]) << 8)
        state_b = bytes(meta[7:9])
        stage_id = int(meta[9])
        diff_raw = int(meta[11])
        diff_b = diff_raw.bit_length()
        len_chg = int(meta[12]) > 0
        fdiff = int(meta[13])
        c0 = enc_3ch[0]
        b0_12 = c0[:12].tobytes()
        b0_4 = b0_12[:4]
        q4 = (
            ((int(c0[0]) >> 6) << 6)
            | ((int(c0[1]) >> 6) << 4)
            | ((int(c0[2]) >> 6) << 2)
            | (int(c0[3]) >> 6)
        )
        nz_head = int(np.count_nonzero(enc_3ch[2, :16]))
        k_fine = (state_b, stage_id, out_len >> 4, fdiff >> 3, diff_b, b0_12)
        k_prefix = (state_b, out_len >> 5, c0[:8].tobytes())
        k_coarse = (state_b, stage_id, b0_4, fdiff >> 4)
        k_quant = (state_b, stage_id, q4, min(7, out_len >> 5), min(4, nz_head >> 1), len_chg)
        k_meta = (
            state_b, stage_id, int(c0[0]) >> 6, min(7, out_len >> 6),
            fdiff >> 5, min(5, diff_b), min(3, nz_head >> 2),
        )
        return k_fine, k_prefix, k_coarse, k_quant, k_meta

    def fit_records(self, recs, rhos, trn_indices, rho_cut: float, nov_neg_encs=None):
        tables = (self.t_fine, self.t_prefix, self.t_coarse, self.t_quant, self.t_meta)
        for t in tables:
            t.clear()
        for idx in trn_indices:
            rf = float(rhos[idx])
            if rf > 1.0:
                continue
            enc, _, _, _, _, nov_any, ipw_w = recs[idx]
            w = float(ipw_w)
            lab = 1.0 if ((rf >= rho_cut) and (nov_any == 0)) else 0.0
            for tbl, k in zip(tables, self._keys(enc)):
                pw, tw = tbl.get(k, (0.0, 0.0))
                tbl[k] = (pw + lab * w, tw + w)
        if nov_neg_encs:
            for enc in nov_neg_encs:
                for tbl, k in zip(tables, self._keys(enc)):
                    pw, tw = tbl.get(k, (0.0, 0.0))
                    tbl[k] = (pw, tw + 1.5)

    def score_one(self, enc_3ch: np.ndarray) -> float:
        ks = self._keys(enc_3ch)
        for tbl, k, min_sup in (
            (self.t_fine, ks[0], 3.0),
            (self.t_prefix, ks[1], 4.0),
            (self.t_coarse, ks[2], 5.0),
            (self.t_quant, ks[3], 6.0),
            (self.t_meta, ks[4], 10.0),
        ):
            st = tbl.get(k)
            if st is not None and st[1] >= min_sup:
                return (st[0] + 0.5) / (st[1] + 1.0)
        return 0.0

    def score_batch(self, X_u8: np.ndarray) -> np.ndarray:
        return np.array([self.score_one(x) for x in X_u8], dtype=np.float32)


class DPDNetEngine:
    def __init__(self, out_dir: str, mode: str, device_pref: str, edge_freq_view: np.ndarray, shm_mm=None):
        self.out_dir = out_dir
        self.mode = mode  # full | no_adapt | no_gate | no_cooldown | freqhash
        self.edge_freq = edge_freq_view
        self.shm_mm = shm_mm
        self.start_wall = time.monotonic()
        self.sens_guide = 1 if (mode != "freqhash" and os.environ.get("DPDNET_SENS_GUIDE", "1") == "1") else 0

        # Hyperparameters (DPDNET v4.2: Consistent Clipped-IPW + Pure Threshold Admission)
        self.N_warm = int(os.environ.get("DPDNET_WARMUP", "192"))
        self.N_prog = int(os.environ.get("DPDNET_PROG_WINDOW", "192"))
        self.N_recent = int(os.environ.get("DPDNET_RECENT_BUF", "2048"))
        self.N_res = int(os.environ.get("DPDNET_RES_BUF", "4096"))
        self.decay_step = int(os.environ.get("DPDNET_DECAY_STEP", "128"))

        # Dimensionless normalized bottleneck hit-probability rho_t(x) in [0, 1]
        self.rho_floor = float(os.environ.get("DPDNET_RHO_FLOOR", "0.055"))
        self.rho_cap = float(os.environ.get("DPDNET_RHO_CAP", "0.36"))
        self.pi_max = float(os.environ.get("DPDNET_PI_MAX", "0.34"))
        self.tau_h = float(os.environ.get("DPDNET_TAU_H", "0.10"))
        self.tau_cov = float(os.environ.get("DPDNET_TAU_COV", "0.16"))
        self.tau_state = float(os.environ.get("DPDNET_TAU_STATE", "0.05"))

        # Base-rate-relative precision + Youden-J + conservative small-sample unseen FPR_N <= 0.065
        self.tau_prec_floor = float(os.environ.get("DPDNET_TAU_PREC_FLOOR", "0.45"))
        self.tau_prec = self.tau_prec_floor
        self.tau_youden = float(os.environ.get("DPDNET_TAU_YOUDEN", "0.16"))
        self.tau_fpr = float(os.environ.get("DPDNET_TAU_FPR", "0.065"))
        self.tau_gain = float(os.environ.get("DPDNET_TAU_GAIN", "1.14"))
        self.s_max = float(os.environ.get("DPDNET_S_MAX", "0.68"))
        self.N_cool = int(os.environ.get("DPDNET_N_COOL", "16"))  # candidate slots on new_state only
        self.epsilon = float(os.environ.get("DPDNET_EPSILON", "0.0625"))
        self.ipw_probe = float(os.environ.get("DPDNET_IPW_PROBE", "12.0"))
        self.m_min = int(os.environ.get("DPDNET_M_MIN", "8"))
        self.min_nov_eval = int(os.environ.get("DPDNET_MIN_NOV_EVAL", "4"))
        self.M_nov_half = int(os.environ.get("DPDNET_M_NOV_HALF", "128"))

        # Speed-adaptive budgeted online retraining (zero-stall CMD_FEEDBACK handshake)
        self.tau_js = float(os.environ.get("DPDNET_TAU_JS", "0.24"))
        self.N_retrain = int(os.environ.get("DPDNET_N_RETRAIN", "1500"))
        self.N_retrain_slow = int(os.environ.get("DPDNET_N_RETRAIN_SLOW", "400"))
        self.N_retrain_recover = int(os.environ.get("DPDNET_N_RETRAIN_RECOVER", "128"))
        self.min_retrain_sec = float(os.environ.get("DPDNET_MIN_RETRAIN_SEC", "180.0"))
        self.slow_retrain_sec = float(os.environ.get("DPDNET_SLOW_RETRAIN_SEC", "150.0"))
        self.min_recover_sec = float(os.environ.get("DPDNET_MIN_RECOVER_SEC", "25.0"))
        self.beta_max = float(os.environ.get("DPDNET_BETA_MAX", "0.015"))
        self.M_train = int(os.environ.get("DPDNET_M_TRAIN", "1024"))
        self.omega_nov = float(os.environ.get("DPDNET_OMEGA_NOV", "2.5"))
        self.lr = float(os.environ.get("DPDNET_LR", "0.003"))
        self.init_epochs = int(os.environ.get("DPDNET_INIT_EPOCHS", "8"))
        self.inc_epochs = int(os.environ.get("DPDNET_INC_EPOCHS", "4"))
        self.batch_size = int(os.environ.get("DPDNET_BATCH", "96"))

        # Local fallback edge_weight_q8 when running unit tests without shm_mm
        self._sim_edge_weight_q8 = 0
        self._sim_decay_ctr = 0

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
            self.cnn_infer_1 = None
            self.cnn_infer_16 = None
            self.cnn_infer_32 = None
            self._buf_1 = None
            self._buf_16 = None
            self._buf_32 = None
            self.optimizer = None
            self.param_count = 0
        else:
            self.hash_model = None
            self.cnn = SeqDPDNetCNN().to(self.device)
            self.cnn.eval()
            self.cnn_infer_1 = self.cnn
            self.cnn_infer_16 = self.cnn
            self.cnn_infer_32 = self.cnn
            self._buf_1 = torch.zeros((1, ENC_CH, ENC_LEN), dtype=torch.int64, device=self.device)
            self._buf_16 = torch.zeros((16, ENC_CH, ENC_LEN), dtype=torch.int64, device=self.device)
            self._buf_32 = torch.zeros((32, ENC_CH, ENC_LEN), dtype=torch.int64, device=self.device)
            self.optimizer = torch.optim.Adam(self.cnn.parameters(), lr=self.lr, weight_decay=5e-4)
            self.param_count = sum(p.numel() for p in self.cnn.parameters())

        # Campaign-horizon coarse sketch table, multi-cycle long_edge_rho (W_long=8000), & state-stratified disjoint buffers
        self.long_edge_rho = np.zeros(MAP_SIZE, dtype=np.float32)
        self.long_rho_init = False
        self.peak_edge_rho = np.zeros(MAP_SIZE, dtype=np.float32)
        self.peak_edge_q24 = np.zeros(MAP_SIZE, dtype=np.uint32)
        self.edge_hit_count = np.zeros(MAP_SIZE, dtype=np.int32)
        self.edge_est_hits = np.zeros(MAP_SIZE, dtype=np.float32)
        self._last_est_exec = 0
        self.coarse_freq = {}
        self.prog_window = collections.deque(maxlen=self.N_prog)
        self.recent_buf = collections.deque(maxlen=self.N_recent)
        self.reservoir_buf = []
        self.reservoir_seen = 0

        # Strictly disjoint state-stratified novelty split: V_nov_train (train only) vs V_nov_eval (eval only)
        self.nov_seen_count = 0
        self.trained_nov_seen = 0
        self.ood_drift_retrain = False
        self.consec_failed_retrains = 0
        self.last_c_ood_rescues = 0
        self.V_nov_train = []
        self.V_nov_eval = []
        self.V_nov_eval_scores = []

        self.V_val_fixed = []  # [(score, y_obs, ipw_w, rho, is_recent)]
        self.V_probe = collections.deque(maxlen=200)
        self.V_live_eval = collections.deque(maxlen=512)  # unbiased HT live ring: (sc, e1, e2, e3, hc, nov, w_ht)

        # Profiling & calibrated gate state
        self.P_t = {}
        self.Q_t = {}
        self.d_t = 0
        self.sat_edges = 0
        self.rho_sat = self.rho_floor
        self.h_t = 0.0
        self.pi_t = 0.0
        self.youden_j = 0.0
        self.r_cov = 1.0
        self.r_state = 1.0
        self.tau_on = 0.72
        self.tau_cool = 0.86 if self.mode != "no_cooldown" else 0.72
        self.rel_on_ok = False
        self.d_on = False
        self.prec_hf_on = 0.0
        self.fpr_n_on = 1.0
        self.active_nov_eval_n = 0
        self.nov_tail_proxy_used = False
        self._last_eval_used_proxy = False
        self.nov_gain = 1.0
        self.js_div = 0.0
        self.val_score_p90 = 0.0
        self.val_score_max = 0.0
        self.val_pred_rate = 0.0
        self.gate_open = 0
        self.pending_profile = False
        self.pending_train = False

        self.active_mode = "WARMUP"
        self.cooldown_rem = 0
        self.execs_total = 0
        self.execs_since_train = 0
        self.on_cands_since_train = 0
        self.on_skips_since_train = 0
        self.last_train_wall = self.start_wall
        self.last_train_attempt_exec = 0
        self.last_stats_exec = 0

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
        self.step_up_count = 0
        self.sens_queries = 0
        self.mode_counts = {"WARMUP": 0, "OFF": 0, "ON": 0, "COOLDOWN": 0}
        self.last_flush_wall = self.start_wall

    def get_edge_weight_q8(self) -> float:
        if self.shm_mm is not None:
            ew = struct.unpack_from("<Q", self.shm_mm, 48)[0]
            return float(max(256, ew))
        return float(max(256, self._sim_edge_weight_q8))

    @staticmethod
    def _bottleneck_one(ef: np.ndarray, ew_q8: float, e1: int, e2: int, e3: int, hit_cnt: int) -> float:
        """Dimensionless bottleneck edge hit probability in [0, 1] (2.0 if all rare edges are var_bytes)."""
        if hit_cnt <= 0:
            return 0.0
        inv_w = 1.0 / max(256.0, ew_q8)
        vals = []
        v1 = int(ef[e1])
        if v1 < VAR_Q24:
            vals.append(min(1.0, v1 * inv_w))
        if hit_cnt >= 2:
            v2 = int(ef[e2])
            if v2 < VAR_Q24:
                vals.append(min(1.0, v2 * inv_w))
        if hit_cnt >= 3:
            v3 = int(ef[e3])
            if v3 < VAR_Q24:
                vals.append(min(1.0, v3 * inv_w))
        nv = len(vals)
        if nv == 0:
            return 2.0
        if nv == 1:
            return vals[0]
        if nv == 2:
            return vals[0] if vals[0] >= vals[1] else vals[1]
        a, b, c = vals[0], vals[1], vals[2]
        if a <= b:
            if b <= c:
                return b
            return c if a <= c else a
        else:
            if a <= c:
                return a
            return c if b <= c else b

    @staticmethod
    def _bottleneck_peak_one(peak_rho: np.ndarray, ef: np.ndarray, e1: int, e2: int, e3: int, hit_cnt: int) -> float:
        """Campaign-peak bottleneck edge saturation probability for stateful rotation hub graduation."""
        if hit_cnt <= 0:
            return 0.0
        vals = []
        if int(ef[e1]) < VAR_Q24:
            vals.append(float(peak_rho[e1]))
        if hit_cnt >= 2 and int(ef[e2]) < VAR_Q24:
            vals.append(float(peak_rho[e2]))
        if hit_cnt >= 3 and int(ef[e3]) < VAR_Q24:
            vals.append(float(peak_rho[e3]))
        nv = len(vals)
        if nv == 0:
            return 2.0
        if nv == 1:
            return vals[0]
        if nv == 2:
            return vals[0] if vals[0] >= vals[1] else vals[1]
        vals.sort()
        return vals[1]

    @staticmethod
    def _bottleneck_batch(ef: np.ndarray, ew_q8: float, recs_edge_tuples: list) -> np.ndarray:
        n = len(recs_edge_tuples)
        if n == 0:
            return np.zeros((0,), dtype=np.float32)
        arr = np.array(recs_edge_tuples, dtype=np.int32)
        raw = ef[arr[:, :3]]
        hc = arr[:, 3]
        inv_w = 1.0 / max(256.0, ew_q8)
        f = np.minimum(1.0, raw.astype(np.float64) * inv_w)
        invalid = (raw >= VAR_Q24)
        invalid[:, 0] |= (hc < 1)
        invalid[:, 1] |= (hc < 2)
        invalid[:, 2] |= (hc < 3)
        f[invalid] = np.inf
        f_sorted = np.sort(f, axis=1)
        vc = np.sum(np.isfinite(f_sorted), axis=1)
        out = np.where(vc >= 2, f_sorted[:, 1], np.where(vc == 1, f_sorted[:, 0], np.where(hc > 0, 2.0, 0.0)))
        return out.astype(np.float32)

    def _sync_ood_rescues(self):
        if self.shm_mm is None:
            return
        cur = struct.unpack_from("<Q", self.shm_mm, OOD_RESCUE_OFFSET)[0]
        if cur > self.last_c_ood_rescues:
            d = int(cur - self.last_c_ood_rescues)
            self.last_c_ood_rescues = int(cur)
            d_eff = min(d, self.candidates_skip)
            self.candidates_skip -= d_eff
            self.candidates_run += d_eff

    def _append_stratified_nov(self, buf: list, score_buf, item: tuple, sc=None):
        """Append novelty anchor with per-state stratified eviction so rare IPSM states never get wiped out."""
        if len(buf) >= self.M_nov_half:
            counts = {}
            for it in buf:
                sid = int(it[7]) if len(it) > 7 else 0
                counts[sid] = counts.get(sid, 0) + 1
            max_sid = max(counts.items(), key=lambda kv: kv[1])[0]
            evict_idx = 0
            for idx, it in enumerate(buf):
                sid = int(it[7]) if len(it) > 7 else 0
                if sid == max_sid:
                    evict_idx = idx
                    break
            buf.pop(evict_idx)
            if score_buf is not None and evict_idx < len(score_buf):
                score_buf.pop(evict_idx)
        buf.append(item)
        if score_buf is not None:
            score_buf.append(float(sc))

    def _bottleneck_eff_one(self, ef: np.ndarray, ew_q8: float, e1: int, e2: int, e3: int, hit_cnt: int) -> float:
        r_s = self._bottleneck_one(ef, ew_q8, e1, e2, e3, hit_cnt)
        if r_s > 1.0 or (not self.long_rho_init) or self.execs_total < 512:
            return r_s
        r_l = self._bottleneck_peak_one(self.long_edge_rho, ef, e1, e2, e3, hit_cnt)
        if r_l > 1.0:
            return r_s
        return 0.45 * r_s + 0.55 * r_l

    def _bottleneck_eff_batch(self, ef: np.ndarray, ew_q8: float, recs_edge_tuples: list) -> np.ndarray:
        r_s = self._bottleneck_batch(ef, ew_q8, recs_edge_tuples)
        if (not self.long_rho_init) or self.execs_total < 512 or len(r_s) == 0:
            return r_s
        arr = np.array(recs_edge_tuples, dtype=np.int32)
        raw = ef[arr[:, :3]]
        hc = arr[:, 3]
        fl = self.long_edge_rho[arr[:, :3]].astype(np.float64)
        invalid = (raw >= VAR_Q24)
        invalid[:, 0] |= (hc < 1)
        invalid[:, 1] |= (hc < 2)
        invalid[:, 2] |= (hc < 3)
        fl[invalid] = np.inf
        fl_sorted = np.sort(fl, axis=1)
        vc = np.sum(np.isfinite(fl_sorted), axis=1)
        r_l = np.where(vc >= 2, fl_sorted[:, 1], np.where(vc == 1, fl_sorted[:, 0], np.where(hc > 0, 2.0, 0.0))).astype(np.float32)
        valid = (r_s <= 1.0) & (r_l <= 1.0)
        return np.where(valid, 0.45 * r_s + 0.55 * r_l, r_s).astype(np.float32)

    @staticmethod
    def _weighted_quantile(vals: np.ndarray, weights: np.ndarray, q: float) -> float:
        if len(vals) == 0:
            return 0.0
        order = np.argsort(vals)
        sv = vals[order]
        sw = weights[order]
        cw = np.cumsum(sw)
        tot = float(cw[-1])
        if tot <= 0.0:
            return float(np.quantile(vals, q))
        idx = int(np.searchsorted(cw, q * tot))
        if idx >= len(sv):
            idx = len(sv) - 1
        return float(sv[idx])

    def _decay_and_recompute_profile(self, do_decay: bool = False, ef_snap: np.ndarray = None, ew_q8: float = None):
        t0 = time.perf_counter()
        if ef_snap is None:
            ef_snap = self.edge_freq.copy()
        if ew_q8 is None:
            ew_q8 = self.get_edge_weight_q8()

        np.maximum(
            self.peak_edge_q24,
            np.where(ef_snap < VAR_Q24, ef_snap, np.uint32(0)),
            out=self.peak_edge_q24,
        )

        if self.execs_total > self._last_est_exec and ew_q8 >= 64.0 * 256.0:
            d_exec = min(256, self.execs_total - self._last_est_exec)
            self._last_est_exec = self.execs_total
            inv_ew_h = 1.0 / ew_q8
            cur_hit_p = np.where(ef_snap < VAR_Q24, np.minimum(1.0, ef_snap.astype(np.float32) * inv_ew_h), 0.0)
            self.edge_est_hits += float(d_exec) * cur_hit_p

        if self.execs_total >= self.N_warm and ew_q8 >= 128.0 * 256.0:
            inv_ew = 1.0 / ew_q8
            cur_rho = np.where(ef_snap < VAR_Q24, np.minimum(1.0, ef_snap.astype(np.float32) * inv_ew), 0.0)
            if not self.long_rho_init:
                self.long_edge_rho[:] = cur_rho
                self.long_rho_init = True
            elif do_decay:
                alpha_l = 0.016  # 128 / 8000 -> W_long = 8,000 multi-cycle horizon (4x W_short)
                self.long_edge_rho *= (1.0 - alpha_l)
                self.long_edge_rho += alpha_l * cur_rho
                self.long_edge_rho[ef_snap >= VAR_Q24] = 0.0
            if do_decay:
                self.peak_edge_rho *= 0.995  # slow-decaying multi-cycle envelope (half-life ~18k execs)
            if self.execs_total >= 512:
                np.maximum(self.peak_edge_rho, self.long_edge_rho, out=self.peak_edge_rho)
                self.peak_edge_rho[ef_snap >= VAR_Q24] = 0.0

        if do_decay and self.coarse_freq:
            pruned = {}
            for p, v in self.coarse_freq.items():
                nv = v * 0.992  # multi-cycle coarse-sketch horizon
                if nv >= 0.05:
                    pruned[p] = nv
            self.coarse_freq = pruned

        self.d_t = len(self.coarse_freq)

        if self.recent_buf:
            edge_tuples = [(r[1], r[2], r[3], r[4]) for r in self.recent_buf]
            novs = np.array([r[5] for r in self.recent_buf], dtype=np.uint8)
            w_arr = np.array([r[6] for r in self.recent_buf], dtype=np.float64)
            rhos = self._bottleneck_eff_batch(ef_snap, ew_q8, edge_tuples)
            valid_mask = rhos <= 1.0
            sat_floor_mask = (rhos >= self.rho_floor) & valid_mask & (novs == 0)
            self.h_t = float(np.sum(w_arr[sat_floor_mask]) / max(1.0, float(np.sum(w_arr))))
            if self.reservoir_buf:
                res_tuples = [(r[1], r[2], r[3], r[4]) for r in self.reservoir_buf]
                res_w = np.array([r[6] for r in self.reservoir_buf], dtype=np.float64)
                res_rhos = self._bottleneck_eff_batch(ef_snap, ew_q8, res_tuples)
                rec_mass = float(np.sum(w_arr))
                res_mass = float(np.sum(res_w))
                frac = min(1.0, len(self.reservoir_buf) / 512.0)
                res_scale = (frac * rec_mass) / max(1.0, res_mass)
                all_rhos = np.concatenate((rhos, res_rhos), axis=0)
                all_w = np.concatenate((w_arr, res_w * res_scale), axis=0)
            else:
                all_rhos = rhos
                all_w = w_arr
            all_valid_mask = all_rhos <= 1.0
            valid_rhos = all_rhos[all_valid_mask]
            valid_w = all_w[all_valid_mask]
            if len(valid_rhos) > 0:
                q_cut = self._weighted_quantile(valid_rhos, valid_w, 1.0 - self.pi_max)
                self.rho_sat = max(self.rho_floor, min(self.rho_cap, q_cut * 0.999))
            else:
                self.rho_sat = self.rho_floor
        else:
            self.rho_sat = self.rho_floor
            self.h_t = 0.0

        cut_q24 = int(self.rho_sat * ew_q8)
        self.sat_edges = int(np.count_nonzero((ef_snap >= cut_q24) & (ef_snap < VAR_Q24)))

        pn = len(self.prog_window)
        if pn > 0:
            edge_sum = sum(rec[0] for rec in self.prog_window)
            st_sum = sum(rec[1] for rec in self.prog_window)
            self.r_cov = edge_sum / float(pn)
            self.r_state = st_sum / float(pn)

        if self.coarse_freq:
            total_mass = sum(self.coarse_freq.values())
            if total_mass > 0.0:
                sorted_c = sorted(self.coarse_freq.items(), key=lambda kv: (-kv[1], kv[0]))[:256]
                top_mass = sum(c for _, c in sorted_c)
                rem_mass = max(0.0, total_mass - top_mass)
                P = {p: c / total_mass for p, c in sorted_c}
                if rem_mass > 0.0:
                    P[-1] = rem_mass / total_mass
                self.P_t = P
                if self.Q_t:
                    self.js_div = self._compute_js(self.P_t, self.Q_t)

        self.cum_profile_sec += (time.perf_counter() - t0)

    @staticmethod
    def _compute_js(P: dict, Q: dict) -> float:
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

    def _select_active_nov_eval_scores(self, ef_snap: np.ndarray, ew_q8: float, max_nov_idx: int = None):
        """Select strictly disjoint label-aligned non-hub V_nov_eval structural anchors (ZERO rare_negs proxy backfill)."""
        pool_total = 0
        non_hub = []
        rho_cut = self.rho_sat
        peak_cut = max(0.24, min(0.38, 1.05 * rho_cut))
        for item, sc in zip(self.V_nov_eval, self.V_nov_eval_scores):
            if max_nov_idx is not None and len(item) > 6 and int(item[6]) >= max_nov_idx:
                continue
            pool_total += 1
            e1, e2, e3, hc = item[1], item[2], item[3], item[4]
            h0 = int(item[5]) if len(item) > 5 else 0
            disc_exec = int(item[8]) if len(item) > 8 else 0
            h0_est = float(item[9]) if len(item) > 9 else 0.0
            age = max(0, self.execs_total - disc_exec)
            rho_b = self._bottleneck_eff_one(ef_snap, ew_q8, e1, e2, e3, hc)
            if rho_b > 1.0:
                continue
            peak_b = self._bottleneck_peak_one(self.peak_edge_rho, ef_snap, e1, e2, e3, hc)
            hits_d = max(0, int(self.edge_hit_count[e1]) - h0)
            est_d = max(0.0, float(self.edge_est_hits[e1]) - h0_est)
            grad_hits = max(64, int(max(0.08, 0.35 * rho_cut) * age))
            grad_est = max(160.0, max(0.12, 0.50 * rho_cut) * float(age))
            if age >= 1024 and (hits_d >= grad_hits or est_d >= grad_est or peak_b >= peak_cut):
                continue
            non_hub.append((rho_b, age, float(sc)))
        if pool_total < self.min_nov_eval or len(non_hub) < self.min_nov_eval:
            return [], False
        below = [sc for rho_b, age, sc in non_hub if (age < 1024 or rho_b < rho_cut)]
        if len(below) >= self.min_nov_eval:
            return below, False
        near_cap = min(0.40, 1.15 * rho_cut)
        near = [(rho_b, sc) for rho_b, age, sc in non_hub if rho_b < near_cap]
        if len(near) < self.min_nov_eval:
            return [], False
        near.sort(key=lambda t: t[0])
        return [sc for _, sc in near[:max(self.min_nov_eval, min(12, len(near)))]], False

    def _eval_at_tau(self, tau: float, use_probes: bool = True, ef_snap: np.ndarray = None, ew_q8: float = None, max_nov_idx: int = None):
        """Evaluate consistent IPW-weighted Prec_HF, Youden-J, un-scaled conservative unseen FPR_N, pred_rate, pi_t, and G_nov(tau)."""
        self._last_eval_used_proxy = False
        if not self.is_trained:
            return False, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0
        if len(self.V_nov_eval) < self.min_nov_eval:
            return False, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0
        if ef_snap is None:
            ef_snap = self.edge_freq
        if ew_q8 is None:
            ew_q8 = self.get_edge_weight_q8()

        active_nov_scores, used_proxy = self._select_active_nov_eval_scores(ef_snap, ew_q8, max_nov_idx=max_nov_idx)
        self._last_eval_used_proxy = used_proxy
        n_nov = len(active_nov_scores)

        pred_pos = 0.0
        true_pos = 0.0
        false_pos = 0.0
        pos_tot = 0.0
        neg_tot = 0.0
        tot_eval = 0.0
        for item in self.V_val_fixed:
            sc = item[0]
            y_obs = item[1]
            w_obs = float(item[2]) if len(item) > 2 else 1.0
            tot_eval += w_obs
            if y_obs == 1:
                pos_tot += w_obs
                if sc >= tau:
                    pred_pos += w_obs
                    true_pos += w_obs
            else:
                neg_tot += w_obs
                if sc >= tau:
                    pred_pos += w_obs
                    false_pos += w_obs

        if use_probes and len(self.V_live_eval) >= 32:
            live_tuples = [(it[1], it[2], it[3], it[4]) for it in self.V_live_eval]
            live_rhos = self._bottleneck_eff_batch(ef_snap, ew_q8, live_tuples)
            live_raw_tot = sum(float(it[6]) for it, r in zip(self.V_live_eval, live_rhos) if float(r) <= 1.0)
            if live_raw_tot > 0.0:
                base_tot = tot_eval if tot_eval > 0.0 else live_raw_tot
                live_frac = min(1.0, len(self.V_live_eval) / 192.0)
                live_scale = (live_frac * base_tot) / live_raw_tot
                rho_cut_ev = self.rho_sat
                for it, r in zip(self.V_live_eval, live_rhos):
                    rf = float(r)
                    if rf > 1.0:
                        continue
                    sc = float(it[0])
                    y_obs = 1 if ((rf >= rho_cut_ev) and (int(it[5]) == 0)) else 0
                    w_obs = float(it[6]) * live_scale
                    tot_eval += w_obs
                    if y_obs == 1:
                        pos_tot += w_obs
                        if sc >= tau:
                            pred_pos += w_obs
                            true_pos += w_obs
                    else:
                        neg_tot += w_obs
                        if sc >= tau:
                            pred_pos += w_obs
                            false_pos += w_obs

        if n_nov < self.min_nov_eval:
            return False, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, n_nov
        fp_nov = sum(1 for sc in active_nov_scores if sc >= tau)
        fpr_n_raw = (float(fp_nov) + 0.25) / (float(n_nov) + 0.50)

        pi_t = pos_tot / max(1.0, tot_eval)
        pred_rate = pred_pos / max(1.0, tot_eval)
        eff_skip = (1.0 - self.epsilon) * pred_rate
        fpr_n_eff = (1.0 - self.epsilon) * fpr_n_raw
        if pred_pos < float(self.m_min) or pos_tot <= 0.0:
            return False, 0.0, 0.0, fpr_n_eff, pred_rate, pi_t, 1.0, n_nov

        prec_hf = true_pos / pred_pos
        tpr_hf = true_pos / pos_tot
        fpr_val_neg = (false_pos / neg_tot) if neg_tot >= 5.0 else fpr_n_raw
        youden_j = tpr_hf - fpr_val_neg
        nov_gain = (1.0 - fpr_n_eff) / max(0.12, 1.0 - eff_skip)
        return True, prec_hf, youden_j, fpr_n_eff, pred_rate, pi_t, nov_gain, n_nov

    def _candidate_taus(self, min_tau: float) -> list:
        cands = set()
        for k in range(12, 25):
            t = round(k * 0.04, 4)
            if min_tau <= t < 1.0 - 1e-6:
                cands.add(t)
        if self.V_val_fixed:
            arr = np.fromiter((item[0] for item in self.V_val_fixed), dtype=np.float64, count=len(self.V_val_fixed))
            for q in np.linspace(0.08, 0.97, 48):
                t = round(float(np.quantile(arr, q)), 4)
                if min_tau <= t < 1.0 - 1e-6:
                    cands.add(t)
        for sc in self.V_nov_eval_scores:
            t = round(float(sc) + 1e-4, 4)
            if min_tau <= t < 1.0 - 1e-6:
                cands.add(t)
        return sorted(cands)

    def _sweep_tau(self, min_tau: float, use_probes: bool, ef_snap: np.ndarray = None, ew_q8: float = None, max_nov_idx: int = None):
        """Select admissible tau with pred_rate <= s_max and tight unseen FPR_N <= tau_fpr maximizing G_nov(tau)."""
        best = None
        for tau in self._candidate_taus(min_tau):
            stats = self._eval_at_tau(tau, use_probes=use_probes, ef_snap=ef_snap, ew_q8=ew_q8, max_nov_idx=max_nov_idx)
            d_ok, prec, yj, fpr, prate, pi_t, ng, n_nov = stats
            prec_req = max(self.tau_prec_floor, pi_t + 0.20 * (1.0 - pi_t))
            if (
                d_ok
                and (prate <= self.s_max)
                and (prec >= prec_req)
                and (yj >= self.tau_youden)
                and (fpr <= self.tau_fpr)
                and (ng >= self.tau_gain)
            ):
                key = (round(ng, 4), tau)
                if best is None or key > best[0]:
                    best = (key, tau, stats, self._last_eval_used_proxy)
        if best is not None:
            self._last_eval_used_proxy = best[3]
            return best[1], best[2]
        return None, None

    def _apply_tau_stats(self, tau: float, stats: tuple, ok: bool):
        d_ok, prec, yj, fpr, prate, pi_t, ng, n_nov = stats
        self.tau_on = tau
        self.tau_cool = tau if self.mode == "no_cooldown" else min(0.99, round(tau + 0.5 * (1.0 - tau), 4))
        self.d_on, self.prec_hf_on, self.youden_j, self.fpr_n_on, self.val_pred_rate, self.pi_t, self.nov_gain, self.active_nov_eval_n = (
            d_ok, prec, yj, fpr, prate, pi_t, ng, n_nov
        )
        self.nov_tail_proxy_used = self._last_eval_used_proxy
        self.rel_on_ok = ok
        if self.shm_mm is not None:
            tau_u8 = int(max(120, min(252, round(self.tau_on * 255.0))))
            struct.pack_into("<I", self.shm_mm, 56, tau_u8)

    def _calibrate_threshold(self, ef_snap: np.ndarray = None, ew_q8: float = None):
        if not self.is_trained:
            self.rel_on_ok = False
            return
        if self.mode == "no_gate":
            stats = self._eval_at_tau(0.65, use_probes=False, ef_snap=ef_snap, ew_q8=ew_q8)
            self._apply_tau_stats(0.65, stats, ok=True)
            return

        best_tau, best_stats = self._sweep_tau(min_tau=0.50, use_probes=False, ef_snap=ef_snap, ew_q8=ew_q8)
        if best_tau is not None:
            self._apply_tau_stats(best_tau, best_stats, ok=True)
        else:
            stats = self._eval_at_tau(0.72, use_probes=False, ef_snap=ef_snap, ew_q8=ew_q8)
            self._apply_tau_stats(0.72, stats, ok=False)

    def _refresh_live_validation(self, ef_snap: np.ndarray = None, ew_q8: float = None):
        if not self.is_trained:
            self.rel_on_ok = False
            self._update_gate_open()
            return
        if self.mode == "no_gate":
            self.rel_on_ok = True
            self._update_gate_open()
            return

        stats = self._eval_at_tau(self.tau_on, use_probes=True, ef_snap=ef_snap, ew_q8=ew_q8)
        d_ok, prec, yj, fpr, prate, pi_t, ng, n_nov = stats
        self.d_on, self.prec_hf_on, self.youden_j, self.fpr_n_on, self.val_pred_rate, self.pi_t, self.nov_gain, self.active_nov_eval_n = (
            d_ok, prec, yj, fpr, prate, pi_t, ng, n_nov
        )
        self.nov_tail_proxy_used = self._last_eval_used_proxy
        prec_req = max(self.tau_prec_floor, pi_t + 0.20 * (1.0 - pi_t))

        if self.rel_on_ok:
            if (not d_ok) or (prate > self.s_max + 0.03) or (prec < prec_req - 0.05) or (yj < self.tau_youden - 0.05) or (fpr > self.tau_fpr + 0.020) or (ng < 1.08):
                new_tau, new_stats = self._sweep_tau(min_tau=0.50, use_probes=True, ef_snap=ef_snap, ew_q8=ew_q8)
                if new_tau is not None:
                    self._apply_tau_stats(new_tau, new_stats, ok=True)
                    self.step_up_count += 1
                elif self.mode != "no_adapt" and self.nov_seen_count > self.trained_nov_seen:
                    hz_tau, hz_stats = self._sweep_tau(
                        min_tau=max(0.75, self.tau_on),
                        use_probes=True,
                        ef_snap=ef_snap,
                        ew_q8=ew_q8,
                        max_nov_idx=self.trained_nov_seen,
                    )
                    if hz_tau is not None:
                        self.ood_drift_retrain = True
                        self._apply_tau_stats(hz_tau, hz_stats, ok=True)
                        self.cooldown_rem = max(self.cooldown_rem, self.N_cool * 2)
                        self.step_up_count += 1
                    else:
                        self.ood_drift_retrain = True
                        self.rel_on_ok = False
                else:
                    self.rel_on_ok = False
        else:
            new_tau, new_stats = self._sweep_tau(min_tau=0.50, use_probes=True, ef_snap=ef_snap, ew_q8=ew_q8)
            if new_tau is not None:
                self._apply_tau_stats(new_tau, new_stats, ok=True)

        self._update_gate_open()

    def _update_gate_open(self):
        if self.pending_train or not self.is_trained:
            self.gate_open = 0
            return
        if self.mode == "no_gate":
            self.gate_open = 1
            return
        self.gate_open = 1 if ((self.h_t >= self.tau_h) and self.rel_on_ok) else 0

    @torch.no_grad()
    def _score_batch_u8(self, X_u8: np.ndarray) -> np.ndarray:
        n = len(X_u8)
        if n == 0:
            return np.zeros((0,), dtype=np.float32)
        if self.mode == "freqhash":
            return self.hash_model.score_batch(X_u8)
        self.cnn.eval()
        if 1 <= n <= 16 and self.cnn_infer_16 is not None:
            self._buf_16[:n].copy_(torch.from_numpy(X_u8).view(n, ENC_CH, ENC_LEN), non_blocking=False)
            return torch.sigmoid(self.cnn_infer_16(self._buf_16)[:n]).cpu().numpy()
        if 17 <= n <= 32 and self.cnn_infer_32 is not None:
            self._buf_32[:n].copy_(torch.from_numpy(X_u8).view(n, ENC_CH, ENC_LEN), non_blocking=False)
            return torch.sigmoid(self.cnn_infer_32(self._buf_32)[:n]).cpu().numpy()
        out = []
        for i in range(0, n, 256):
            chunk = X_u8[i:i + 256].astype(np.int64)
            t = torch.from_numpy(chunk).view(-1, ENC_CH, ENC_LEN).to(self.device)
            probs = torch.sigmoid(self.cnn(t)).cpu().numpy()
            out.append(probs)
        return np.concatenate(out, axis=0)

    @torch.no_grad()
    def _score_single_u8(self, enc_3ch: np.ndarray) -> float:
        t0 = time.perf_counter()
        if self.mode == "freqhash":
            sc = self.hash_model.score_one(enc_3ch)
        else:
            self._buf_1.copy_(torch.from_numpy(enc_3ch).view(1, ENC_CH, ENC_LEN), non_blocking=False)
            sc = float(torch.sigmoid(self.cnn_infer_1(self._buf_1)).item())
        self.cum_py_infer_sec += (time.perf_counter() - t0)
        return sc

    def _stratified_block_holdout(self, recs: list, n_recent: int, val_n: int, nov_trn_ids: set) -> list:
        """Hamilton dual-stratum (50/50 recent/reservoir) state-stratified 4-exec block hold-out.

        Guarantees zero active-state starvation even at full campaign pool (len(recs)=6,144),
        preserves 50/50 recent-vs-reservoir balance, keeps 4-exec micro-batch bursts grouped,
        and never truncates val_idx in dictionary insertion order.
        """
        rec_blocks = {}
        res_blocks = {}
        for seg_s, seg_e, bmap in ((0, n_recent, rec_blocks), (n_recent, len(recs), res_blocks)):
            for blk_start in range(seg_s, seg_e, 4):
                blk = [
                    j for j in range(blk_start, min(seg_e, blk_start + 4))
                    if id(recs[j][0]) not in nov_trn_ids
                ]
                if not blk:
                    continue
                enc_m = recs[blk[0]][0][1]
                sid = int(enc_m[7]) | (int(enc_m[8]) << 8)
                bmap.setdefault(sid, []).append(blk)

        for bmap in (rec_blocks, res_blocks):
            for blks in bmap.values():
                self.rng.shuffle(blks)

        rec_cap = sum(len(v) for v in rec_blocks.values())
        res_cap = sum(len(v) for v in res_blocks.values())
        tot_blks_all = rec_cap + res_cap
        tot_elig_all = sum(len(b) for m in (rec_blocks, res_blocks) for blks in m.values() for b in blks)
        if tot_blks_all == 0 or tot_elig_all == 0:
            return []

        avg_blk = max(1.0, float(tot_elig_all) / float(tot_blks_all))
        tot_target_blks = min(tot_blks_all, max(1, int(round(float(val_n) / avg_blk))))
        n_res_tot = max(0, len(recs) - n_recent)

        if rec_cap > 0 and res_cap > 0 and n_res_tot > 0:
            res_w_frac = min(1.0, float(n_res_tot) / 512.0)
            res_share = res_w_frac / (1.0 + res_w_frac)
            target_res_blks = min(res_cap, max(1, int(round(tot_target_blks * res_share))))
            target_rec_blks = min(rec_cap, max(1, tot_target_blks - target_res_blks))
            if target_rec_blks + target_res_blks < tot_target_blks:
                rem = tot_target_blks - (target_rec_blks + target_res_blks)
                add_r = min(rem, rec_cap - target_rec_blks)
                target_rec_blks += add_r
                target_res_blks += min(rem - add_r, res_cap - target_res_blks)
        elif rec_cap > 0:
            target_rec_blks = min(rec_cap, tot_target_blks)
            target_res_blks = 0
        else:
            target_rec_blks = 0
            target_res_blks = min(res_cap, tot_target_blks)

        def _allocate_stratum(bmap: dict, target_b: int, other_bmap: dict, already_covered: set) -> dict:
            if target_b <= 0 or not bmap:
                return {}
            tot_b = sum(len(v) for v in bmap.values())
            sids = list(bmap.keys())
            self.rng.shuffle(sids)
            alloc = {}
            rema = []
            used = 0
            for sid in sids:
                m = len(bmap[sid])
                tot_m = m + len(other_bmap.get(sid, []))
                max_hold = (m - 1) if (tot_m == m and m >= 2) else m
                exact = (float(target_b) * float(m)) / max(1.0, float(tot_b))
                base = min(max_hold, int(math.floor(exact)))
                alloc[sid] = base
                used += base
                if base < max_hold:
                    need_cov = 1 if (tot_m >= 3 and (sid not in already_covered) and base == 0) else 0
                    rema.append((need_cov, exact - math.floor(exact), self.rng.random(), sid, max_hold))
            rema.sort(reverse=True)
            for _, _, _, sid, max_hold in rema:
                if used >= target_b:
                    break
                if alloc[sid] < max_hold:
                    alloc[sid] += 1
                    used += 1
            if used < target_b:
                for sid in sids:
                    m = len(bmap[sid])
                    tot_m = m + len(other_bmap.get(sid, []))
                    max_hold = (m - 1) if (tot_m == m and m >= 2) else m
                    while used < target_b and alloc[sid] < max_hold:
                        alloc[sid] += 1
                        used += 1
            return alloc

        alloc_rec = _allocate_stratum(rec_blocks, target_rec_blks, res_blocks, set())
        covered = {sid for sid, k in alloc_rec.items() if k > 0}
        alloc_res = _allocate_stratum(res_blocks, target_res_blks, rec_blocks, covered)

        all_sids = list(set(rec_blocks.keys()) | set(res_blocks.keys()))
        self.rng.shuffle(all_sids)
        for sid in all_sids:
            tot_m = len(rec_blocks.get(sid, [])) + len(res_blocks.get(sid, []))
            if tot_m >= 3 and (alloc_rec.get(sid, 0) + alloc_res.get(sid, 0)) == 0:
                order_pair = (
                    ((alloc_res, res_blocks), (alloc_rec, rec_blocks))
                    if len(res_blocks.get(sid, [])) >= len(rec_blocks.get(sid, []))
                    else ((alloc_rec, rec_blocks), (alloc_res, res_blocks))
                )
                for alloc_m, bmap in order_pair:
                    if len(bmap.get(sid, [])) > 0:
                        donors = [d for d, k in alloc_m.items() if k >= 2]
                        if donors:
                            donor = max(donors, key=lambda d: alloc_m[d])
                            alloc_m[donor] -= 1
                            alloc_m[sid] = alloc_m.get(sid, 0) + 1
                            break

        val_idx = []
        for sid, k in alloc_rec.items():
            for b in rec_blocks[sid][:k]:
                val_idx.extend(b)
        for sid, k in alloc_res.items():
            for b in res_blocks[sid][:k]:
                val_idx.extend(b)
        return val_idx

    def _train_or_update(self, initial: bool = False):
        t0 = time.perf_counter()
        self.pending_train = False
        self.last_train_attempt_exec = self.execs_total
        ef_snap = self.edge_freq.copy()
        ew_q8 = self.get_edge_weight_q8()
        self._decay_and_recompute_profile(do_decay=False, ef_snap=ef_snap, ew_q8=ew_q8)

        if self.h_t < self.tau_h and self.mode != "no_gate":
            self.rel_on_ok = False
            self.gate_open = 0
            self.execs_since_train = 0
            self.last_train_wall = time.monotonic()
            self.cum_train_sec += (time.perf_counter() - t0)
            return

        n_recent = len(self.recent_buf)
        recs = list(self.recent_buf) + list(self.reservoir_buf)
        if len(recs) < 180:
            self.cum_train_sec += (time.perf_counter() - t0)
            return

        edge_tuples = [(r[1], r[2], r[3], r[4]) for r in recs]
        rhos = self._bottleneck_eff_batch(ef_snap, ew_q8, edge_tuples)
        rho_cut = self.rho_sat

        # Hamilton dual-stratum (50/50 recent/reservoir) state-stratified 4-exec block hold-out (v4.8.3)
        val_n = min(400, max(48, int(0.18 * len(recs))))
        nov_trn_ids = {id(item[0]) for item in self.V_nov_train}
        val_idx = self._stratified_block_holdout(recs, n_recent, val_n, nov_trn_ids)
        val_set = set(val_idx)
        trn_all_idx = [i for i in range(len(recs)) if i not in val_set]
        self.rng.shuffle(trn_all_idx)

        # Strictly label-aligned non-hub structural novelty anchors from V_nov_train (disjoint from V_nov_eval & V_val_fixed)
        non_hub_trn = []
        peak_cut_trn = max(0.24, min(0.38, 1.05 * rho_cut))
        for item in self.V_nov_train:
            e1, e2, e3, hc = item[1], item[2], item[3], item[4]
            h0 = int(item[5]) if len(item) > 5 else 0
            disc_exec = int(item[8]) if len(item) > 8 else 0
            h0_est = float(item[9]) if len(item) > 9 else 0.0
            age = max(0, self.execs_total - disc_exec)
            rho_b = self._bottleneck_eff_one(ef_snap, ew_q8, e1, e2, e3, hc)
            if rho_b > 1.0:
                continue
            peak_b = self._bottleneck_peak_one(self.peak_edge_rho, ef_snap, e1, e2, e3, hc)
            hits_d = max(0, int(self.edge_hit_count[e1]) - h0)
            est_d = max(0.0, float(self.edge_est_hits[e1]) - h0_est)
            grad_hits = max(64, int(max(0.08, 0.35 * rho_cut) * age))
            grad_est = max(160.0, max(0.12, 0.50 * rho_cut) * float(age))
            if age >= 1024 and (hits_d >= grad_hits or est_d >= grad_est or peak_b >= peak_cut_trn):
                continue
            non_hub_trn.append((rho_b, age, item[0]))
        below_nov_trn = [enc for rho_b, age, enc in non_hub_trn if (age < 1024 or rho_b < rho_cut)]
        if len(below_nov_trn) < min(12, len(non_hub_trn)):
            near_cap_t = min(0.40, 1.15 * rho_cut)
            near_t = [(rho_b, enc) for rho_b, age, enc in non_hub_trn if rho_b < near_cap_t]
            near_t.sort(key=lambda t: t[0])
            below_nov_trn = [enc for _, enc in near_t[:min(12, len(near_t))]]

        if self.mode == "freqhash":
            # Fit non-strawman coarse sketch on full held-out-clean training split (trn_all_idx)
            self.hash_model.fit_records(recs, rhos, trn_all_idx, rho_cut, nov_neg_encs=below_nov_trn)
        else:
            trn_rec_w = sum(float(recs[i][6]) for i in trn_all_idx if i < n_recent)
            trn_res_w = sum(float(recs[i][6]) for i in trn_all_idx if i >= n_recent)
            if trn_rec_w > 0.0 and trn_res_w > 0.0 and self.reservoir_buf:
                trn_frac = min(1.0, len(self.reservoir_buf) / 512.0)
                trn_res_scale = (trn_frac * trn_rec_w) / trn_res_w
            else:
                trn_res_scale = 1.0

            pos_pool = []
            neg_pool = []
            nov_neg_pinned = []
            trn_enc_ids = set()
            for idx in trn_all_idx:
                enc, _, _, _, _, nov_any, ipw_w = recs[idx]
                rho_i = float(rhos[idx])
                if rho_i > 1.0:
                    continue
                trn_enc_ids.add(id(enc))
                w_raw = float(ipw_w) * (1.0 if idx < n_recent else trn_res_scale)
                if (rho_i >= rho_cut) and (nov_any == 0):
                    pos_pool.append((enc, 1.0, w_raw, 1.0))
                elif nov_any == 1:
                    nov_neg_pinned.append((enc, 0.0, w_raw, self.omega_nov))
                else:
                    neg_pool.append((enc, 0.0, w_raw, 1.0))

            for enc_nov in below_nov_trn:
                if id(enc_nov) not in trn_enc_ids:
                    nov_neg_pinned.append((enc_nov, 0.0, 1.0, self.omega_nov))

            if len(pos_pool) < 10 or (len(neg_pool) + len(nov_neg_pinned)) < 10:
                self.execs_since_train = 0
                self.last_train_wall = time.monotonic()
                self.cum_train_sec += (time.perf_counter() - t0)
                return

            cap_half = self.M_train // 2
            if len(pos_pool) > cap_half:
                pos_sel = sorted(
                    pos_pool,
                    key=lambda c: -math.log(max(1e-12, self.rng.random())) / max(1e-6, c[2]),
                )[:cap_half]
            else:
                pos_sel = list(pos_pool)
            rem_neg = max(0, cap_half - len(nov_neg_pinned))
            if len(neg_pool) > rem_neg:
                neg_sub = sorted(
                    neg_pool,
                    key=lambda c: -math.log(max(1e-12, self.rng.random())) / max(1e-6, c[2]),
                )[:rem_neg]
            else:
                neg_sub = list(neg_pool)
            neg_sel = list(nov_neg_pinned[:cap_half]) + neg_sub

            pos_raw_sum = sum(c[2] for c in pos_sel)
            neg_raw_sum = sum(c[2] for c in neg_sel)
            base_neg_scale = min(6.0, max(0.35, pos_raw_sum / max(1e-6, neg_raw_sum)))
            comb = [(c[0], c[1], c[2] * c[3]) for c in pos_sel] + [
                (c[0], c[1], c[2] * base_neg_scale * c[3]) for c in neg_sel
            ]
            self.rng.shuffle(comb)
            X_np = np.stack([c[0] for c in comb], axis=0)
            y_np = np.array([c[1] for c in comb], dtype=np.float32)
            w_np = np.array([c[2] for c in comb], dtype=np.float32)
            w_mean = float(np.mean(w_np))
            if w_mean > 1e-6:
                w_np = w_np / w_mean

            X_t = torch.from_numpy(X_np.astype(np.int64)).view(-1, ENC_CH, ENC_LEN)
            y_t = torch.from_numpy(y_np)
            w_t = torch.from_numpy(w_np)
            ds = TensorDataset(X_t, y_t, w_t)
            bs = 32 if len(comb) < 500 else self.batch_size
            loader = DataLoader(ds, batch_size=bs, shuffle=True, drop_last=False)

            need_fresh = initial or ((not self.rel_on_ok) and (self.retrain_count <= 2))
            if need_fresh and (not initial):
                self.cnn = SeqDPDNetCNN().to(self.device)
                self.optimizer = torch.optim.Adam(self.cnn.parameters(), lr=self.lr, weight_decay=5e-4)
            elif not initial:
                fresh_cnn = SeqDPDNetCNN().to(self.device)
                with torch.no_grad():
                    for p, fp in zip(self.cnn.parameters(), fresh_cnn.parameters()):
                        p.mul_(0.92).add_(fp, alpha=0.08)
                self.optimizer = torch.optim.Adam(self.cnn.parameters(), lr=0.75 * self.lr, weight_decay=5e-4)
            else:
                for pg in self.optimizer.param_groups:
                    pg["lr"] = self.lr
                    pg["weight_decay"] = 5e-4

            n_batches = max(1, math.ceil(len(comb) / float(bs)))
            if need_fresh:
                epochs = min(18, max(6, math.ceil(64.0 / n_batches)))
            else:
                epochs = min(8, max(self.inc_epochs, math.ceil(24.0 / n_batches)))

            loss_fn = nn.BCEWithLogitsLoss(reduction="none")
            self.cnn.train()
            for _ in range(epochs):
                for bx, by, bw in loader:
                    bx = bx.to(self.device)
                    by = by.to(self.device)
                    bw = bw.to(self.device)
                    self.optimizer.zero_grad()
                    logits = self.cnn(bx)
                    loss = (loss_fn(logits, by) * bw).mean() + 0.016 * (logits.pow(2)).mean()
                    loss.backward()
                    self.optimizer.step()
            self.cnn.eval()
            self.cnn_infer_1 = self.cnn
            self.cnn_infer_16 = self.cnn
            self.cnn_infer_32 = self.cnn

        self.is_trained = True
        self.trained_nov_seen = self.nov_seen_count
        self.ood_drift_retrain = False
        self.Q_t = dict(self.P_t)
        self.js_div = 0.0
        self.execs_since_train = 0
        self.on_cands_since_train = 0
        self.on_skips_since_train = 0
        self.last_train_wall = time.monotonic()
        self.retrain_count += 1

        val_valid = [i for i in val_idx if float(rhos[i]) <= 1.0]
        if val_valid:
            val_X = np.stack([recs[i][0] for i in val_valid], axis=0)
            val_scores = self._score_batch_u8(val_X)
            self.val_score_p90 = float(np.percentile(val_scores, 90))
            self.val_score_max = float(np.max(val_scores))
            val_rec_w = sum(float(recs[i][6]) for i in val_valid if i < n_recent)
            val_res_w = sum(float(recs[i][6]) for i in val_valid if i >= n_recent)
            if val_rec_w > 0.0 and val_res_w > 0.0 and self.reservoir_buf:
                val_frac = min(1.0, len(self.reservoir_buf) / 512.0)
                val_res_scale = (val_frac * val_rec_w) / val_res_w
            else:
                val_res_scale = 1.0
            self.V_val_fixed = [
                (
                    float(sc),
                    1 if ((float(rhos[i]) >= rho_cut) and (recs[i][5] == 0)) else 0,
                    float(recs[i][6]) * (1.0 if i < n_recent else val_res_scale),
                    float(rhos[i]),
                    i < n_recent,
                )
                for sc, i in zip(val_scores, val_valid)
            ]
        else:
            self.V_val_fixed = []
        self.V_probe.clear()
        self.V_live_eval.clear()

        if len(self.V_nov_eval) > 0:
            nov_X = np.stack([item[0] for item in self.V_nov_eval], axis=0)
            nov_scores = self._score_batch_u8(nov_X)
            self.V_nov_eval_scores = [float(s) for s in nov_scores]

        self._calibrate_threshold(ef_snap=ef_snap, ew_q8=ew_q8)
        self._update_gate_open()
        if self.rel_on_ok:
            self.consec_failed_retrains = 0
        else:
            self.consec_failed_retrains += 1
        self.cum_train_sec += (time.perf_counter() - t0)

    def handle_score(self, enc_3ch: np.ndarray, c_ipc_us: int, c_cand_gen: int):
        if c_ipc_us > 0:
            self.cum_c_ipc_infer_sec = max(self.cum_c_ipc_infer_sec, c_ipc_us / 1e6)
        self.candidates_gen = max(self.candidates_gen + 1, c_cand_gen)

        if not self.is_trained:
            self.active_mode = "WARMUP"
            self.mode_counts["WARMUP"] += 1
            self.candidates_run += 1
            return DECISION_RUN, 0

        if self.gate_open == 0 or self.pending_train:
            self.active_mode = "OFF"
            self.mode_counts["OFF"] += 1
            self.candidates_run += 1
            return DECISION_RUN, 0

        if self.cooldown_rem > 0 and self.mode != "no_cooldown":
            self.active_mode = "COOLDOWN"
            tau = self.tau_cool
            self.cooldown_rem -= 1
        else:
            self.active_mode = "ON"
            tau = self.tau_on
        self.mode_counts[self.active_mode] += 1
        if self.active_mode == "ON":
            self.on_cands_since_train += 1

        score = self._score_single_u8(enc_3ch)
        score_i = int(max(1, min(10000, round(score * 10000.0))))

        if (score_i / 10000.0) >= tau:
            if self.active_mode == "ON":
                self.on_skips_since_train += 1
            if self.rng.random() < self.epsilon:
                self.candidates_run += 1
                return DECISION_PROBE, score_i
            self.candidates_skip += 1
            return DECISION_SKIP, score_i

        self.candidates_run += 1
        return DECISION_RUN, score_i

    def handle_score_batch(self, batch_u8: np.ndarray, k_slot: int, c_ipc_us: int, c_cand_gen: int):
        """Pure calibrated threshold batch admission (ZERO argmin tournament truncation; exact calibration-inference invariance)."""
        n = len(batch_u8)
        if c_ipc_us > 0:
            self.cum_c_ipc_infer_sec = max(self.cum_c_ipc_infer_sec, c_ipc_us / 1e6)
        self.candidates_gen = max(self.candidates_gen + n, c_cand_gen)

        decs = [DECISION_RUN] * n
        scs = [0] * n
        if (not self.is_trained) or (self.gate_open == 0) or self.pending_train:
            mkey = "WARMUP" if not self.is_trained else "OFF"
            self.active_mode = mkey
            self.mode_counts[mkey] += n
            self.candidates_run += n
            return decs, scs

        t0 = time.perf_counter()
        probs = self._score_batch_u8(batch_u8)
        self.cum_py_infer_sec += (time.perf_counter() - t0)

        for idx in range(n):
            if self.cooldown_rem > 0 and self.mode != "no_cooldown":
                self.active_mode = "COOLDOWN"
                tau = self.tau_cool
                self.cooldown_rem -= 1
            else:
                self.active_mode = "ON"
                tau = self.tau_on
            self.mode_counts[self.active_mode] += 1
            if self.active_mode == "ON":
                self.on_cands_since_train += 1
            sc = float(probs[idx])
            scs[idx] = int(max(1, min(10000, round(sc * 10000.0))))
            if (scs[idx] / 10000.0) >= tau:
                if self.active_mode == "ON":
                    self.on_skips_since_train += 1
                if self.rng.random() < self.epsilon:
                    decs[idx] = DECISION_PROBE
                    self.candidates_run += 1
                else:
                    decs[idx] = DECISION_SKIP
                    self.candidates_skip += 1
            else:
                decs[idx] = DECISION_RUN
                self.candidates_run += 1

        return decs, scs

    def handle_sens(self, batch_32: np.ndarray, c_ipc_us: int) -> bytes:
        if c_ipc_us > 0:
            self.cum_c_ipc_infer_sec = max(self.cum_c_ipc_infer_sec, c_ipc_us / 1e6)
        self.sens_queries += 1
        if (not self.is_trained) or (self.mode == "freqhash"):
            return bytes([0] * SENS_BLOCKS)
        t0 = time.perf_counter()
        probs = self._score_batch_u8(batch_32[:SENS_BLOCKS])
        self.cum_py_infer_sec += (time.perf_counter() - t0)
        return bytes(int(max(0, min(255, round(float(p) * 255.0)))) for p in probs)

    def ingest_feedback_fast(self, enc_3ch: np.ndarray, coarse_hash: int,
                             e1: int, e2: int, e3: int, hit_cnt: int,
                             new_cov: int, new_edge: int, new_state: int,
                             exec_us: int, is_probe: int, score_i: int,
                             c_ipc_infer_us: int, c_cand_gen: int):
        self.execs_total += 1
        self.execs_since_train += 1
        self.all_exec_us_sum += exec_us
        ipw_w = self.ipw_probe if is_probe == 1 else 1.0
        if self.shm_mm is None:
            self._sim_decay_ctr += 1
            if (self._sim_decay_ctr % 64) == 0:
                self._sim_edge_weight_q8 = (self._sim_edge_weight_q8 * 248) >> 8
            self._sim_edge_weight_q8 += int(256 * round(ipw_w))

        if c_ipc_infer_us > 0:
            self.cum_c_ipc_infer_sec = max(self.cum_c_ipc_infer_sec, c_ipc_infer_us / 1e6)
        if c_cand_gen > self.candidates_gen:
            delta_fast = c_cand_gen - self.candidates_gen
            self.candidates_gen = c_cand_gen
            self.candidates_run += delta_fast
            mkey = "WARMUP" if not self.is_trained else "OFF"
            self.active_mode = mkey
            self.mode_counts[mkey] += delta_fast

        self.coarse_freq[coarse_hash] = self.coarse_freq.get(coarse_hash, 0.0) + ipw_w
        if hit_cnt >= 1 and int(self.edge_freq[e1]) < VAR_Q24:
            self.edge_hit_count[e1] += 1

        # Only genuine structural discoveries (hnb==2 new edge or new IPSM state) enter novelty anchors;
        # hnb==1 hit-count-bucket wobbles on saturated hubs must NOT pollute V_nov_eval / V_nov_train!
        nov_major = 1 if (new_edge > 0 or new_state > 0) else 0
        self.prog_window.append((1 if new_edge > 0 else 0, 1 if new_state > 0 else 0))

        enc_copy = enc_3ch.copy()

        routed_to_eval_nov = False
        if nov_major == 1:
            nov_idx = self.nov_seen_count
            self.nov_seen_count += 1
            self.consec_failed_retrains = 0
            h0 = int(self.edge_hit_count[e1])
            h0_est = float(self.edge_est_hits[e1])
            state_id = int(enc_copy[1, 7]) | (int(enc_copy[1, 8]) << 8)
            pre_sc = (score_i / 10000.0) if score_i > 0 else (self._score_single_u8(enc_copy) if self.is_trained else 0.0)
            item_nov = (enc_copy, e1, e2, e3, hit_cnt, h0, nov_idx, state_id, self.execs_total, h0_est)
            if nov_idx % 2 == 0:
                routed_to_eval_nov = True
                self._append_stratified_nov(self.V_nov_eval, self.V_nov_eval_scores, item_nov, pre_sc)
            else:
                self._append_stratified_nov(self.V_nov_train, None, item_nov, None)

        if not routed_to_eval_nov:
            new_item = (enc_copy, e1, e2, e3, hit_cnt, nov_major, ipw_w)
            if len(self.recent_buf) == self.N_recent:
                evicted = self.recent_buf[0]
                self.reservoir_seen += 1
                if len(self.reservoir_buf) < self.N_res:
                    self.reservoir_buf.append(evicted)
                else:
                    j = self.rng.randrange(self.reservoir_seen)
                    if j < self.N_res:
                        self.reservoir_buf[j] = evicted
            self.recent_buf.append(new_item)

        if new_state == 1 and self.mode != "no_cooldown":
            self.cooldown_rem = self.N_cool

        if self.is_trained and score_i > 0:
            w_ht = (1.0 / max(1e-4, self.epsilon)) if is_probe == 1 else 1.0
            self.V_live_eval.append((score_i / 10000.0, e1, e2, e3, hit_cnt, nov_major, w_ht))

        if is_probe == 1:
            self.probe_count += 1
            self.probe_exec_us_sum += exec_us
            ew_q8 = self.get_edge_weight_q8()
            rho_now = self._bottleneck_eff_one(self.edge_freq, ew_q8, e1, e2, e3, hit_cnt)
            if rho_now <= 1.0:
                y_obs = 1 if ((rho_now >= self.rho_sat) and (nov_major == 0)) else 0
                self.V_probe.append((score_i / 10000.0, y_obs))

        if (not self.is_trained) and (self.execs_total >= self.N_warm):
            if (self.execs_total - self.last_train_attempt_exec >= self.decay_step) or (self.last_train_attempt_exec == 0):
                self.pending_train = True
                self.gate_open = 0
        elif self.is_trained and (self.execs_total - self.last_stats_exec >= self.decay_step):
            self.pending_profile = True

    def check_profile_and_schedule_train(self):
        """Lightweight (< 1.5 ms) profile refresh & drift check; sets pending_train + gate_open=0 if due."""
        self._sync_ood_rescues()
        if not self.pending_profile:
            return
        self.pending_profile = False
        self.last_stats_exec = self.execs_total
        ef_snap = self.edge_freq.copy()
        ew_q8 = self.get_edge_weight_q8()
        self._decay_and_recompute_profile(do_decay=True, ef_snap=ef_snap, ew_q8=ew_q8)
        self._refresh_live_validation(ef_snap=ef_snap, ew_q8=ew_q8)

        if self.mode != "no_adapt":
            now = time.monotonic()
            elapsed = max(1.0, now - self.start_wall)
            since_tr_sec = now - self.last_train_wall
            budget_ok = (self.cum_train_sec / elapsed) <= self.beta_max

            exec_rate = self.execs_total / elapsed
            if self.ood_drift_retrain:
                ood_req = 96 if exec_rate < 4.0 else 128
                interval_ok = (self.execs_since_train >= ood_req) and (since_tr_sec >= min(75.0, self.min_recover_sec * 3.0))
            elif not self.rel_on_ok:
                rec_base = 96 if exec_rate < 4.0 else self.N_retrain_recover
                backoff_sec = min(600.0, self.min_recover_sec * (2 ** min(5, self.consec_failed_retrains)))
                rec_exec_req = max(rec_base, int(backoff_sec * exec_rate * 0.5)) if backoff_sec > 0.0 else rec_base
                interval_ok = (self.execs_since_train >= rec_exec_req) and (since_tr_sec >= backoff_sec)
            elif self.retrain_count == 1 and self.execs_total >= 640:
                interval_ok = True
            else:
                fast_exec_req = max(self.N_retrain, int(self.min_retrain_sec * exec_rate)) if self.min_retrain_sec > 0.0 else self.N_retrain
                fast_ok = (self.execs_since_train >= fast_exec_req) and (since_tr_sec >= self.min_retrain_sec)
                slow_ok = (exec_rate < 8.0) and (self.execs_since_train >= self.N_retrain_slow) and (since_tr_sec >= self.slow_retrain_sec)
                interval_ok = fast_ok or slow_ok

            if budget_ok and interval_ok:
                prec_req = max(self.tau_prec_floor, self.pi_t + 0.20 * (1.0 - self.pi_t))
                trig_prec = self.d_on and (self.prec_hf_on < prec_req - 0.05)
                trig_yj = self.d_on and (self.youden_j < self.tau_youden - 0.05)
                trig_fpr = self.fpr_n_on > self.tau_fpr + 0.020
                trig_js = self.js_div > self.tau_js
                trig_starved = (not self.rel_on_ok) or self.ood_drift_retrain
                live_on_rate = self.on_skips_since_train / float(max(1, self.on_cands_since_train))
                trig_cov_shift = (
                    (self.on_cands_since_train >= 1024)
                    and (self.h_t >= self.tau_h)
                    and (self.val_pred_rate >= 0.25)
                    and (live_on_rate < 0.22 * self.val_pred_rate)
                )
                trig_consolidate = (self.retrain_count == 1 and self.execs_total >= 640)
                if trig_prec or trig_yj or trig_fpr or trig_js or trig_starved or trig_cov_shift or trig_consolidate:
                    self.pending_train = True
                    self.gate_open = 0

    def run_pending_train_if_due(self):
        """Run training ONLY during CMD_FEEDBACK (never blocks scoring IPC)."""
        self.check_profile_and_schedule_train()
        if self.pending_train:
            initial = not self.is_trained
            self._train_or_update(initial=initial)
            self.last_stats_exec = self.execs_total
            self.flush_metrics(force=True)
        else:
            self.flush_metrics(force=False)

    def handle_feedback(self, enc_3ch: np.ndarray, coarse_hash: int,
                        e1: int, e2: int, e3: int, hit_cnt: int,
                        new_cov: int, new_edge: int, new_state: int,
                        exec_us: int, is_probe: int, score_i: int,
                        c_ipc_infer_us: int, c_cand_gen: int):
        self.ingest_feedback_fast(
            enc_3ch, coarse_hash, e1, e2, e3, hit_cnt,
            new_cov, new_edge, new_state, exec_us, is_probe, score_i,
            c_ipc_infer_us, c_cand_gen,
        )
        self.run_pending_train_if_due()

    def flush_metrics(self, force: bool = False):
        self._sync_ood_rescues()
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
            "version": "dpdnet-v4.8.3",
            "mode": self.mode,
            "sens_guide": self.sens_guide,
            "device": str(self.device),
            "param_count": self.param_count,
            "elapsed_sec": round(elapsed, 2),
            "candidates_generated": self.candidates_gen,
            "candidates_skipped": self.candidates_skip,
            "c_ood_rescues": self.last_c_ood_rescues,
            "candidates_executed": self.execs_total,
            "skip_rate_pct": round(100.0 * self.candidates_skip / max(1, self.candidates_gen), 2),
            "execs_per_sec": round(self.execs_total / elapsed, 3),
            "probe_count": self.probe_count,
            "sens_queries": self.sens_queries,
            "mean_probe_exec_ms": round(mean_probe_ms, 4),
            "mean_all_exec_ms": round((self.all_exec_us_sum / max(1, self.execs_total)) / 1000.0, 4),
            "infer_ipc_ms_per_cand": round(1000.0 * self.cum_c_ipc_infer_sec / max(1, self.candidates_gen), 4),
            "cum_infer_ipc_sec": round(self.cum_c_ipc_infer_sec, 3),
            "cum_py_infer_sec": round(self.cum_py_infer_sec, 3),
            "cum_profile_sec": round(self.cum_profile_sec, 3),
            "cum_train_sec": round(self.cum_train_sec, 3),
            "retrain_count": self.retrain_count,
            "consec_failed_retrains": self.consec_failed_retrains,
            "step_up_count": self.step_up_count,
            "estimated_avoided_sec": round(est_avoided_sec, 3),
            "total_cost_sec": round(total_cost_sec, 3),
            "net_benefit_ratio": round(net_ratio, 3),
            "active_mode": self.active_mode,
            "gate_open": self.gate_open,
            "mode_counts": self.mode_counts,
            "last_metrics": {
                "d_t": self.d_t,
                "sat_edges": self.sat_edges,
                "edge_weight": round(self.get_edge_weight_q8() / 256.0, 2),
                "rho_sat": round(self.rho_sat, 4),
                "h_t": round(self.h_t, 4),
                "pi_t": round(self.pi_t, 4),
                "youden_j": round(self.youden_j, 4),
                "r_cov": round(self.r_cov, 6),
                "r_state": round(self.r_state, 6),
                "tau_on": round(self.tau_on, 4),
                "tau_cool": round(self.tau_cool, 4),
                "rel_on_ok": self.rel_on_ok,
                "prec_hf_on": round(self.prec_hf_on, 4),
                "fpr_n_on": round(self.fpr_n_on, 4),
                "active_nov_eval_n": self.active_nov_eval_n,
                "nov_tail_proxy_used": self.nov_tail_proxy_used,
                "nov_gain": round(self.nov_gain, 4),
                "val_pred_rate": round(self.val_pred_rate, 4),
                "d_on": self.d_on,
                "js_div": round(self.js_div, 4),
                "val_score_p90": round(self.val_score_p90, 4),
                "val_score_max": round(self.val_score_max, 4),
                "v_nov_eval_len": len(self.V_nov_eval),
                "v_nov_train_len": len(self.V_nov_train),
                "v_val_len": len(self.V_val_fixed),
                "v_probe_len": len(self.V_probe),
                "v_live_eval_len": len(self.V_live_eval),
            },
            "hyperparams": {
                "in_channels": ENC_CH, "seq_len": ENC_LEN,
                "N_warm": self.N_warm, "N_prog": self.N_prog,
                "N_recent": self.N_recent, "N_res": self.N_res,
                "decay_step": self.decay_step, "rho_floor": self.rho_floor,
                "rho_cap": self.rho_cap, "pi_max": self.pi_max, "tau_h": self.tau_h,
                "tau_cov": self.tau_cov, "tau_state": self.tau_state,
                "tau_prec": self.tau_prec, "tau_youden": self.tau_youden,
                "tau_fpr": self.tau_fpr, "tau_gain": self.tau_gain,
                "s_max": self.s_max, "N_cool": self.N_cool,
                "epsilon": self.epsilon, "ipw_probe": self.ipw_probe,
                "m_min": self.m_min, "min_nov_eval": self.min_nov_eval,
                "M_nov_half": self.M_nov_half, "tau_js": self.tau_js,
                "N_retrain": self.N_retrain, "N_retrain_slow": self.N_retrain_slow,
                "N_retrain_recover": self.N_retrain_recover,
                "beta_max": self.beta_max, "M_train": self.M_train,
                "omega_nov": self.omega_nov, "lr": self.lr,
                "init_epochs": self.init_epochs, "inc_epochs": self.inc_epochs,
                "sens_guide": self.sens_guide,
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


def _drain_fb_ring_fast(engine: DPDNetEngine, mm: mmap.mmap, fb_enc_views: list):
    fb_w, fb_r = struct.unpack_from("<QQ", mm, 16)
    while fb_r < fb_w:
        slot_idx = fb_r & (FB_RING_SIZE - 1)
        slot_off = FB_RING_OFFSET + slot_idx * FB_SLOT_SIZE
        (
            coarse_hash, new_cov, new_edge, new_state,
            is_probe, score_i, fault, e1, e2,
            exec_us, c_ipc_snap, c_cand_snap, e3, hit_cnt, _res,
        ) = struct.unpack_from(FB_HDR_FMT, mm, slot_off)
        engine.ingest_feedback_fast(
            enc_3ch=fb_enc_views[slot_idx],
            coarse_hash=coarse_hash,
            e1=e1, e2=e2, e3=e3, hit_cnt=hit_cnt,
            new_cov=new_cov,
            new_edge=new_edge,
            new_state=new_state,
            exec_us=exec_us,
            is_probe=is_probe,
            score_i=score_i,
            c_ipc_infer_us=c_ipc_snap,
            c_cand_gen=c_cand_snap,
        )
        fb_r += 1
    struct.pack_into("<Q", mm, 24, fb_r)


def main():
    if len(sys.argv) < 4:
        print("Usage: dpdnet_server.py <shm_file> <out_dir> <sock_fd>", file=sys.stderr)
        sys.exit(1)

    shm_path = sys.argv[1]
    out_dir = sys.argv[2]
    sock_fd = int(sys.argv[3])
    mode = os.environ.get("DPDNET_MODE", "full").strip().lower()
    device_pref = os.environ.get("DPDNET_DEVICE", "cuda").strip().lower()

    fd = os.open(shm_path, os.O_RDWR)
    mm = mmap.mmap(fd, SHM_SIZE, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)

    live_enc_view = np.frombuffer(
        mm, dtype=np.uint8, count=ENC_BYTES, offset=LIVE_ENC_OFFSET
    ).reshape(ENC_CH, ENC_LEN)
    fb_enc_views = [
        np.frombuffer(
            mm, dtype=np.uint8, count=ENC_BYTES,
            offset=FB_RING_OFFSET + i * FB_SLOT_SIZE + FB_HDR_SIZE,
        ).reshape(ENC_CH, ENC_LEN)
        for i in range(FB_RING_SIZE)
    ]
    edge_freq_view = np.frombuffer(mm, dtype=np.uint32, count=MAP_SIZE, offset=EDGE_FREQ_OFFSET)
    batch_enc_view = np.frombuffer(
        mm, dtype=np.uint8, count=MAX_BATCH * ENC_BYTES, offset=BATCH_ENC_OFFSET
    ).reshape(MAX_BATCH, ENC_CH, ENC_LEN)

    engine = DPDNetEngine(
        out_dir=out_dir, mode=mode, device_pref=device_pref,
        edge_freq_view=edge_freq_view, shm_mm=mm,
    )

    stop_requested = False

    def _on_signal(signum, frame):
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGINT, _on_signal)

    struct.pack_into("<I", mm, 12, 0)
    struct.pack_into("<I", mm, 0, CMD_READY)
    os.write(sock_fd, b"R")

    try:
        while not stop_requested:
            try:
                req = os.read(sock_fd, 1)
            except InterruptedError:
                continue
            if not req or req == b"Q":
                _drain_fb_ring_fast(engine, mm, fb_enc_views)
                break

            cmd, _dec, _sc, _gate, _fbw, _fbr, c_ipc_us, c_cand_gen, _ew, _tau, _sr = struct.unpack_from(
                MAIN_HDR_FMT, mm, 0
            )

            _drain_fb_ring_fast(engine, mm, fb_enc_views)

            if cmd == CMD_SHUTDOWN:
                if c_ipc_us > 0:
                    engine.cum_c_ipc_infer_sec = max(engine.cum_c_ipc_infer_sec, c_ipc_us / 1e6)
                break

            if cmd == CMD_SCORE:
                engine.check_profile_and_schedule_train()
                dec, sc_i = engine.handle_score(live_enc_view, c_ipc_us, c_cand_gen)
                struct.pack_into("<III", mm, 4, dec, sc_i, engine.gate_open)
                struct.pack_into("<I", mm, 0, CMD_IDLE)
                os.write(sock_fd, b"A")
                engine.flush_metrics(force=False)

            elif cmd == CMD_SCORE_BATCH:
                engine.check_profile_and_schedule_train()
                b_cnt, b_kslot = struct.unpack_from("<II", mm, BATCH_HDR_OFFSET)
                b_cnt = max(0, min(MAX_BATCH, int(b_cnt)))
                decs, scs = engine.handle_score_batch(batch_enc_view[:b_cnt], b_kslot, c_ipc_us, c_cand_gen)
                if b_cnt > 0:
                    struct.pack_into(f"<{b_cnt}I", mm, BATCH_DEC_OFFSET, *decs)
                    struct.pack_into(f"<{b_cnt}I", mm, BATCH_SCORE_OFFSET, *scs)
                struct.pack_into("<I", mm, 12, engine.gate_open)
                struct.pack_into("<I", mm, 0, CMD_IDLE)
                os.write(sock_fd, b"A")
                engine.flush_metrics(force=False)

            elif cmd == CMD_SENS:
                sat_bytes = engine.handle_sens(batch_enc_view[:SENS_BLOCKS], c_ipc_us)
                mm[BLOCK_SAT_OFFSET:BLOCK_SAT_OFFSET + SENS_BLOCKS] = sat_bytes
                struct.pack_into("<I", mm, 60, 1)
                struct.pack_into("<I", mm, 0, CMD_IDLE)
                os.write(sock_fd, b"A")

            elif cmd == CMD_FEEDBACK:
                if c_ipc_us > 0:
                    engine.cum_c_ipc_infer_sec = max(engine.cum_c_ipc_infer_sec, c_ipc_us / 1e6)
                engine.run_pending_train_if_due()
                struct.pack_into("<I", mm, 12, engine.gate_open)
                struct.pack_into("<I", mm, 0, CMD_IDLE)
                os.write(sock_fd, b"A")
            else:
                os.write(sock_fd, b"A")
    finally:
        try:
            _drain_fb_ring_fast(engine, mm, fb_enc_views)
        except Exception:
            pass
        engine.flush_metrics(force=True)
        try:
            del live_enc_view
            del edge_freq_view
            del batch_enc_view
            fb_enc_views.clear()
            mm.close()
        except Exception:
            pass
        try:
            os.close(fd)
        except Exception:
            pass
        try:
            os.close(sock_fd)
        except Exception:
            pass


if __name__ == "__main__":
    main()
