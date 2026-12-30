#include "aicommon.h"
#include "hash.h"

#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <sched.h>
#include <signal.h>
#include <sys/mman.h>
#include <sys/prctl.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <sys/wait.h>

#define DPDNET_PARENT_MAX 65536u

u8  DL_mode                   = 0;
u8  dpdnet_random50_mode      = 0;
u8  dpdnet_last_hnb           = 0;
u8  dpdnet_last_skipped       = 0;
u8  dpdnet_is_fresh_seed      = 0;
u8  dpdnet_pre_scored         = 0;
u32 dpdnet_pre_dec            = DPDNET_DEC_RUN;
u32 dpdnet_pre_sc             = 0;
u32 dpdnet_consec_skips       = 0;
u32 dpdnet_slot_retries       = 0;
u64 infer_run                 = 0;
u64 infer_no_run              = 0;
u64 dpdnet_probe_count        = 0;
u64 dpdnet_infer_ipc_us_total = 0;
u64 dpdnet_state_events       = 0;
u32 cur_hash                  = 0;
u64 succ_infer                = 0;
u8  train_flag                = 0;
u32 success_infer_num         = 0;

static dpdnet_shm_t *g_shm = NULL;
static int g_shm_fd = -1;
static int g_sock_fd = -1;
static char g_shm_path[256] = {0};
static pid_t g_py_pid = -1;
static int g_initialized = 0;
static uint64_t g_edge_decay_counter = 0;

/* Pre-cached [M1, M3] session prefix/suffix + raw parent M2 snapshot (0 syscalls per candidate) */
static uint8_t  g_parent_ch0[DPDNET_ENC_LEN];
static uint8_t *g_parent_raw = NULL;
static uint32_t g_parent_raw_cap = 0;
static uint32_t g_parent_raw_len = 0;
static uint8_t  g_parent_tail256[256];
static uint32_t g_parent_len = 0;
static uint8_t  g_has_parent = 0;

static uint8_t  g_m1_head[1008];
static uint8_t  g_m1_tail[504];
static uint32_t g_m1_ser_len = 0;
static uint32_t g_m1_msg_cnt = 0;

static uint8_t  g_m3_head[1008];
static uint8_t  g_m3_tail[504];
static uint32_t g_m3_ser_len = 0;
static uint32_t g_m3_msg_cnt = 0;

/* Closed-loop CNN spatial-fragility state (DPDNET v4.6.3) */
static int      g_sens_guide = 1;
static int      g_escape_enabled = 1;
static int      g_no_gate_mode = 0;
static uint8_t  g_block_sat[DPDNET_SENS_BLOCKS];
static uint8_t  g_med_sat = 255;
static uint8_t  g_has_sens = 0;
static uint8_t  g_sens_queried_this_seed = 0;
static uint8_t *g_sens_tmp_buf = NULL;
static uint32_t g_sens_tmp_cap = 0;

/* In-memory micro-batch candidate stash (B <= 32) */
static uint8_t *g_cand_buf[DPDNET_MAX_BATCH] = {0};
static uint32_t g_cand_cap[DPDNET_MAX_BATCH] = {0};
static uint32_t g_cand_len[DPDNET_MAX_BATCH] = {0};
static uint32_t g_batch_cnt = 0;

static inline uint64_t dpdnet_now_us(void) {
  struct timeval tv;
  gettimeofday(&tv, NULL);
  return ((uint64_t)tv.tv_sec * 1000000ULL) + (uint64_t)tv.tv_usec;
}

static const char *resolve_python_bin(void) {
  const char *env_py = getenv("DPDNET_PYTHON");
  if (env_py && access(env_py, X_OK) == 0) return env_py;
  if (access("/home/ubuntu/dadnet_env/bin/python", X_OK) == 0)
    return "/home/ubuntu/dadnet_env/bin/python";
  if (access("/usr/bin/python3.8", X_OK) == 0)
    return "/usr/bin/python3.8";
  return "/usr/bin/python3";
}

static void resolve_server_script(char *buf, size_t sz) {
  const char *env_srv = getenv("DPDNET_SERVER");
  if (env_srv && access(env_srv, R_OK) == 0) {
    snprintf(buf, sz, "%s", env_srv);
    return;
  }
  const char *afl_path = getenv("AFL_PATH");
  if (afl_path) {
    snprintf(buf, sz, "%s/../dpdnet/dpdnet_server.py", afl_path);
    if (access(buf, R_OK) == 0) return;
  }
  if (access("/home/ubuntu/ADFuzz/dpdnet/dpdnet_server.py", R_OK) == 0) {
    snprintf(buf, sz, "/home/ubuntu/ADFuzz/dpdnet/dpdnet_server.py");
    return;
  }
  snprintf(buf, sz, "/home/ADFuzz/dpdnet/dpdnet_server.py");
}

static int sock_rpc(uint8_t tag) {
  if (g_sock_fd < 0 || g_py_pid <= 0) return 0;
  ssize_t n;
  do {
    n = write(g_sock_fd, &tag, 1);
  } while (n < 0 && errno == EINTR);
  if (n != 1) {
    g_py_pid = -1;
    return 0;
  }
  uint8_t ack = 0;
  do {
    n = read(g_sock_fd, &ack, 1);
  } while (n < 0 && errno == EINTR);
  if (n != 1) {
    g_py_pid = -1;
    return 0;
  }
  return 1;
}

static inline void encode_short_1024(uint8_t *dst, const u8 *src, u32 src_len) {
  if (!src || src_len == 0) {
    memset(dst, 0, DPDNET_ENC_LEN);
  } else {
    u32 cp = (src_len < DPDNET_ENC_LEN) ? src_len : DPDNET_ENC_LEN;
    memcpy(dst, src, cp);
    if (cp < DPDNET_ENC_LEN) memset(dst + cp, 0, DPDNET_ENC_LEN - cp);
  }
}

/* 64-bit word scan for exact first differing byte offset between a[0..alen) and b[0..blen) */
static uint32_t find_first_diff_u64(const u8 *a, u32 alen, const u8 *b, u32 blen) {
  uint32_t m = (alen < blen) ? alen : blen;
  uint32_t i = 0;
  while (i + 8u <= m) {
    uint64_t va, vb;
    memcpy(&va, a + i, 8);
    memcpy(&vb, b + i, 8);
    if (va != vb) break;
    i += 8u;
  }
  while (i < m && a[i] == b[i]) i++;
  return i;
}

/* Synchronized 3-segment 1024B projection: [0..383] head + [384..767] window at win_s + [768..1023] tail256 */
static void extract_3seg_1024(uint8_t *dst, const u8 *src, u32 src_len, u32 src_avail,
                              const uint8_t *tail256, u32 win_s) {
  /* Segment 1: 384B header [0..383] */
  if (src && src_avail > 0u) {
    uint32_t hcp = (src_avail < 384u) ? src_avail : 384u;
    memcpy(dst, src, hcp);
    if (hcp < 384u) memset(dst + hcp, 0, 384u - hcp);
  } else {
    memset(dst, 0, 384u);
  }

  /* Segment 2: 384B mutation-centered window [win_s .. win_s + 383] */
  if (src && win_s < src_avail) {
    uint32_t rem = src_avail - win_s;
    uint32_t wcp = (rem < 384u) ? rem : 384u;
    memcpy(dst + 384u, src + win_s, wcp);
    if (wcp < 384u) memset(dst + 384u + wcp, 0, 384u - wcp);
  } else {
    memset(dst + 384u, 0, 384u);
  }

  /* Segment 3: 256B trailing framing [src_len - 256 .. src_len - 1] */
  if (tail256 != NULL) {
    memcpy(dst + 768u, tail256, 256u);
  } else if (src && src_avail >= 256u && src_avail == src_len) {
    memcpy(dst + 768u, src + (src_len - 256u), 256u);
  } else {
    memset(dst + 768u, 0, 256u);
    if (src && src_avail > 0u) {
      uint32_t tcp = (src_avail < 256u) ? src_avail : 256u;
      memcpy(dst + 768u + (256u - tcp), src + (src_avail - tcp), tcp);
    }
  }
}

/* Capture exact first 1008B (head) and last 504B (tail) of a delimited message span */
static void cache_msg_span(kliter_t(lms) *start, kliter_t(lms) *end_excl,
                           uint8_t *head1008, uint8_t *tail504,
                           uint32_t *out_ser_len, uint32_t *out_msg_cnt) {
  static const uint8_t delim[2] = {0xFF, 0x00};
  uint32_t total = 0;
  uint32_t cnt = 0;
  kliter_t(lms) *it;
  for (it = start; it && it != end_excl; it = kl_next(it)) {
    if (cnt > 0) total += 2;
    total += kl_val(it)->msize;
    cnt++;
  }
  *out_ser_len = total;
  *out_msg_cnt = cnt;
  if (total == 0) return;

  uint32_t off = 0;
  uint32_t idx = 0;
  uint32_t tail_start = (total > 504) ? (total - 504) : 0;

  for (it = start; it && it != end_excl; it = kl_next(it)) {
    for (int pass = 0; pass < 2; pass++) {
      const uint8_t *src = NULL;
      uint32_t slen = 0;
      if (pass == 0) {
        if (idx == 0) continue;
        src = delim;
        slen = 2;
      } else {
        slen = kl_val(it)->msize;
        if (slen == 0) continue;
        src = (const uint8_t *)kl_val(it)->mdata;
      }
      if (off < 1008) {
        uint32_t rem = 1008 - off;
        uint32_t cp = (slen < rem) ? slen : rem;
        memcpy(head1008 + off, src, cp);
      }
      uint32_t seg_end = off + slen;
      if (seg_end > tail_start) {
        uint32_t ov_s = (off > tail_start) ? off : tail_start;
        uint32_t ov_e = (seg_end < total) ? seg_end : total;
        if (ov_e > ov_s) {
          memcpy(tail504 + (ov_s - tail_start), src + (ov_s - off), ov_e - ov_s);
        }
      }
      off += slen;
    }
    idx++;
  }
}

void dpdnet_update_parent_buf(const u8 *parent_buf, u32 parent_len) {
  if (!parent_buf || parent_len == 0) {
    g_has_parent = 0;
    g_parent_len = 0;
    g_parent_raw_len = 0;
    memset(g_parent_ch0, 0, DPDNET_ENC_LEN);
    memset(g_parent_tail256, 0, 256u);
  } else {
    uint32_t cp = (parent_len <= DPDNET_PARENT_MAX) ? parent_len : DPDNET_PARENT_MAX;
    if (g_parent_raw_cap < cp) {
      uint32_t ncap = (cp < 4096u) ? 4096u : cp;
      uint8_t *nb = (uint8_t *)realloc(g_parent_raw, ncap);
      if (!nb) PFATAL("dpdnet_update_parent_buf: realloc failed");
      g_parent_raw = nb;
      g_parent_raw_cap = ncap;
    }
    memcpy(g_parent_raw, parent_buf, cp);
    g_parent_raw_len = cp;
    g_parent_len = parent_len;
    g_has_parent = 1;
    if (parent_len <= DPDNET_ENC_LEN) {
      encode_short_1024(g_parent_ch0, parent_buf, parent_len);
    }
    if (parent_len >= 256u) {
      memcpy(g_parent_tail256, parent_buf + (parent_len - 256u), 256u);
    } else {
      memset(g_parent_tail256, 0, 256u);
      memcpy(g_parent_tail256 + (256u - parent_len), parent_buf, parent_len);
    }
  }
}

void dpdnet_inc_ood_rescue(void) {
  if (g_shm) {
    __sync_fetch_and_add(&g_shm->c_ood_rescues, 1ULL);
  }
}

void dpdnet_cache_session_context(klist_t(lms) *kl_messages,
                                  kliter_t(lms) *m2_prev,
                                  kliter_t(lms) *m2_next,
                                  const u8 *parent_buf, u32 parent_len) {
  dpdnet_update_parent_buf(parent_buf, parent_len);
  g_has_sens = 0;
  g_sens_queried_this_seed = 0;

  if (!kl_messages) {
    g_m1_ser_len = g_m1_msg_cnt = 0;
    g_m3_ser_len = g_m3_msg_cnt = 0;
    return;
  }

  /* M1 = [kl_begin .. m2_prev] (empty if m2_prev == NULL) */
  if (m2_prev != NULL) {
    cache_msg_span(kl_begin(kl_messages), kl_next(m2_prev),
                   g_m1_head, g_m1_tail, &g_m1_ser_len, &g_m1_msg_cnt);
  } else {
    g_m1_ser_len = 0;
    g_m1_msg_cnt = 0;
  }

  /* M3 = [m2_next .. kl_end) */
  if (m2_next != NULL && m2_next != kl_end(kl_messages)) {
    cache_msg_span(m2_next, kl_end(kl_messages),
                   g_m3_head, g_m3_tail, &g_m3_ser_len, &g_m3_msg_cnt);
  } else {
    g_m3_ser_len = 0;
    g_m3_msg_cnt = 0;
  }
}

void dpdnet_clear_parent_buf(void) {
  g_has_parent = 0;
  g_parent_len = 0;
  g_parent_raw_len = 0;
  g_has_sens = 0;
  g_sens_queried_this_seed = 0;
  g_m1_ser_len = g_m1_msg_cnt = 0;
  g_m3_ser_len = g_m3_msg_cnt = 0;
  g_batch_cnt = 0;
}

const uint8_t *dpdnet_get_parent_raw(uint32_t *out_len) {
  if (out_len) *out_len = g_has_parent ? g_parent_raw_len : 0u;
  return g_has_parent ? g_parent_raw : NULL;
}

uint32_t dpdnet_get_m1_len(void) {
  return g_m1_ser_len;
}

static uint64_t g_seen_state_seed[65536] = {0};

int dpdnet_check_and_mark_state_seed(u32 state_id, u32 seed_idx) {
  uint64_t key = (((uint64_t)state_id + 1ULL) << 32) | (uint64_t)(seed_idx + 1U);
  uint32_t h = (uint32_t)((key * 11400714819323198485ULL) >> 48);
  for (uint32_t step = 0; step < 8u; step++) {
    uint32_t slot = (h + step) & 65535u;
    if (g_seen_state_seed[slot] == key) return 0;
    if (g_seen_state_seed[slot] == 0ULL) {
      g_seen_state_seed[slot] = key;
      return 1;
    }
  }
  g_seen_state_seed[h] = key;
  return 1;
}

int dpdnet_gate_is_open(void) {
  if (dpdnet_random50_mode) return 1;
  if (!g_shm || g_py_pid <= 0) return 0;
  __sync_synchronize();
  return (g_shm->gate_open == 1) ? 1 : 0;
}

int dpdnet_escape_is_enabled(void) {
  return (DL_mode && !dpdnet_random50_mode && g_escape_enabled) ? 1 : 0;
}

int dpdnet_is_no_gate(void) {
  return g_no_gate_mode;
}

int dpdnet_has_sens(void) {
  return (int)g_has_sens;
}

int dpdnet_sens_was_queried(void) {
  return (int)g_sens_queried_this_seed;
}

void dpdnet_shutdown(void) {
  if (!g_initialized) return;
  g_initialized = 0;

  for (int i = 0; i < DPDNET_MAX_BATCH; i++) {
    if (g_cand_buf[i]) {
      free(g_cand_buf[i]);
      g_cand_buf[i] = NULL;
      g_cand_cap[i] = 0;
      g_cand_len[i] = 0;
    }
  }
  if (g_parent_raw) {
    free(g_parent_raw);
    g_parent_raw = NULL;
    g_parent_raw_cap = 0;
    g_parent_raw_len = 0;
  }
  if (g_sens_tmp_buf) {
    free(g_sens_tmp_buf);
    g_sens_tmp_buf = NULL;
    g_sens_tmp_cap = 0;
  }

  if (g_shm && g_py_pid > 0) {
    __sync_synchronize();
    g_shm->infer_ipc_us_total = dpdnet_infer_ipc_us_total;
    g_shm->cmd = DPDNET_CMD_SHUTDOWN;
    __sync_synchronize();
    if (g_sock_fd >= 0) {
      uint8_t q = 'Q';
      ssize_t unused = write(g_sock_fd, &q, 1);
      (void)unused;
    }
    for (int i = 0; i < 60; i++) {
      if (waitpid(g_py_pid, NULL, WNOHANG) > 0) {
        g_py_pid = -1;
        break;
      }
      usleep(20000);
    }
    if (g_py_pid > 0) {
      kill(g_py_pid, SIGTERM);
      usleep(100000);
      waitpid(g_py_pid, NULL, WNOHANG);
      g_py_pid = -1;
    }
  }

  if (g_sock_fd >= 0) {
    close(g_sock_fd);
    g_sock_fd = -1;
  }
  if (g_shm && g_shm != MAP_FAILED) {
    munmap((void *)g_shm, sizeof(dpdnet_shm_t));
    g_shm = NULL;
  }
  if (g_shm_fd >= 0) {
    close(g_shm_fd);
    g_shm_fd = -1;
  }
  if (g_shm_path[0]) {
    unlink(g_shm_path);
    g_shm_path[0] = '\0';
  }
}

void dpdnet_init(const char *out_dir) {
  if (!DL_mode || g_initialized) return;

  const char *mode_env = getenv("DPDNET_MODE");
  if (mode_env && strcmp(mode_env, "random50") == 0) {
    dpdnet_random50_mode = 1;
    g_sens_guide = 0;
    g_escape_enabled = 0;
    g_initialized = 1;
    return;
  }
  if (mode_env && strcmp(mode_env, "freqhash") == 0) {
    g_sens_guide = 0;
    g_escape_enabled = 0;
    g_no_gate_mode = 0;
  } else {
    g_no_gate_mode = (mode_env && strcmp(mode_env, "no_gate") == 0) ? 1 : 0;
    const char *esc_env = getenv("DPDNET_ESCAPE");
    g_escape_enabled = (esc_env && strcmp(esc_env, "0") == 0) ? 0 : 1;
    const char *sg_env = getenv("DPDNET_SENS_GUIDE");
    g_sens_guide = (sg_env && strcmp(sg_env, "0") == 0) ? 0 : 1;
  }

  snprintf(g_shm_path, sizeof(g_shm_path), "/dev/shm/dpdnet_%d.shm", (int)getpid());
  g_shm_fd = open(g_shm_path, O_RDWR | O_CREAT | O_TRUNC, 0600);
  if (g_shm_fd < 0) PFATAL("dpdnet_init: unable to create %s", g_shm_path);

  if (ftruncate(g_shm_fd, sizeof(dpdnet_shm_t)) != 0)
    PFATAL("dpdnet_init: ftruncate failed");

  g_shm = (dpdnet_shm_t *)mmap(NULL, sizeof(dpdnet_shm_t),
                               PROT_READ | PROT_WRITE, MAP_SHARED, g_shm_fd, 0);
  if (g_shm == MAP_FAILED) PFATAL("dpdnet_init: mmap failed");
  memset((void *)g_shm, 0, sizeof(dpdnet_shm_t));
  g_shm->tau_u8 = 180;
  g_edge_decay_counter = 0;

  int sv[2] = {-1, -1};
  if (socketpair(AF_UNIX, SOCK_STREAM, 0, sv) != 0)
    PFATAL("dpdnet_init: socketpair failed");

  const char *py_bin = resolve_python_bin();
  char srv_path[512];
  resolve_server_script(srv_path, sizeof(srv_path));
  if (access(srv_path, R_OK) != 0)
    PFATAL("dpdnet_init: cannot read server script %s", srv_path);

  char log_path[512];
  snprintf(log_path, sizeof(log_path), "%s/dpdnet_server.log", out_dir);

  char fd_str[32];
  snprintf(fd_str, sizeof(fd_str), "%d", sv[1]);

  pid_t pid = fork();
  if (pid < 0) PFATAL("dpdnet_init: fork failed");

  if (pid == 0) {
    close(sv[0]);
    fcntl(sv[1], F_SETFD, 0);
    prctl(PR_SET_PDEATHSIG, SIGTERM);
    int log_fd = open(log_path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (log_fd >= 0) {
      dup2(log_fd, STDOUT_FILENO);
      dup2(log_fd, STDERR_FILENO);
      close(log_fd);
    }
    setenv("OMP_NUM_THREADS", "1", 1);
    setenv("MKL_NUM_THREADS", "1", 1);
    setenv("OPENBLAS_NUM_THREADS", "1", 1);
    setenv("NUMEXPR_NUM_THREADS", "1", 1);
    char *const argv_py[] = {
      (char *)py_bin, "-u", srv_path, g_shm_path, (char *)out_dir, fd_str, NULL
    };
    execv(py_bin, argv_py);
    _exit(127);
  }

  close(sv[1]);
  g_sock_fd = sv[0];
  g_py_pid = pid;
  g_initialized = 1;
  atexit(dpdnet_shutdown);

  int ready = 0;
  for (int i = 0; i < 600; i++) {
    struct pollfd pfd;
    pfd.fd = g_sock_fd;
    pfd.events = POLLIN;
    pfd.revents = 0;
    int pr = poll(&pfd, 1, 100);
    if (pr > 0 && (pfd.revents & POLLIN)) {
      uint8_t r = 0;
      if (read(g_sock_fd, &r, 1) == 1 && r == 'R') {
        __sync_synchronize();
        g_shm->cmd = DPDNET_CMD_IDLE;
        __sync_synchronize();
        ready = 1;
        break;
      }
    }
    int st = 0;
    if (waitpid(g_py_pid, &st, WNOHANG) > 0) {
      g_py_pid = -1;
      PFATAL("dpdnet_server exited prematurely (check %s)", log_path);
    }
  }
  if (!ready) PFATAL("dpdnet_server startup timeout (check %s)", log_path);
}

/* Assemble exact head-tail 1008B of [M1 | delim | cand | delim | M3] in zero syscalls */
static void assemble_session_1008(uint8_t *dst1008, const u8 *cand_buf, u32 cand_len,
                                  uint32_t *out_total_ser, uint32_t *out_msg_cnt) {
  static const uint8_t delim[2] = {0xFF, 0x00};
  uint32_t d1 = (g_m1_msg_cnt > 0 && cand_len > 0) ? 2u : 0u;
  uint32_t d2 = (g_m3_msg_cnt > 0 && (cand_len > 0 || g_m1_msg_cnt > 0)) ? 2u : 0u;
  uint32_t total = g_m1_ser_len + d1 + cand_len + d2 + g_m3_ser_len;
  *out_total_ser = total;
  *out_msg_cnt = g_m1_msg_cnt + (cand_len > 0 ? 1u : 0u) + g_m3_msg_cnt;

  if (total == 0) {
    memset(dst1008, 0, 1008);
    return;
  }

  if (total <= 1008) {
    uint32_t pos = 0;
    if (g_m1_ser_len > 0) {
      memcpy(dst1008 + pos, g_m1_head, g_m1_ser_len);
      pos += g_m1_ser_len;
    }
    if (d1) {
      memcpy(dst1008 + pos, delim, 2);
      pos += 2;
    }
    if (cand_len > 0 && cand_buf) {
      memcpy(dst1008 + pos, cand_buf, cand_len);
      pos += cand_len;
    }
    if (d2) {
      memcpy(dst1008 + pos, delim, 2);
      pos += 2;
    }
    if (g_m3_ser_len > 0) {
      memcpy(dst1008 + pos, g_m3_head, g_m3_ser_len);
      pos += g_m3_ser_len;
    }
    if (pos < 1008) memset(dst1008 + pos, 0, 1008 - pos);
    return;
  }

  /* Head 0..503 */
  uint32_t hpos = 0;
  if (g_m1_ser_len > 0 && hpos < 504) {
    uint32_t cp = (g_m1_ser_len < 504 - hpos) ? g_m1_ser_len : (504 - hpos);
    memcpy(dst1008 + hpos, g_m1_head, cp);
    hpos += cp;
  }
  if (d1 && hpos < 504) {
    uint32_t cp = (2 < 504 - hpos) ? 2 : (504 - hpos);
    memcpy(dst1008 + hpos, delim, cp);
    hpos += cp;
  }
  if (cand_len > 0 && cand_buf && hpos < 504) {
    uint32_t cp = (cand_len < 504 - hpos) ? cand_len : (504 - hpos);
    memcpy(dst1008 + hpos, cand_buf, cp);
    hpos += cp;
  }
  if (d2 && hpos < 504) {
    uint32_t cp = (2 < 504 - hpos) ? 2 : (504 - hpos);
    memcpy(dst1008 + hpos, delim, cp);
    hpos += cp;
  }
  if (g_m3_ser_len > 0 && hpos < 504) {
    uint32_t cp = (g_m3_ser_len < 504 - hpos) ? g_m3_ser_len : (504 - hpos);
    memcpy(dst1008 + hpos, g_m3_head, cp);
    hpos += cp;
  }

  /* Tail 504..1007 (fill backwards from end of [M1 | d1 | cand | d2 | M3]) */
  uint32_t rem = 504;
  uint8_t *tbase = dst1008 + 504;
  if (g_m3_ser_len > 0 && rem > 0) {
    uint32_t avail = (g_m3_ser_len < 504) ? g_m3_ser_len : 504;
    uint32_t cp = (avail < rem) ? avail : rem;
    memcpy(tbase + (rem - cp), g_m3_tail + (avail - cp), cp);
    rem -= cp;
  }
  if (d2 && rem > 0) {
    uint32_t cp = (2 < rem) ? 2 : rem;
    memcpy(tbase + (rem - cp), delim + (2 - cp), cp);
    rem -= cp;
  }
  if (cand_len > 0 && cand_buf && rem > 0) {
    uint32_t cp = (cand_len < rem) ? cand_len : rem;
    memcpy(tbase + (rem - cp), cand_buf + (cand_len - cp), cp);
    rem -= cp;
  }
  if (d1 && rem > 0) {
    uint32_t cp = (2 < rem) ? 2 : rem;
    memcpy(tbase + (rem - cp), delim + (2 - cp), cp);
    rem -= cp;
  }
  if (g_m1_ser_len > 0 && rem > 0) {
    uint32_t avail = (g_m1_ser_len < 504) ? g_m1_ser_len : 504;
    uint32_t cp = (avail < rem) ? avail : rem;
    memcpy(tbase + (rem - cp), g_m1_tail + (avail - cp), cp);
    rem -= cp;
  }
  if (rem > 0) memset(tbase, 0, rem);
}

/* Mutation-centered 3-segment 1024B encoding: eliminates >1024B interior zero-diff blind spot */
static void encode_candidate_to(uint8_t dst[DPDNET_CH][DPDNET_ENC_LEN],
                                const u8 *out_buf, u32 out_len,
                                u32 target_state_id, u8 stage_id) {
  uint8_t *ch0 = dst[0];
  uint8_t *ch2 = dst[2];
  uint32_t diff_bytes = 0;
  uint32_t first_diff_pos = 255;

  if (out_len <= DPDNET_ENC_LEN && (!g_has_parent || g_parent_len <= DPDNET_ENC_LEN)) {
    encode_short_1024(ch0, out_buf, out_len);
    if (g_has_parent) {
      if (out_len == g_parent_len || !out_buf || !g_parent_raw) {
        for (uint32_t i = 0; i < DPDNET_ENC_LEN; i++) {
          uint8_t d = ch0[i] ^ g_parent_ch0[i];
          ch2[i] = d;
          if (d) {
            diff_bytes++;
            if (first_diff_pos == 255) first_diff_pos = (i < 255) ? i : 254;
          }
        }
      } else {
        memset(ch2, 0, DPDNET_ENC_LEN);
        uint32_t min_l = (out_len < g_parent_raw_len) ? out_len : g_parent_raw_len;
        uint32_t lcp = 0u;
        while (lcp < min_l && out_buf[lcp] == g_parent_raw[lcp]) lcp++;
        int delta = (int)out_len - (int)g_parent_raw_len;
        first_diff_pos = (lcp < 254u) ? lcp : 254u;
        for (uint32_t i = lcp; i < out_len; i++) {
          int pi = (int)i - delta;
          uint8_t d = (pi >= (int)lcp && pi < (int)g_parent_raw_len)
                          ? (uint8_t)(out_buf[i] ^ g_parent_raw[pi])
                          : 0xFFu;
          if (delta > 0 && i < lcp + (uint32_t)delta && d == 0u) d = 0xFFu;
          ch2[i] = d;
          if (d) diff_bytes++;
        }
        if (delta < 0) {
          uint32_t del_cnt = (uint32_t)(-delta);
          uint32_t dm = (lcp < DPDNET_ENC_LEN) ? lcp : (DPDNET_ENC_LEN - 1u);
          if (ch2[dm] == 0u) ch2[dm] = 0xFFu;
          diff_bytes += del_cnt;
        }
      }
    } else {
      memset(ch2, 0, DPDNET_ENC_LEN);
    }
  } else {
    uint32_t d0 = 0;
    if (g_has_parent && out_buf && g_parent_raw) {
      d0 = find_first_diff_u64(out_buf, out_len, g_parent_raw, g_parent_raw_len);
    }
    uint32_t win_s = (d0 < 384u) ? 384u : ((d0 > 512u) ? (d0 - 128u) : 384u);
    extract_3seg_1024(ch0, out_buf, out_len, out_len, NULL, win_s);
    if (g_has_parent && g_parent_raw) {
      uint8_t p_view[DPDNET_ENC_LEN];
      extract_3seg_1024(p_view, g_parent_raw, g_parent_len, g_parent_raw_len, g_parent_tail256, win_s);
      for (uint32_t i = 0; i < DPDNET_ENC_LEN; i++) {
        uint8_t d = ch0[i] ^ p_view[i];
        ch2[i] = d;
        if (d) diff_bytes++;
      }
      for (uint32_t k = 0; k < 384u; k++) {
        if (((k < out_len) != (k < g_parent_len)) && ch2[k] == 0) {
          ch2[k] = 0xFF;
          diff_bytes++;
        }
        uint32_t abs_p = win_s + k;
        if (((abs_p < out_len) != (abs_p < g_parent_len)) && ch2[384u + k] == 0) {
          ch2[384u + k] = 0xFF;
          diff_bytes++;
        }
      }
      if (out_len != g_parent_len && diff_bytes == 0) {
        ch2[767] = 0xFF;
        diff_bytes = 1;
      }
      if (diff_bytes > 0) {
        first_diff_pos = (d0 < 254u) ? d0 : 254u;
      }
    } else {
      memset(ch2, 0, DPDNET_ENC_LEN);
    }
  }

  /* Channel 1 (1024B): 16B structural & state metadata + 1008B cached session head-tail */
  uint8_t *ch1 = dst[1];
  uint32_t total_ser = 0, msg_count = 0;
  assemble_session_1008(ch1 + 16, out_buf, out_len, &total_ser, &msg_count);

  ch1[0]  = (uint8_t)(out_len & 0xFF);
  ch1[1]  = (uint8_t)((out_len >> 8) & 0xFF);
  ch1[2]  = (uint8_t)((out_len / 16 > 255) ? 255 : (out_len / 16));
  ch1[3]  = (uint8_t)((g_parent_len / 16 > 255) ? 255 : (g_parent_len / 16));
  ch1[4]  = (uint8_t)(total_ser & 0xFF);
  ch1[5]  = (uint8_t)((total_ser >> 8) & 0xFF);
  ch1[6]  = (uint8_t)((total_ser / 32 > 255) ? 255 : (total_ser / 32));
  ch1[7]  = (uint8_t)(target_state_id & 0xFF);
  ch1[8]  = (uint8_t)((target_state_id >> 8) & 0xFF);
  ch1[9]  = stage_id;
  ch1[10] = (uint8_t)((msg_count > 255) ? 255 : msg_count);
  ch1[11] = (uint8_t)((diff_bytes / 4 > 255) ? 255 : (diff_bytes / 4));
  ch1[12] = (uint8_t)((g_has_parent && out_len != g_parent_len) ? 255 : 0);
  ch1[13] = (uint8_t)first_diff_pos;
  ch1[14] = (out_len > 0 && out_buf) ? out_buf[0] : 0;
  ch1[15] = (out_len > 1 && out_buf) ? out_buf[out_len - 1] : 0;
}

void dpdnet_test_encode_3ch(uint8_t dst[DPDNET_CH][DPDNET_ENC_LEN],
                            const u8 *out_buf, u32 out_len, u32 target_state_id, u8 stage_id) {
  encode_candidate_to(dst, out_buf, out_len, target_state_id, stage_id);
}

void dpdnet_encode_live(const u8 *out_buf, u32 out_len, u32 target_state_id, u8 stage_id) {
  if (!g_shm) return;
  g_shm->c_candidates_gen++;
  encode_candidate_to(g_shm->enc, out_buf, out_len, target_state_id, stage_id);
}

/* Dimensionless Clipped-IPW exponential moving edge-hit probability update + rare-triple coarse hash.
   Every 64 execs: edge_weight_q8 & edge_freq[i] decay synchronously by 248/256 (W_eff = 2048).
   ipw_mult = DPDNET_IPW_MULT (12) for epsilon-probe executions, 1 for normal executions. */
uint32_t dpdnet_profile_edges(const u8 *trace_bits, const u8 *var_bytes, u32 ipw_mult,
                              uint16_t *out_e1, uint16_t *out_e2, uint16_t *out_e3,
                              uint16_t *out_hit_cnt, uint32_t *out_coarse_hash) {
  uint32_t f1 = 0xFFFFFFFFu, f2 = 0xFFFFFFFFu, f3 = 0xFFFFFFFFu;
  uint16_t e1 = 0, e2 = 0, e3 = 0;
  uint32_t hit_cnt = 0;
  if (ipw_mult < 1u) ipw_mult = 1u;
  uint32_t add_q8 = 256u * ipw_mult;

  /* Guard against timeout/crash full-bitmap dumps (>16,384 nonzero slots) before modifying SHM */
  if (!trace_bits) {
    if (out_e1) *out_e1 = 0;
    if (out_e2) *out_e2 = 0;
    if (out_e3) *out_e3 = 0;
    if (out_hit_cnt) *out_hit_cnt = 0;
    if (out_coarse_hash) *out_coarse_hash = 0;
    return 0x7FFFFFFFu;
  }
  uint32_t raw_nonzero = 0u;
  for (u32 w = 0; w < MAP_SIZE / 64; w++) {
    const u8 *p = trace_bits + (w << 6);
    const uint64_t *p64 = (const uint64_t *)p;
    uint64_t any = p64[0] | p64[1] | p64[2] | p64[3] |
                   p64[4] | p64[5] | p64[6] | p64[7];
    if (!any) continue;
    for (u32 b = 0; b < 64; b++) {
      if (p[b]) raw_nonzero++;
    }
  }
  if (raw_nonzero == 0u || raw_nonzero > 16384u) {
    if (out_e1) *out_e1 = 0;
    if (out_e2) *out_e2 = 0;
    if (out_e3) *out_e3 = 0;
    if (out_hit_cnt) *out_hit_cnt = 0;
    if (out_coarse_hash) *out_coarse_hash = 0;
    return 0x7FFFFFFFu;
  }

  if (g_shm) {
    g_edge_decay_counter++;
    if ((g_edge_decay_counter % 64ULL) == 0ULL) {
      g_shm->edge_weight_q8 = (g_shm->edge_weight_q8 * 248ULL) >> 8;
      for (u32 i = 0; i < MAP_SIZE; i++) {
        if (var_bytes && var_bytes[i]) {
          g_shm->edge_freq[i] = DPDNET_VAR_EDGE_Q24;
          continue;
        }
        uint32_t v = g_shm->edge_freq[i];
        if (v && v < 0x70000000u)
          g_shm->edge_freq[i] = (uint32_t)(((uint64_t)v * 248ULL) >> 8);
      }
    }
    g_shm->edge_weight_q8 += 256ULL * (uint64_t)ipw_mult;
  }

  for (u32 w = 0; w < MAP_SIZE / 64; w++) {
    const u8 *p = trace_bits + (w << 6);
    const uint64_t *p64 = (const uint64_t *)p;
    uint64_t any = p64[0] | p64[1] | p64[2] | p64[3] |
                   p64[4] | p64[5] | p64[6] | p64[7];
    if (!any) continue;
    const u8 *v = var_bytes ? (var_bytes + (w << 6)) : NULL;
    u32 base = w << 6;
    for (u32 b = 0; b < 64; b++) {
      if (!p[b]) continue;
      u32 idx = base + b;
      if (v && v[b]) {
        if (g_shm) g_shm->edge_freq[idx] = DPDNET_VAR_EDGE_Q24;
        continue;
      }
      hit_cnt++;
      uint32_t cur_f = add_q8;
      if (g_shm) {
        uint32_t prev = g_shm->edge_freq[idx];
        if (prev >= 0x70000000u) prev = 0;
        cur_f = (prev > 0x6FFFFFFFu - add_q8) ? 0x6FFFFFFFu : (prev + add_q8);
        g_shm->edge_freq[idx] = cur_f;
      }
      if (cur_f < f1) {
        f3 = f2; e3 = e2;
        f2 = f1; e2 = e1;
        f1 = cur_f; e1 = (uint16_t)idx;
      } else if (cur_f < f2) {
        f3 = f2; e3 = e2;
        f2 = cur_f; e2 = (uint16_t)idx;
      } else if (cur_f < f3) {
        f3 = cur_f; e3 = (uint16_t)idx;
      }
    }
  }

  uint16_t r1 = e1;
  uint16_t r2 = (hit_cnt >= 2) ? e2 : e1;
  uint16_t r3 = (hit_cnt >= 3) ? e3 : r2;
  if (out_e1) *out_e1 = r1;
  if (out_e2) *out_e2 = r2;
  if (out_e3) *out_e3 = r3;
  if (out_hit_cnt) *out_hit_cnt = (uint16_t)((hit_cnt > 65535u) ? 65535u : hit_cnt);
  if (out_coarse_hash) {
    uint16_t s1 = r1, s2 = r2, s3 = r3, tmp;
    if (s1 > s2) { tmp = s1; s1 = s2; s2 = tmp; }
    if (s2 > s3) { tmp = s2; s2 = s3; s3 = tmp; }
    if (s1 > s2) { tmp = s1; s1 = s2; s2 = tmp; }
    uint16_t key[4] = {s1, s2, s3, (uint16_t)(hit_cnt >> 3)};
    *out_coarse_hash = hash32(key, sizeof(key), HASH_CONST);
  }
  return f1;
}

u32 dpdnet_score_candidate(u32 *out_score_x10000) {
  if (!g_shm || g_py_pid <= 0) {
    if (out_score_x10000) *out_score_x10000 = 0;
    return DPDNET_DEC_RUN;
  }

  __sync_synchronize();
  if (g_shm->gate_open == 0) {
    if (out_score_x10000) *out_score_x10000 = 0;
    return DPDNET_DEC_RUN;
  }

  g_shm->infer_ipc_us_total = dpdnet_infer_ipc_us_total;
  g_shm->cmd = DPDNET_CMD_SCORE;
  __sync_synchronize();
  if (!sock_rpc('S')) {
    if (out_score_x10000) *out_score_x10000 = 0;
    return DPDNET_DEC_RUN;
  }
  __sync_synchronize();
  if (out_score_x10000) *out_score_x10000 = g_shm->score_x10000;
  return g_shm->decision;
}

static void dpdnet_flush_ring(void) {
  if (!g_shm || g_py_pid <= 0) return;
  g_shm->infer_ipc_us_total = dpdnet_infer_ipc_us_total;
  g_shm->cmd = DPDNET_CMD_FEEDBACK;
  __sync_synchronize();
  sock_rpc('F');
}

void dpdnet_send_feedback(uint32_t coarse_hash, uint16_t e1, uint16_t e2,
                          uint16_t e3, uint16_t hit_cnt,
                          u32 new_cov, u32 new_edge, u32 new_state,
                          u64 exec_us, u32 is_probe, u32 score_x10000, u32 fault) {
  if (!g_shm || g_py_pid <= 0) return;

  __sync_synchronize();
  uint64_t w_idx = g_shm->fb_write_idx;
  uint64_t r_idx = g_shm->fb_read_idx;
  if (w_idx - r_idx >= DPDNET_FB_RING_SIZE) {
    dpdnet_flush_ring();
    __sync_synchronize();
    w_idx = g_shm->fb_write_idx;
    r_idx = g_shm->fb_read_idx;
    if (w_idx - r_idx >= DPDNET_FB_RING_SIZE) return;
  }

  dpdnet_fb_slot_t *slot = &g_shm->fb_ring[w_idx & (DPDNET_FB_RING_SIZE - 1)];
  slot->coarse_hash = coarse_hash;
  slot->new_cov = new_cov;
  slot->new_edge = new_edge;
  slot->new_state = new_state;
  slot->is_probe = is_probe;
  slot->score_x10000 = score_x10000;
  slot->fault = fault;
  slot->e_min1 = e1;
  slot->e_min2 = e2;
  slot->exec_us = exec_us;
  slot->infer_ipc_us_snap = dpdnet_infer_ipc_us_total;
  slot->c_cand_gen_snap = g_shm->c_candidates_gen;
  slot->e_min3 = e3;
  slot->hit_cnt = hit_cnt;
  slot->reserved = 0;
  memcpy(slot->enc, (const void *)g_shm->enc, DPDNET_CH * DPDNET_ENC_LEN);

  __sync_synchronize();
  g_shm->fb_write_idx = w_idx + 1;
  __sync_synchronize();

  if ((g_shm->fb_write_idx - g_shm->fb_read_idx) >= DPDNET_FB_FLUSH_AT) {
    dpdnet_flush_ring();
  }
}

/* Closed-loop B=32 single-block virtual perturbation sensitivity query (once per seed, ~1.1ms) */
void dpdnet_query_block_sensitivity(const u8 *in_buf, u32 len, u32 target_state_id) {
  g_has_sens = 0;
  if (!g_sens_guide || dpdnet_random50_mode || !g_shm || g_py_pid <= 0 || !in_buf || len < 4)
    return;
  __sync_synchronize();
  if (g_shm->gate_open == 0) return;

  g_sens_queried_this_seed = 1;
  uint64_t t0 = dpdnet_now_us();
  uint32_t copy_len = (len <= DPDNET_PARENT_MAX) ? len : DPDNET_PARENT_MAX;
  if (g_sens_tmp_cap < copy_len) {
    uint32_t ncap = (copy_len < 4096u) ? 4096u : copy_len;
    uint8_t *nb = (uint8_t *)realloc(g_sens_tmp_buf, ncap);
    if (!nb) PFATAL("dpdnet_query_block_sensitivity: realloc failed");
    g_sens_tmp_buf = nb;
    g_sens_tmp_cap = ncap;
  }
  memcpy(g_sens_tmp_buf, in_buf, copy_len);
  uint32_t eff_len = (copy_len < DPDNET_ENC_LEN) ? copy_len : DPDNET_ENC_LEN;

  for (uint32_t b = 0; b < DPDNET_SENS_BLOCKS; b++) {
    uint32_t bs = (b * eff_len) / DPDNET_SENS_BLOCKS;
    uint32_t be = ((b + 1) * eff_len) / DPDNET_SENS_BLOCKS;
    if (be <= bs && bs < eff_len) be = bs + 1;
    for (uint32_t p = bs; p < be; p++) g_sens_tmp_buf[p] ^= 0x5Au;
    encode_candidate_to(g_shm->batch_enc[b], g_sens_tmp_buf, copy_len, target_state_id, 1);
    for (uint32_t p = bs; p < be; p++) g_sens_tmp_buf[p] ^= 0x5Au;
  }

  g_shm->batch_count = DPDNET_SENS_BLOCKS;
  g_shm->sens_ready = 0;
  g_shm->infer_ipc_us_total = dpdnet_infer_ipc_us_total;
  g_shm->cmd = DPDNET_CMD_SENS;
  __sync_synchronize();
  if (sock_rpc('V')) {
    __sync_synchronize();
    if (g_shm->sens_ready) {
      uint8_t sorted[DPDNET_SENS_BLOCKS];
      for (int i = 0; i < DPDNET_SENS_BLOCKS; i++) {
        g_block_sat[i] = g_shm->block_sat_u8[i];
        sorted[i] = g_block_sat[i];
      }
      for (int i = 1; i < DPDNET_SENS_BLOCKS; i++) {
        uint8_t key = sorted[i];
        int j = i - 1;
        while (j >= 0 && sorted[j] > key) {
          sorted[j + 1] = sorted[j];
          j--;
        }
        sorted[j + 1] = key;
      }
      g_med_sat = sorted[DPDNET_SENS_BLOCKS / 2];
      uint8_t max_sat = sorted[DPDNET_SENS_BLOCKS - 1];
      g_has_sens = (((int)max_sat - (int)g_med_sat) >= 8) ? 1 : 0;
    }
  }
  uint64_t t1 = dpdnet_now_us();
  dpdnet_infer_ipc_us_total += (t1 - t0);
}

/* Pure CNN spatial-fragility span selector (zero protocol/character heuristics) */
int dpdnet_pick_fragility_span(u32 len, int want_high_frag, u32 r_seed,
                               u32 *out_bs, u32 *out_be) {
  if (!out_bs || !out_be || len == 0u) return 0;
  if (!g_has_sens || len < 8u) {
    *out_bs = 0u;
    *out_be = len;
    return 0;
  }
  uint32_t blks[DPDNET_SENS_BLOCKS];
  uint32_t n_blks = 0u;
  for (uint32_t b = 0u; b < DPDNET_SENS_BLOCKS; b++) {
    if (want_high_frag ? (g_block_sat[b] > g_med_sat) : (g_block_sat[b] <= g_med_sat)) {
      blks[n_blks++] = b;
    }
  }
  if (n_blks == 0u) {
    *out_bs = 0u;
    *out_be = len;
    return 0;
  }
  uint32_t st = r_seed ^ 0x9E3779B9u;
  if (st == 0u) st = 1u;
  st ^= st << 13; st ^= st >> 17; st ^= st << 5;
  uint32_t cb = blks[st % n_blks];
  uint32_t b_lo = cb, b_hi = cb;
  if (want_high_frag) {
    while (b_lo > 0u && (cb - b_lo) < 2u && g_block_sat[b_lo - 1u] > g_med_sat) b_lo--;
    while ((b_hi + 1u) < DPDNET_SENS_BLOCKS && (b_hi - b_lo) < 3u && g_block_sat[b_hi + 1u] > g_med_sat) b_hi++;
  }
  uint32_t map_len = (len <= DPDNET_ENC_LEN)
      ? len
      : ((!want_high_frag && ((st >> 8) & 1u)) ? len : DPDNET_ENC_LEN);
  uint32_t bs = (b_lo * map_len) / DPDNET_SENS_BLOCKS;
  uint32_t be = ((b_hi + 1u) * map_len) / DPDNET_SENS_BLOCKS;
  if (bs >= len) bs = len - 1u;
  if (be <= bs) be = bs + 1u;
  if (be > len) be = len;
  *out_bs = bs;
  *out_be = be;
  return 1;
}

void dpdnet_batch_reset(void) {
  g_batch_cnt = 0;
}

u32 dpdnet_batch_count(void) {
  return g_batch_cnt;
}

void dpdnet_batch_push(const u8 *buf, u32 len, u32 target_state_id, u8 stage_id) {
  if (g_batch_cnt >= DPDNET_MAX_BATCH || !buf || len == 0) return;
  uint32_t idx = g_batch_cnt++;
  if (g_cand_cap[idx] < len) {
    uint32_t ncap = (len < 1024u) ? 1024u : (len + 512u);
    uint8_t *nb = (uint8_t *)realloc(g_cand_buf[idx], ncap);
    if (!nb) PFATAL("dpdnet_batch_push: realloc failed");
    g_cand_buf[idx] = nb;
    g_cand_cap[idx] = ncap;
  }
  memcpy(g_cand_buf[idx], buf, len);
  g_cand_len[idx] = len;

  if (!dpdnet_random50_mode && g_shm) {
    g_shm->c_candidates_gen++;
    encode_candidate_to(g_shm->batch_enc[idx], buf, len, target_state_id, stage_id);
  }
}

u32 dpdnet_batch_decide(u32 k_slot, u32 rng_seed,
                        u32 *out_win_idx, u32 *out_win_dec, u32 *out_win_sc,
                        u32 *out_suppressed) {
  uint32_t cnt = g_batch_cnt;
  if (out_suppressed) *out_suppressed = 0;
  if (cnt == 0) return 0;

  uint32_t n_win = 0;
  uint32_t suppressed = 0;

  if (dpdnet_random50_mode) {
    uint32_t st = rng_seed ^ 0x9E3779B9u;
    if (st == 0) st = 1;
    for (uint32_t i = 0; i < cnt; i++) {
      st ^= st << 13; st ^= st >> 17; st ^= st << 5;
      if (dpdnet_consec_skips < DPDNET_MAX_CONSEC_SKIPS && (st % 100u) < 50u) {
        infer_no_run++;
        dpdnet_consec_skips++;
        suppressed++;
      } else {
        dpdnet_consec_skips = 0;
        infer_run++;
        out_win_idx[n_win] = i;
        out_win_dec[n_win] = DPDNET_DEC_RUN;
        out_win_sc[n_win] = 0;
        n_win++;
      }
    }
    if (out_suppressed) *out_suppressed = suppressed;
    return n_win;
  }

  if (!g_shm || g_py_pid <= 0) {
    for (uint32_t i = 0; i < cnt; i++) {
      infer_run++;
      out_win_idx[n_win] = i;
      out_win_dec[n_win] = DPDNET_DEC_RUN;
      out_win_sc[n_win] = 0;
      n_win++;
    }
    return n_win;
  }

  uint64_t t0 = dpdnet_now_us();
  g_shm->batch_count = cnt;
  g_shm->batch_k_slot = k_slot;
  g_shm->infer_ipc_us_total = dpdnet_infer_ipc_us_total;
  g_shm->cmd = DPDNET_CMD_SCORE_BATCH;
  __sync_synchronize();
  int ok = sock_rpc('B');
  __sync_synchronize();
  uint64_t t1 = dpdnet_now_us();
  dpdnet_infer_ipc_us_total += (t1 - t0);

  if (!ok) {
    for (uint32_t i = 0; i < cnt; i++) {
      infer_run++;
      out_win_idx[n_win] = i;
      out_win_dec[n_win] = DPDNET_DEC_RUN;
      out_win_sc[n_win] = 0;
      n_win++;
    }
    return n_win;
  }

  /* Pure calibrated threshold admission: execute every admissible candidate in order */
  for (uint32_t i = 0; i < cnt; i++) {
    uint32_t dec = g_shm->batch_dec[i];
    if (dec == DPDNET_DEC_RUN) {
      dpdnet_consec_skips = 0;
      infer_run++;
      out_win_idx[n_win] = i;
      out_win_dec[n_win] = DPDNET_DEC_RUN;
      out_win_sc[n_win] = g_shm->batch_score[i];
      n_win++;
    } else if (dec == DPDNET_DEC_PROBE) {
      suppressed++;
      dpdnet_consec_skips = 0;
      infer_run++;
      dpdnet_probe_count++;
      out_win_idx[n_win] = i;
      out_win_dec[n_win] = DPDNET_DEC_PROBE;
      out_win_sc[n_win] = g_shm->batch_score[i];
      n_win++;
    } else if (dpdnet_consec_skips >= DPDNET_MAX_CONSEC_SKIPS) {
      dpdnet_consec_skips = 0;
      infer_run++;
      dpdnet_inc_ood_rescue();
      out_win_idx[n_win] = i;
      out_win_dec[n_win] = DPDNET_DEC_RUN;
      out_win_sc[n_win] = g_shm->batch_score[i];
      n_win++;
    } else {
      suppressed++;
      dpdnet_consec_skips++;
      infer_no_run++;
    }
  }
  if (out_suppressed) *out_suppressed = suppressed;
  return n_win;
}

const u8 *dpdnet_batch_get_buf(u32 idx, u32 *out_len) {
  if (idx >= g_batch_cnt) {
    if (out_len) *out_len = 0;
    return NULL;
  }
  if (out_len) *out_len = g_cand_len[idx];
  return g_cand_buf[idx];
}

void dpdnet_batch_activate_winner(u32 idx, u32 dec, u32 score_x10000) {
  if (g_shm && idx < g_batch_cnt && !dpdnet_random50_mode) {
    memcpy((void *)g_shm->enc, (const void *)g_shm->batch_enc[idx], DPDNET_CH * DPDNET_ENC_LEN);
  }
  dpdnet_pre_scored = 1;
  dpdnet_pre_dec = dec;
  dpdnet_pre_sc = score_x10000;
}
