#include "aicommon.h"

#include <errno.h>
#include <fcntl.h>
#include <sched.h>
#include <signal.h>
#include <sys/mman.h>
#include <sys/prctl.h>
#include <sys/stat.h>
#include <sys/wait.h>

u8  DL_mode                   = 0;
u8  dpdnet_random50_mode      = 0;
u64 infer_run                 = 0;
u64 infer_no_run              = 0;
u64 dpdnet_probe_count        = 0;
u64 dpdnet_infer_ipc_us_total = 0;
u64 dpdnet_state_events       = 0;
u32 cur_hash                  = 0;
u64 succ_infer                = 0;
u8  train_flag                = 1;
u32 success_infer_num         = 0;

static dpdnet_shm_t *g_shm = NULL;
static int g_shm_fd = -1;
static char g_shm_path[256] = {0};
static pid_t g_py_pid = -1;
static int g_initialized = 0;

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

void dpdnet_shutdown(void) {
  if (!g_initialized) return;
  g_initialized = 0;

  if (g_shm && g_py_pid > 0) {
    __sync_synchronize();
    g_shm->cmd = DPDNET_CMD_SHUTDOWN;
    __sync_synchronize();
    for (int i = 0; i < 50; i++) {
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
    g_initialized = 1;
    return;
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

  const char *py_bin = resolve_python_bin();
  char srv_path[512];
  resolve_server_script(srv_path, sizeof(srv_path));
  if (access(srv_path, R_OK) != 0)
    PFATAL("dpdnet_init: cannot read server script %s", srv_path);

  char log_path[512];
  snprintf(log_path, sizeof(log_path), "%s/dpdnet_server.log", out_dir);

  pid_t pid = fork();
  if (pid < 0) PFATAL("dpdnet_init: fork failed");

  if (pid == 0) {
    prctl(PR_SET_PDEATHSIG, SIGTERM);
    int log_fd = open(log_path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (log_fd >= 0) {
      dup2(log_fd, STDOUT_FILENO);
      dup2(log_fd, STDERR_FILENO);
      close(log_fd);
    }
    char *const argv_py[] = {(char *)py_bin, "-u", srv_path, g_shm_path, (char *)out_dir, NULL};
    execv(py_bin, argv_py);
    _exit(127);
  }

  g_py_pid = pid;
  g_initialized = 1;
  atexit(dpdnet_shutdown);

  /* Wait up to 60 seconds for PyTorch & CUDA initialization */
  int ready = 0;
  for (int i = 0; i < 6000; i++) {
    __sync_synchronize();
    if (g_shm->cmd == DPDNET_CMD_READY) {
      g_shm->cmd = DPDNET_CMD_IDLE;
      __sync_synchronize();
      ready = 1;
      break;
    }
    int st = 0;
    if (waitpid(g_py_pid, &st, WNOHANG) > 0) {
      g_py_pid = -1;
      PFATAL("dpdnet_server exited prematurely (check %s)", log_path);
    }
    usleep(10000);
  }
  if (!ready) PFATAL("dpdnet_server startup timeout (check %s)", log_path);
}

void dpdnet_serialize_messages(klist_t(lms) *kl_messages) {
  if (!g_shm || !kl_messages) return;
  uint32_t pos = 0;
  int first = 1;
  kliter_t(lms) *it;
  for (it = kl_begin(kl_messages); it != kl_end(kl_messages); it = kl_next(it)) {
    if (!first) {
      if (pos + 2 <= DPDNET_MAX_DATA_SIZE) {
        g_shm->data[pos++] = 0xFF;
        g_shm->data[pos++] = 0x00;
      } else {
        break;
      }
    }
    first = 0;
    uint32_t msz = kl_val(it)->msize;
    uint32_t avail = DPDNET_MAX_DATA_SIZE - pos;
    if (msz > avail) msz = avail;
    if (msz > 0) {
      memcpy((void *)(g_shm->data + pos), kl_val(it)->mdata, msz);
      pos += msz;
    }
    if (pos >= DPDNET_MAX_DATA_SIZE) break;
  }
  g_shm->data_len = pos;
}

static int wait_for_idle(void) {
  uint32_t spins = 0;
  while (1) {
    __sync_synchronize();
    if (g_shm->cmd == DPDNET_CMD_IDLE) return 1;
    spins++;
    if (spins > 1000) {
      if ((spins & 1023) == 0 && g_py_pid > 0) {
        if (waitpid(g_py_pid, NULL, WNOHANG) > 0) {
          g_py_pid = -1;
          return 0;
        }
      }
      usleep(100);
    } else {
      sched_yield();
    }
  }
}

u32 dpdnet_score_candidate(u32 *out_score_x10000) {
  if (!g_shm || g_py_pid <= 0) {
    if (out_score_x10000) *out_score_x10000 = 0;
    return DPDNET_DEC_RUN;
  }
  __sync_synchronize();
  g_shm->cmd = DPDNET_CMD_SCORE;
  __sync_synchronize();
  if (!wait_for_idle()) {
    if (out_score_x10000) *out_score_x10000 = 0;
    return DPDNET_DEC_RUN;
  }
  if (out_score_x10000) *out_score_x10000 = g_shm->score_x10000;
  return g_shm->decision;
}

void dpdnet_send_feedback(u32 path_hash, u32 new_cov, u32 new_state,
                          u64 exec_us, u32 is_probe, u32 score_x10000,
                          u32 fault) {
  if (!g_shm || g_py_pid <= 0) return;
  g_shm->path_hash = path_hash;
  g_shm->new_cov = new_cov;
  g_shm->new_state = new_state;
  g_shm->exec_us = exec_us;
  g_shm->is_probe = is_probe;
  g_shm->score_x10000 = score_x10000;
  g_shm->infer_ipc_us_total = dpdnet_infer_ipc_us_total;
  g_shm->fault = fault;
  __sync_synchronize();
  g_shm->cmd = DPDNET_CMD_FEEDBACK;
  __sync_synchronize();
  wait_for_idle();
}
