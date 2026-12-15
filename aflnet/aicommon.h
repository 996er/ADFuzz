#ifndef _AICOMMON_H
#define _AICOMMON_H

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include "klist.h"
#include "types.h"
#include "config.h"
#include "debug.h"
#include "aflnet.h"
#include "alloc-inl.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define DPDNET_MAX_DATA_SIZE 65536

#define DPDNET_CMD_IDLE     0
#define DPDNET_CMD_SCORE    1
#define DPDNET_CMD_FEEDBACK 2
#define DPDNET_CMD_SHUTDOWN 9
#define DPDNET_CMD_READY    10

#define DPDNET_DEC_RUN      0
#define DPDNET_DEC_SKIP     1
#define DPDNET_DEC_PROBE    2

typedef struct __attribute__((packed)) {
  volatile uint32_t cmd;
  volatile uint32_t decision;
  volatile uint32_t score_x10000;
  uint32_t data_len;
  uint32_t path_hash;
  uint32_t new_cov;
  uint32_t new_state;
  uint32_t is_probe;
  uint64_t exec_us;
  uint64_t infer_ipc_us_total;
  uint32_t fault;
  uint32_t reserved[3];
  uint8_t  data[DPDNET_MAX_DATA_SIZE];
} dpdnet_shm_t;

extern u8  DL_mode;
extern u8  dpdnet_random50_mode;
extern u64 infer_run;
extern u64 infer_no_run;
extern u64 dpdnet_probe_count;
extern u64 dpdnet_infer_ipc_us_total;
extern u64 dpdnet_state_events;
extern u32 cur_hash;
extern u64 succ_infer;
extern u8  train_flag;
extern u32 success_infer_num;

/* Lifecycle & IPC functions */
void dpdnet_init(const char *out_dir);
void dpdnet_shutdown(void);
void dpdnet_serialize_messages(klist_t(lms) *kl_messages);
u32  dpdnet_score_candidate(u32 *out_score_x10000);
void dpdnet_send_feedback(u32 path_hash, u32 new_cov, u32 new_state,
                          u64 exec_us, u32 is_probe, u32 score_x10000,
                          u32 fault);

#endif /* _AICOMMON_H */
