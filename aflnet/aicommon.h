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

#define DPDNET_ENC_LEN         1024
#define DPDNET_CH              3
#define DPDNET_FB_RING_SIZE    32
#define DPDNET_FB_FLUSH_AT     24
#define DPDNET_MAX_BATCH       32
#define DPDNET_SENS_BLOCKS     32
#define DPDNET_IPW_MULT        12u
#define DPDNET_MAX_CONSEC_SKIPS 128u

#define DPDNET_CMD_IDLE        0
#define DPDNET_CMD_SCORE       1
#define DPDNET_CMD_FEEDBACK    2
#define DPDNET_CMD_SCORE_BATCH 3
#define DPDNET_CMD_SENS        4
#define DPDNET_CMD_SHUTDOWN    9
#define DPDNET_CMD_READY       10

#define DPDNET_DEC_RUN      0
#define DPDNET_DEC_SKIP     1
#define DPDNET_DEC_PROBE    2

#define DPDNET_VAR_EDGE_Q24 0x7FFFFFFFu

/* Single feedback record in the 32-slot /dev/shm ring buffer (3136 bytes) */
typedef struct __attribute__((packed)) {
  uint32_t coarse_hash;                          /* offset 0:  rare-triple edge sketch */
  uint32_t new_cov;                              /* offset 4  */
  uint32_t new_edge;                             /* offset 8  */
  uint32_t new_state;                            /* offset 12 */
  uint32_t is_probe;                             /* offset 16 */
  uint32_t score_x10000;                         /* offset 20 */
  uint32_t fault;                                /* offset 24 */
  uint16_t e_min1;                               /* offset 28: rarest deterministic edge index */
  uint16_t e_min2;                               /* offset 30: 2nd-rarest deterministic edge index */
  uint64_t exec_us;                              /* offset 32 */
  uint64_t infer_ipc_us_snap;                    /* offset 40 */
  uint64_t c_cand_gen_snap;                      /* offset 48 */
  uint16_t e_min3;                               /* offset 56: 3rd-rarest deterministic edge index */
  uint16_t hit_cnt;                              /* offset 58: deterministic hit edge count */
  uint32_t reserved;                             /* offset 60 */
  uint8_t  enc[DPDNET_CH][DPDNET_ENC_LEN];       /* offset 64: ch0=M2, ch1=meta+session, ch2=XOR diff */
} dpdnet_fb_slot_t;

/* Shared-memory channel between afl-fuzz (C) and dpdnet_server.py (Python) */
typedef struct __attribute__((packed)) {
  volatile uint32_t cmd;                         /* offset 0  */
  volatile uint32_t decision;                    /* offset 4  */
  volatile uint32_t score_x10000;                /* offset 8  */
  volatile uint32_t gate_open;                   /* offset 12 */
  volatile uint64_t fb_write_idx;                /* offset 16 */
  volatile uint64_t fb_read_idx;                 /* offset 24 */
  uint64_t infer_ipc_us_total;                   /* offset 32 */
  uint64_t c_candidates_gen;                     /* offset 40 */
  volatile uint64_t edge_weight_q8;              /* offset 48: synced exponential moving total weight */
  volatile uint32_t tau_u8;                      /* offset 56: active threshold scaled to 0..255 */
  volatile uint32_t sens_ready;                  /* offset 60: 1 if block_sat_u8 is fresh */
  uint8_t  enc[DPDNET_CH][DPDNET_ENC_LEN];       /* offset 64: live candidate 3x1024B */
  dpdnet_fb_slot_t fb_ring[DPDNET_FB_RING_SIZE]; /* offset 3136: 32-slot zero-syscall feedback ring */
  uint32_t edge_freq[MAP_SIZE];                  /* offset 103488: Q24.8 decayed per-edge visit table */
  /* Vectorized micro-batch & spatial-fragility region (offset 365632..464255) */
  volatile uint32_t batch_count;                 /* offset 365632 */
  volatile uint32_t batch_k_slot;                /* offset 365636 */
  uint8_t  block_sat_u8[DPDNET_SENS_BLOCKS];     /* offset 365640 */
  volatile uint64_t c_ood_rescues;               /* offset 365672: C-side unseen-extra rescues */
  uint8_t  batch_pad[16];                        /* offset 365680..365695 */
  uint32_t batch_dec[DPDNET_MAX_BATCH];          /* offset 365696 (128B) */
  uint32_t batch_score[DPDNET_MAX_BATCH];        /* offset 365824 (128B) */
  uint8_t  batch_enc[DPDNET_MAX_BATCH][DPDNET_CH][DPDNET_ENC_LEN]; /* offset 365952 (98304B) */
} dpdnet_shm_t;

_Static_assert(sizeof(dpdnet_fb_slot_t) == 3136, "dpdnet_fb_slot_t layout mismatch");
_Static_assert(sizeof(dpdnet_shm_t) == 464256, "dpdnet_shm_t layout mismatch");

extern u8  DL_mode;
extern u8  dpdnet_random50_mode;
extern u8  dpdnet_last_hnb;
extern u8  dpdnet_last_skipped;
extern u8  dpdnet_is_fresh_seed;
extern u8  dpdnet_pre_scored;
extern u32 dpdnet_pre_dec;
extern u32 dpdnet_pre_sc;
extern u32 dpdnet_consec_skips;
extern u32 dpdnet_slot_retries;
extern u64 infer_run;
extern u64 infer_no_run;
extern u64 dpdnet_probe_count;
extern u64 dpdnet_infer_ipc_us_total;
extern u64 dpdnet_state_events;
extern u32 cur_hash;
extern u64 succ_infer;
extern u8  train_flag;
extern u32 success_infer_num;

/* Lifecycle, [M1,M3] session pre-cache, mutation-centered 3-segment encoding & profiling */
void dpdnet_init(const char *out_dir);
void dpdnet_shutdown(void);
int  dpdnet_gate_is_open(void);
int  dpdnet_check_and_mark_state_seed(u32 state_id, u32 seed_idx);
void dpdnet_cache_session_context(klist_t(lms) *kl_messages,
                                  kliter_t(lms) *m2_prev,
                                  kliter_t(lms) *m2_next,
                                  const u8 *parent_buf, u32 parent_len);
void dpdnet_update_parent_buf(const u8 *parent_buf, u32 parent_len);
void dpdnet_inc_ood_rescue(void);
void dpdnet_clear_parent_buf(void);
const uint8_t *dpdnet_get_parent_raw(uint32_t *out_len);
uint32_t dpdnet_get_m1_len(void);
void dpdnet_encode_live(const u8 *out_buf, u32 out_len, u32 target_state_id, u8 stage_id);
void dpdnet_test_encode_3ch(uint8_t dst[DPDNET_CH][DPDNET_ENC_LEN],
                            const u8 *out_buf, u32 out_len, u32 target_state_id, u8 stage_id);
u32  dpdnet_score_candidate(u32 *out_score_x10000);
uint32_t dpdnet_profile_edges(const u8 *trace_bits, const u8 *var_bytes, u32 ipw_mult,
                              uint16_t *out_e1, uint16_t *out_e2, uint16_t *out_e3,
                              uint16_t *out_hit_cnt, uint32_t *out_coarse_hash);
void dpdnet_send_feedback(uint32_t coarse_hash, uint16_t e1, uint16_t e2,
                          uint16_t e3, uint16_t hit_cnt,
                          u32 new_cov, u32 new_edge, u32 new_state,
                          u64 exec_us, u32 is_probe, u32 score_x10000, u32 fault);

/* Closed-loop CNN spatial-fragility span picker & pure threshold micro-batch admission */
int  dpdnet_escape_is_enabled(void);
int  dpdnet_is_no_gate(void);
int  dpdnet_has_sens(void);
int  dpdnet_sens_was_queried(void);
void dpdnet_query_block_sensitivity(const u8 *in_buf, u32 len, u32 target_state_id);
int  dpdnet_pick_fragility_span(u32 len, int want_high_frag, u32 r_seed,
                                u32 *out_bs, u32 *out_be);
void dpdnet_batch_reset(void);
u32  dpdnet_batch_count(void);
void dpdnet_batch_push(const u8 *buf, u32 len, u32 target_state_id, u8 stage_id);
u32  dpdnet_batch_decide(u32 k_slot, u32 rng_seed,
                         u32 *out_win_idx, u32 *out_win_dec, u32 *out_win_sc,
                         u32 *out_suppressed);
const u8 *dpdnet_batch_get_buf(u32 idx, u32 *out_len);
void dpdnet_batch_activate_winner(u32 idx, u32 dec, u32 score_x10000);

#endif /* _AICOMMON_H */
