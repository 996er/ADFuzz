
#include "types.h"
#include "config.h"
#include <pthread.h>
#include <sys/file.h>
#include <unistd.h>

#define SHM_DATA_NUM 32

#define SHM_INFO_SIZE 33
#define SHM_DATA_SIZE 1024

#define SHM_INFO_ID 123456789
#define SHM_INFO_DATA_ID 12345671

pthread_mutex_t mutex = PTHREAD_MUTEX_INITIALIZER;

int *info_bits = NULL;                /* SHM with info bitmap  */
u8 *info_data_bit[SHM_DATA_NUM];                /* SHM with info bitmap  */

static u8 var_bytes[MAP_SIZE];       /* Bytes that appear to be variable */
static s32 shm_id;                    /* ID of the SHM region             */
static s32 shm_info_id;               /* ID of the SHM region             */
static s32 shm_info_data_id[SHM_DATA_NUM];



static u32 infer_flag = 0,
success_infer = 0,
success_flag = 0,          /* the flag of the success          */
train_flag = 0,            /* the flag of the trainning        */
last_new_path=0;

static s32 val_pid = -1,                /* PID of the inference           */
rcv_pid = -1,
train_pid = -1;            /* PID of the train model           */


static u8 train_model();
static u8 infer();

static void remove_shm();
static void setup_info_shm();