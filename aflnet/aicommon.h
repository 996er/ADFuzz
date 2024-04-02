#ifndef _AICOMMON_H
#define _AICOMMON_H

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include "types.h"
#include "config.h"
#include "debug.h"
#include <sys/file.h>
#include <sys/ipc.h>
#include <sys/shm.h>

#include <stdio.h>
#include <sched.h>
#include <pthread.h>
#include <unistd.h>
#include <stdlib.h>
#include <string.h>

#define SHM_DATA_NUM 32

#define SHM_INFO_SIZE 33
#define SHM_DATA_SIZE 1024

#define SHM_INFO_ID 123456789
#define SHM_INFO_DATA_ID 12345671

// #define TRAIN_DATASET_NUM 5000


static pthread_mutex_t mutex = PTHREAD_MUTEX_INITIALIZER;

static s32 shm_info_id;                    /* ID of the SHM region             */
s32 shm_info_data_id[SHM_DATA_NUM];
u8 *temp_out_buf[SHM_DATA_NUM];
s32 temp_out_buf_len[SHM_DATA_NUM];

static u8 *python_path=NULL;
static u8 **model_args=NULL;
static u8 *weight_path=NULL;

// static u8 *python_path="/usr/bin/python";                    /*Path to the python*/
// static u8 *model_args[]={"python","/home/ADFuzz/ganomaly/train.py",
//                                 "--dataset", "testMain" ,
//                                 "--batchsize" ,"32" ,
//                                 "--nc" ,"1" ,
//                                 "--isize","32",
//                                 "--niter" ,"10",
// 				"--device","cpu",
//                                 "--nz" ,"100",
//                                 NULL};                    /*model args*/
// static u8 *weight_path="/home/ADFuzz/aflnet/tutorials/lightftp/output/sig.txt"; /*Path to the weight file*/
// static u8 *weight_path="/home/ADFuzz/aflnet/tutorials/lightftp/output/ganomaly/testMain/train/weights";                    /*Path to the weight file*/
// static u8 *weight_path="/home/ADFuzz/ganomaly/output/ganomaly/testMain/train/weights";                    /*Path to the weight file*/
 


static u8 DL_mode           = 0 ;
 
static u32 infer_flag       = 0 ,
success_infer               = 0 ,
success_flag                = 0 ,          /* the flag of the success          */
last_new_path               = 0 ,
train_num                   = 0 ,
cur_hash                    = 0 ,
havoc_seeds_count           = 0 ,
temp_numbers                = 0 ,
seeds_count                 = 0 ,
seed_index                  = 0 ;

static u64 infer_run        = 0 ,
infer_no_run                = 0 ,
succ_infer                  = 0 ;


static s32 val_pid          = -1,                /* PID of the inference           */
rcv_pid                     = -1,
train_pid                   = -1;            /* PID of the train model           */


struct ConfigInfo
{
	char key[64];
	char val[512];
};


u8 train_model();
int infer();

void remove_seeds_shm();
void setup_info_shm();


//int collect_dataset();
//void seeds_shm();

//获得文件有效行数
int getLines_ConfigFile(FILE *file);
//加载配置文件
int loadFile_ConfigFile(const char *filePath,char ***fileData,int *lines);
//解析配置文件
void parseFile_ConfigFile(char **fileData, int lines, struct ConfigInfo **info);
//获得指定配置信息
char* getInfo_ConfigFile(const char *key, struct ConfigInfo *info,int line);
//释放配置文件信息
// void destroInfo_ConfigFile(struct ConfigInfo *info);
//判断当前行是否有效
int isValid_ConfigFile(const char *buf);
//解析AI模型参数为二维数组
char** split_array(char* arr);
//解析配置文件
void parse_config();

#endif
