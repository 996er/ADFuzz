

#include "aicommon.h";
int *info_bits = NULL;                /* SHM with info bitmap  */
u8 *info_data_bit[SHM_DATA_NUM];                /* SHM with info bitmap  */


//u8 var_bytes[MAP_SIZE];             /* Bytes that appear to be variable */
//s32 shm_id;                         /* ID of the SHM region             */
static s32 shm_info_id;                    /* ID of the SHM region             */
s32 shm_info_data_id[SHM_DATA_NUM];
u8 *temp_out_buf[SHM_DATA_NUM];
s32 temp_out_buf_len[SHM_DATA_NUM];

//配置文件读取
static void read_config(){

}

//配置文件接续
static void parse_config(){

}

//模型训练
u8 train_model(){

    //此函数只需要开启训练模型即可

    /*所需参数：
        model_args   模型启动字符串：启动模型训练的命令       从config文件中读取
        python_path  解释器路径字符串：python执行路径        添加至环境变量
        weight_path  权重文件字符串：权重文件路径            添加至环境变量
    */


    //开启进程，子进程训练模型


    //首次训练
    if ( train_flag == 0 ){ 
        
        //保证只训练一次
        train_flag = 1;

        train_pid=fork();

        //失败
        if (train_pid<0) {
            PFATAL("Failed to fork train model.");
        }

        //子进程启动
        if (!train_pid){

            // int fileDescriptor = open("./output.txt", O_WRONLY | O_CREAT | O_TRUNC, S_IRUSR | S_IWUSR);
            // if (fileDescriptor == -1) {
            //     perror("open");
            //     return 1;
            // }

            // // 将标准输出重定向到文件描述符
            // if (dup2(fileDescriptor, STDOUT_FILENO) == -1) {
            //     perror("dup2");
            //     return -1;
            // }

            //分配到不同CPU核心
            static cpu_set_t mask_child;
            static cpu_set_t get;
            CPU_ZERO(&mask_child);
            CPU_SET(2, &mask_child);

            if (sched_setaffinity(0, sizeof(mask_child), &mask_child) == -1) {
                PFATAL("Failed to bind child'cpu.");
            }

            //启动模型训练
            // char * execv_str[]={"python","/home/yu/公共的/ganomaly/train.py",
            //                     "--dataset", "testMain" ,
            //                     "--batchsize" ,"32" ,
            //                     "--nc" ,"1" ,
            //                     "--isize","32",
            //                     "--niter" ,"10",
            //                     "--nz" ,"100",NULL};

            // execv("/home/yu/公共的/anaconda3/envs/ganomaly/bin/python",execv_str);  //train model
            execv(python_path,model_args);



            return -1;    //训练模型失败
        }

    }
    
    else{

        //判断weight文件是否存在，存在则训练完成，开启预测模式
        //char * model_path ="/home/yu/公共的/FoRTE-FuzzBench/binutils/output/ganomaly/testMain/domain.txt";

        if ( (access(weight_path, F_OK)) == 0 ) {

            return 1;   //说明weight文件存在

        }
            

    }

    return 0;  //正常训练但是还没训练完成

    //第二次训练

}

// //模型成功标志
// int model_success(){

//     //判断模型训练完成

//     //通过判断模型的权重文件是否已经生成

//     if ((access(model_path,F_OK)) == 0 ) {

//         return 1;
//     }
//     else return 0;


// }

//模型推理
int infer(){

    //推理


    if (infer_flag == 0) {

        pthread_mutex_lock(&mutex);

        info_bits[SHM_DATA_NUM] = 1;

        pthread_mutex_unlock(&mutex);

        infer_flag = 1;
    }


    if(info_bits[SHM_DATA_NUM] == 0) { //说明model.validata的结果已经出来
        infer_flag=0;
        return 1;
    }

    return 0;


}



//清除种子缓冲区
void remove_seeds_shm(){


    shmctl(shm_info_id, IPC_RMID, NULL);
    int i;
    for (i = 0; i < SHM_DATA_NUM; i++) {
        shmctl(shm_info_data_id[i], IPC_RMID, NULL);
    }

}

//设置消息缓冲区通信
void setup_info_shm(){
    
    shm_info_id = shmget(SHM_INFO_ID, SHM_INFO_SIZE, IPC_CREAT | IPC_EXCL | 0644);

    if (shm_info_id < 0) PFATAL("shmget() failed");

    atexit(remove_seeds_shm);


    info_bits = shmat(shm_info_id, NULL, 0);

    if (info_bits == (void *) -1) PFATAL("shmat() failed");


    int i;

    for (i = 0;i < SHM_DATA_NUM;i++) {

        shm_info_data_id[i] = shmget(SHM_INFO_DATA_ID+i, SHM_DATA_SIZE, IPC_CREAT | IPC_EXCL | 0644);

        if (shm_info_data_id[i] < 0) PFATAL("shmget() failed");

        atexit(remove_seeds_shm);


        info_data_bit[i] = shmat(shm_info_data_id[i], NULL, 0);

        if (info_data_bit[i] == (void *) -1) PFATAL("shmat() failed");

    }

}


//种子收集，训练集构建
// int collect_dataset(u8 train_num,stage_name,out_dir,hnb,cur_hash){

//     u8 *fn = "";

//     //收集特定数量的种子作为训练集
//     //只收集破坏性变异种子
//     if(train_num < TRAIN_NUM && stage_name == "havoc"){
//         #ifndef SIMPLE_FILES

//         fn = alloc_printf("%s/train/1/id:%06u,%s,%d", out_dir, train_num, describe_op(hnb), cur_hash);

//         #else

//         fn = alloc_printf("%s/train/1/id_%06u", out_dir, queued_paths);

//         #endif /* ^!SIMPLE_FILES */
//         fd = open(fn, O_WRONLY | O_CREAT | O_EXCL, 0600);
//         if (fd < 0) PFATAL("Unable to create '%s'", fn);
//         ck_write(fd, mem, len, fn);
//         close(fd);
//         ck_free(fn);
//         train_num++;
//         return 0;

//     }





/********************orig****************************/
//     if (DL_mode) {  //DL模式下

// //                q = queue_top;

// //                while (q) {
// //                if (q->exec_cksum == cur_hash && count<queued_paths*1000) {//存在hash相同的文件下用来训练,直接return
// //                    if (q->exec_cksum == cur_hash) {//存在hash相同的文件下用来训练,直接return
//         if(count<50000 && stage_name == "havoc"){
//                 #ifndef SIMPLE_FILES

//                 fn = alloc_printf("%s/train/1/id:%06u,%s,%d", out_dir, count, describe_op(hnb), cur_hash);

//                 #else

//                 fn = alloc_printf("%s/train/1/id_%06u", out_dir, queued_paths);

//                 #endif /* ^!SIMPLE_FILES */
//                 fd = open(fn, O_WRONLY | O_CREAT | O_EXCL, 0600);
//                 if (fd < 0) PFATAL("Unable to create '%s'", fn);
//                 ck_write(fd, mem, len, fn);
//                 close(fd);
//                 ck_free(fn);
//                 count++;
//                 return 0;
//             }

//         if (success_flag == 0 && count == 50000 ) {

//             if (train_model() == 1) {
//                 success_flag = 1;

//             } else if (train_model() == -1) {
//                 PFATAL("Failed to train model.");
//             }
//         }
// //                    q = q->next;
// //                }

//     }


/********************orig****************************/


// }


//缓冲区
// void seeds_shm(){

//     if (DL_mode && success_flag && temp_len < SHM_DATA_SIZE) {//DL_mode
//             havoc_seeds_count++;

//             if (havoc_seeds_count % SHM_DATA_NUM == 0) {  //每生成够八个种子，判断完后在运行
//                 havoc_seeds_count=0;
//                 memset(info_data_bit[0], 0, SHM_DATA_SIZE);
//                 temp_out_buf_len[0] = temp_len;
//                 memcpy(info_data_bit[0],out_buf, temp_len);   //保存种子和长度到
// //                temp_out_buf[0]=out_buf;

//                 //将种子数组丢入模型中，进行判断，返回判断值数组，是否需要执行

//                 if(infer()) {

//                     success_infer=success_infer+SHM_DATA_NUM;
//                     for (index = 0; index < SHM_DATA_NUM; index++) {  //判断8个种子的推断结果

//                         if (info_bits[index] == 0) {       //如果是0就跳过
//                             total_execs++;
//                             infer_no_run++;
//                             show_stats();

//                             continue;
//                         } else {                             //如果是1就运行
//                             infer_run++;
//                             succ_infer = 1;
// //
// //                                if (temp_len < len) out_buf = ck_realloc(out_buf, len);

//                             u8 *temp_buf;
//                             if (temp_out_buf_len[index] < 1 || temp_out_buf_len[index] > SHM_DATA_SIZE)
//                                 temp_out_buf_len[index] = SHM_DATA_SIZE;
//                             temp_buf = ck_alloc_nozero(temp_out_buf_len[index]);

// //                                memset(out_buf, 0, len);

//                             memcpy(temp_buf, info_data_bit[index], temp_out_buf_len[index]);

// //                                pthread_mutex_unlock(&mutex);
//                             if (common_fuzz_stuff(argv, temp_buf, temp_out_buf_len[index])) {
//                                 ck_free(temp_buf);
//                                 goto abandon_entry;
//                             }


//                             ck_free(temp_buf);

//                             /* If we're finding new stuff, let's run for a bit longer, limits
//                            permitting. */
//                             if (queued_paths != havoc_queued) {

//                                 if (perf_score <= HAVOC_MAX_MULT * 100) {
//                                     stage_max *= 2;
//                                     perf_score *= 2;
//                                 }

//                                 havoc_queued = queued_paths;

//                             }

//                         }
// //                            pthread_mutex_unlock(&mutex);

//                     }

//                 }
//                 else{
//                         havoc_seeds_count = SHM_DATA_NUM - 1;
//                         goto no_infer;
//                 }

//                         if (temp_len < len)
//                             out_buf = ck_realloc(out_buf, len);

//                         temp_len = len;
//                         memcpy(out_buf, in_buf, len);

//             }


//             else { //不够八个种子，就先缓存下来   temp_count从1开始
//                 int temp_count;
//                 temp_count = havoc_seeds_count % SHM_DATA_NUM;
//                 memset(info_data_bit[temp_count], 0, SHM_DATA_SIZE);
//                 temp_out_buf_len[temp_count] = temp_len;
//                 memcpy(info_data_bit[temp_count],out_buf, temp_len);  //保存变异后的种子,直接存入共享内存

//                 if (temp_len < len) out_buf = ck_realloc(out_buf, len);
//                 temp_len = len;
//                 memcpy(out_buf, in_buf, len);
//             }


//         }

//         else {

//             no_infer:
//             if (common_fuzz_stuff(argv, out_buf, temp_len))
//                 goto abandon_entry;

//             /* out_buf might have been mangled a bit, so let's restore it to its
//            original size and shape. */

//             if (temp_len < len) out_buf = ck_realloc(out_buf, len);

//             temp_len = len;
//             memcpy(out_buf, in_buf, len);

//             /* If we're finding new stuff, let's run for a bit longer, limits
//            permitting. */

//             if (queued_paths != havoc_queued) {

//                 if (perf_score <= HAVOC_MAX_MULT * 100) {
//                     stage_max *= 2;
//                     perf_score *= 2;
//                 }

//                 havoc_queued = queued_paths;

//             }

//         }


// }



