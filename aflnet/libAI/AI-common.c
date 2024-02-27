

#include "AI-common.h";


static u8 train_model(){
    //首次训练
    if ( train_flag==0 ){ //保证只训练一次

        train_flag = 1;

        train_pid=fork();
        if (train_pid<0) {
            PFATAL("Failed to train model.");
        }

        if (!train_pid){


            cpu_set_t mask_child;
            cpu_set_t get;
            CPU_ZERO(&mask_child);
            CPU_SET(2, &mask_child);

            if (sched_setaffinity(0, sizeof(mask_child), &mask_child) == -1) {
                PFATAL("Failed to bind child'cpu.");
            }

            //启动模型训练
            char * execv_str[]={"python","/home/yu/公共的/ganomaly/train.py",
                                "--dataset", "testMain" ,
                                "--batchsize" ,"32" ,
                                "--nc" ,"1" ,
                                "--isize","32",
                                "--niter" ,"10",
                                "--nz" ,"100",NULL};

            execv("/home/yu/公共的/anaconda3/envs/ganomaly/bin/python",execv_str);  //train model

            return -1;    //训练模型失败
        }

    }

    else{                   //判断weight文件是否存在，存在则训练完成，开启预测模式

        char * model_path ="/home/yu/公共的/FoRTE-FuzzBench/binutils/output/ganomaly/testMain/domain.txt";

        if ( (access(model_path, F_OK)) == 0 ) {

            return 1;   //说明weight文件存在

        }
        else

            return 0;

    }


    //第二次训练

}


static u8 infer(){

    //推理

}


static void remove_shm(){


}


static void setup_info_shm(){

}