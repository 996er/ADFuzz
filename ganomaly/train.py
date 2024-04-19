"""
TRAIN GANOMALY

. Example: Run the following command from the terminal.
    run train.py                             \
        --model ganomaly                        \
        --dataset UCSD_Anomaly_Dataset/UCSDped1 \
        --batchsize 32                          \
        --isize 256                         \
        --nz 512                                \
        --ngf 64                               \
        --ndf 64
"""


##
# LIBRARIES
import time
import signal
import os
import os.path
import shutil
from lib.checkTest import loadData
from lib.checkTest import loadTestData
from options import Options
from lib.data import load_data

from lib.model import Ganomaly
from lib.model import BaseModel
from ctypes import *
import sys
import threading
import signal


mutex = threading.Lock()
##
# SHM_SIZE = 1
# SHM_ID = 123456789
#
#
# opt = Options().parse()
#     ##
#     # LOAD DATA
#     # dataloader = load_data(opt)
# dataloader = loadTestData(opt)
#     # dataloader = loadData(opt)
#
#
#     ##
#     # LOAD MODEL
# model = Ganomaly(opt, dataloader)
#     ##
#
#     # TRAIN MODEL
# model.train()
#
#
# try:
#     rt = CDLL('librt.so')
#
# except:
#      rt = CDLL('librt.so.1')
#
#
# shmget = rt.shmget
# shmget.argtypes = [c_int, c_size_t, c_int]
# shmget.restype = c_int
#
# shmat = rt.shmat
# shmat.argtypes = [c_int, POINTER(c_void_p), c_int]
# shmat.restype = POINTER(c_char)
#
# shmid = shmget(SHM_ID, SHM_SIZE, 0O644)
#
# if shmid<0 :
#
#     sys.exit()
#
# else:
#     addr = shmat(shmid,None,0)

# def handler():
#
#     addr[0] = model.validate()
#
#     file_name = '/home/yu/testC/info.txt'
#     with open(file_name, 'r') as f:
#         pid = f.readline().strip('\n')
#     f.close()
#     pid = int(pid)
#     os.kill(pid, 45)






def train(addr,mutex,shmdata):


    # SHM_SIZE = 2
    # SHM_ID = 123456789

    """ Training
    """
    ##
    # ARGUMENTS
    opt = Options().parse()
    ##
    # LOAD DATA
    # dataloader = load_data(opt)
    dataloader = loadTestData(opt)
    # dataloader = loadData(opt)


    ##
    # LOAD MODEL
    model = Ganomaly(opt, dataloader)
    ##

    # TRAIN MODEL
    model.train()

    # print(model.validate())
    # try:
    #     rt = CDLL('librt.so')
    #
    # except:
    #     rt = CDLL('librt.so.1')
    #
    #
    # shmget = rt.shmget
    # shmget.argtypes = [c_int, c_size_t, c_int]
    # shmget.restype = c_int
    #
    # shmat = rt.shmat
    # shmat.argtypes = [c_int, POINTER(c_void_p), c_int]
    # shmat.restype = POINTER(c_int)
    #
    # shmid = shmget(SHM_ID, SHM_SIZE, 0O644)
    #
    # if shmid<0 :
    #
    #     sys.exit()
    #
    # else:
    #     addr = shmat(shmid,None,0)

    # with open("/home/ADFuzz/aflnet/tutorials/lightftp/output/sig.txt", 'wt') as f:
    #     f.write('yes\n')
    #     f.close

    model.validate_batch_no_shm(addr,mutex,shmdata)


    # while True:
    # #     signal.signal(signal.SIGRTMIN + 10, handler)
    #
    #     # signal.signal(signal.SIGINT, bye)
    #
    #
    #     if mutex.acquire(True):
    #
    #         if addr[0] == 1 : #说明afl调用infer，共享内存设置为 1
    #
    #             addr[1] = model.validate()  #把推理结果重新写入共享内存
    #
    #             addr[0] = 0  # 重置为0，告知afl，调用val完成，结果在addr[1]
    #
    #
    #         mutex.release()



def copy2file():
    # root='/home/ADFuzz/aflnet/tutorials/lightftp/out_dir/'


    # trainfile = root+'train/1/'

    # testPath2 = root+'test/2/'

    # testPath1 = root+'test/1/'

    # fileNames=os.listdir(trainfile)

    # names=[]

    # for name in fileNames:
    #     fileName=name.split(',')[-1]  #hash值
    #     names.append(fileName)


    # fileDict=dict((i, names.count(i)) for i in names)



    # # keys=fileDict.keys()

    # testFile2 = {}
    # testFile1 = {}

    # for i in range(0,100):

    #     temTuple=fileDict.popitem()
    #     testFile2[temTuple[0]]=temTuple[1]

    #     temTuple = fileDict.popitem()
    #     testFile1[temTuple[0]] = temTuple[1]


    # for name in fileNames:
    #     fileName = name.split(',')[-1]
    #     if fileName in testFile2:
    #         shutil.move(trainfile+name,testPath2+name)
    #     elif fileName in testFile1:
    #         shutil.copy(trainfile + name, testPath1 + name)

    root='/home/ADFuzz/aflnet/tutorials/lightftp/out_dir/'

    collectfile = root+'collection/1/'

    trainPath = root+'train/1/'

    testPath2 = root+'test/2/'

    testPath1 = root+'test/1/'

    fileNames=os.listdir(collectfile)

    names=[]

    for name in fileNames:
        fileName=name.split(',')[-1]  #hash值/状态值
        names.append(fileName)

    #统计了执行次数，和路径/状态
    fileDict=dict((i, names.count(i)) for i in names) 

    #对结果进行排序
    sorted_dict = {k: v for k, v in sorted(fileDict.items(), key=lambda item: item[1])} 
    
    #排序完，应该选择状态次数较多（高频）的种子作为训练数据，低频种子作为测试数据进行验证
    # keys=fileDict.keys()
    
    trainFile = {} #存放训练集
    testFile  = {} #存放测试集
    # testFile1 = {} #存放测试集2


    for k,v in sorted_dict.items():

        if v > 20 : #选择频率为多少作为训练集 如果阈值的值是定死的，很容易出bug，有可能所有的路径都大于阈值
            trainFile[k]=v
        else:       #反之作为低频测试集
            testFile[k]=v


    #选择种子copy到test文件中
    # for i in range(0,5):

    #     temTuple=fileDict.popitem()
    #     testFile2[temTuple[0]]=temTuple[1]

    #     temTuple = fileDict.popitem()
    #     testFile1[temTuple[0]] = temTuple[1]

    count = 0
    for name in fileNames:
        fileName = name.split(',')[-1]
        if fileName in trainFile:
            shutil.copy(collectfile + name, trainPath + name)
            #不应该只取一个类别的十个，应该每个类别的取一些，这样更丰富
            if count < 10: #训练集中正常样本数量
                shutil.copy(collectfile + name, testPath1 + name)
                count=count+1
        elif fileName in testFile:
            shutil.copy(collectfile + name, testPath2 + name)



if __name__ == '__main__':

    SHM_SIZE = 2
    SHM_ID = 123456789
    SHM_DATA_ID = 12345671
    SHM_DATA_SIZE = 4096
    SHM_DATA_NUM = 1

    try:
        rt = CDLL('librt.so')

    except:
        rt = CDLL('librt.so.1')

    shmget = rt.shmget
    shmget.argtypes = [c_int, c_size_t, c_int]
    shmget.restype = c_int

    shmat = rt.shmat
    shmat.argtypes = [c_int, POINTER(c_void_p), c_int]
    shmat.restype = POINTER(c_int)

    shmid = shmget(SHM_ID, SHM_SIZE, 0O644)

    # signal.pause()

    if shmid < 0:

        sys.exit()

    else:
        addr = shmat(shmid, None, 0)

    shmdataid=[]
    shmdata=[]
    for i in range(SHM_DATA_NUM):
        shmdataid.append(shmget(SHM_DATA_ID+i, SHM_DATA_SIZE, 0O644))
        if shmdataid[i] < 0:
            sys.exit()
        else:
            temp_addr=shmat(shmdataid[i], None, 0)
            shmdata.append(temp_addr)

    copy2file()

    train(addr,mutex,shmdata)

