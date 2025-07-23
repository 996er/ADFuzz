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
# import matplotlib
# matplotlib.use('Agg')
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

SHM_SIZE = 2
SHM_ID = 123456789
SHM_DATA_ID = 12345671
SHM_DATA_SIZE = 65536
SHM_DATA_NUM = 1

def train(addr,mutex,shmdata):



    """ Training
    """
    # ARGUMENTS
    opt = Options().parse()

    while True:

        copy2file(opt)

        # LOAD DATA
        dataloader = loadTestData(opt)


        ##
        # LOAD MODEL
        model = Ganomaly(opt, dataloader)
        ##

        # TRAIN MODEL
        model.train()



        model.validate_batch_no_shm(addr,mutex,shmdata)
        

        wait_fuzzer(opt,addr)




def is_folder_empty(folder_path):
    # 检查文件夹是否存在
    if not os.path.exists(folder_path):
        return False

    # 检查文件夹是否为空
    if len(os.listdir(folder_path)) == 0:
        return True
    else:
        return False

def delete_files_in_folder(folder_path):
    # 检查文件夹是否存在
    if not os.path.exists(folder_path):
        return

    # 删除文件夹下的所有文件
    for filename in os.listdir(folder_path):
        file_path = os.path.join(folder_path, filename)
        if os.path.isfile(file_path):
            os.remove(file_path)

def wait_fuzzer(opt,addr):

    root=opt.dataroot

    collectfile = root+'collection/1/'

    trainPath = root+'train/1/'  #normal

    testPath2 = root+'test/2/'   #abnormal

    testPath1 = root+'test/1/'

    #再次训练时，清空训练集和测试集

    # 判断文件夹是否为空
    if not is_folder_empty(trainPath):
        # 删除文件夹下的文件
        delete_files_in_folder(trainPath)
    # 判断文件夹是否为空
    if not is_folder_empty(testPath2):
        # 删除文件夹下的文件
        delete_files_in_folder(testPath2)
    # 判断文件夹是否为空
    if not is_folder_empty(testPath1):
        # 删除文件夹下的文件
        delete_files_in_folder(testPath1)
    # 判断文件夹是否为空
    if not is_folder_empty(collectfile):
        # 删除文件夹下的文件
        delete_files_in_folder(collectfile)


    #删除domain.txt确保第二次训练成功
    infoDir = os.path.join(opt.outf, opt.name)
    if not is_folder_empty(infoDir):
        file_name = os.path.join(infoDir, 'domain.txt')
        if os.path.exists(file_name):
            os.remove(file_name)

    while True: 
        if addr[SHM_DATA_NUM] == 3: #再次收集训练集完成
            break



def copy2file(opt):

    root=opt.dataroot

    collectfile = root+'collection/1/'

    trainPath = root+'train/1/'  #normal

    testPath2 = root+'test/2/'   #abnormal

    testPath1 = root+'test/1/'


    fileNames=os.listdir(collectfile)

    

    names=[]

    for name in fileNames:
        fileName=name.split(',')[-1]  #hash值/状态值
        names.append(fileName)

    #统计了执行次数，和路径/状态
    fileDict=dict((i, names.count(i)) for i in names) 

    #对结果进行排序
    sorted_dict = sorted(fileDict.items(), key=lambda x: (-x[1], x[0]))
    
    #排序完，应该选择状态次数较多（高频）的种子作为训练数据，低频种子作为测试数据进行验证
    # keys=fileDict.keys()

    total = sum(fileDict.values())
    threshold = opt.threshold * total

    trainFile = {} #存放训练集
    testFile  = {} #存放测试集
    # testFile1 = {} #存放测试集2


    #此处v的值应该设置一个算法，而不是定死的。

    cum_sum = 0.0

    for k,v in sorted_dict:

        if cum_sum < threshold:

            trainFile[k] = v
            
            cum_sum += v
        
        else:
        
            testFile[k] = v

    temp = sum(testFile.values())

    if opt.test_num > temp :

        opt.test_num = temp

        

    train_count = 0
    test_count = 0

    for name in fileNames:

        fileName = name.split(',')[-1]

        if fileName in trainFile:

            if train_count < opt.test_num:

                shutil.move(collectfile + name, testPath1 + name)

                train_count = train_count+1

            else:

                shutil.move(collectfile + name, trainPath + name)
                #不应该只取一个类别的十个，应该每个类别的取一些，这样更丰富

        elif fileName in testFile:

            if test_count < opt.test_num:

                test_count = test_count+1

                shutil.move(collectfile + name, testPath2 + name)  #异常路径





if __name__ == '__main__':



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


    # addr=0
    # shmdata=0
    train(addr,mutex,shmdata)

