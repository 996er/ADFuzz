
import os
import os.path
import shutil
import sys

if __name__ == '__main__':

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
