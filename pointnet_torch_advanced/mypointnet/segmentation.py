# import sys
# sys.path.insert(0, "D:/mty/pythonfolder/mypointnet")

from pointnet.dataset import S3DISDataSetTxt,ScanNetDataSetTxt
from pointnet.model import Semantic_Segmentation,Semantic_Segmentation_Loss

import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset,DataLoader
#import h5py
import glob
import os
import json
from tqdm import tqdm
import sys
import open3d as o3d
from tqdm import tqdm


DATA_PATH = 'mypointnet/data/Stanford3dDataset_v1.2_Aligned_Version'    # 数据集所在目录
BASE_DIR = "./Pointnet_Pointnet2_pytorch-master/data_utils"
ROOT_DIR = os.path.dirname(BASE_DIR)   # "./Pointnet_Pointnet2_pytorch-master"

classes = [i.strip() for i in open(BASE_DIR+"/meta/class_names.txt")]    # ['ceiling', 'floor', 'wall', 'beam', 'column', 'window', 'door', 'table', 'chair', 'sofa', 'bookcase', 'board', 'clutter']
classes2label = {classes[i]:i for i in range(len(classes))}     # {'ceiling': 0, 'floor': 1, 'wall': 2, 'beam': 3, 'column': 4, 'window': 5, 'door': 6, 'table': 7, 'chair': 8, 'sofa': 9, 'bookcase': 10, 'board': 11, 'clutter': 12}
classes2color = {'ceiling':[0,255,0],'floor':[0,0,255],'wall':[0,255,255],'beam':[255,255,0],
         'column':[255,0,255],'window':[100,100,255],'door':[200,200,100],'table':[170,120,200],
         'chair':[255,0,0],'sofa':[200,100,100],'bookcase':[10,200,100],'board':[200,200,200],'clutter':[50,50,50]}

easy_view_labels = [7,8,9,10,11,1]   # 点云进行可视化时，容易观察到的类别

label2color = { classes2label[cls]:classes2color[cls] for cls in classes }   # {0: [0, 255, 0],1: [0, 0, 255],2: [0, 255, 255],3: [255, 255, 0]4: [255, 0, 255],5: [100, 100, 255],6: [200, 200, 100],7: [170, 120, 200],8: [255, 0, 0],9: [200, 100, 100],10: [10, 200, 100],11: [200, 200, 200],12: [50, 50, 50]}


# 将原始数据打上label
def collect_point_label(anno_path, out_filename, file_format=".txt"):
    '''
        把原始数据集转换为 data_label 文件（每行：XYZRGBL，L：label）

        anno_path：annotations的路径。例如：Area_1/office_2/Annotations/
        out_filename：保存文件（data_label）的路径
        file_format：保存文件的格式， 只有两种格式：.txt 或 .npy

        return: None

        github源代码中注释如下：
            Note: the points are shifted before save, the most negative point is now at origin.
            注意：这些点在保存之前被移动，现在最负的点在原点。
    '''
    points_list = []
    anno_files = [anno_path + "/" + i for i in os.listdir(anno_path) if
                  i.endswith(".txt")]  # 把 Annotations 文件夹下，以.txt结尾的文件取出

    for file in anno_files:
        # print(file)    # ./Pointnet_Pointnet2_pytorch-master/data/s3dis/Stanford3dDataset_v1.2_Aligned_Version/Area_1/conferenceRoom_1/Annotations/beam_1.txt
        cls = os.path.basename(file).split("_")[0]  # beam
        if cls == "stairs":  # 有些 Annotations 文件夹下，有 stairs 类别，例如：Area_1/hallway_8/Annotations
            cls = "clutter"

        points = np.loadtxt(file, encoding="utf8")  # 加载点云数据（XYZRGB）
        labels = np.ones([points.shape[0], 1]) * classes2label[cls]  # L：label
        points_list.append(
            np.concatenate([points, labels], 1))  # np.concatenate((a1, a2, ...), axis)。axis：0 将a1与a2行连接；1 将a1与a2列连接

    data_label = np.concatenate(points_list, 0)  # 将 points_list 中的数据，全部进行 行连接

    xyz_min = np.min(data_label[:, 0:3], axis=0)  # 为什么这样？在该方法定义处，有解释
    data_label[:, 0:3] = data_label[:, 0:3] - xyz_min

    # 保存data_label   （PS：在这我个人比较喜欢使用 .txt格式保存，因为 .npy格式没有使用过）
    if file_format == ".txt":
        with open(out_filename, "w") as f:
            for i in data_label:  # 遍历 data_label 每行
                f.write("%f %f %f %d %d %d %d\n" % (i[0], i[1], i[2], i[3], i[4], i[5], i[6]))
    elif file_format == ".npy":
        np.save(out_filename, data_label)
    else:
        print('ERROR!! Unknown file format: %s, please use .txt or .npy.' % (file_format))
        exit()




train_dataset = ScanNetDataSetTxt(split="train")
val_dataset = ScanNetDataSetTxt(split="test")
train_dataloader = DataLoader(train_dataset, batch_size=12, shuffle=True, num_workers=0, drop_last=True)
val_dataloader = DataLoader(val_dataset, batch_size=12, shuffle=True, num_workers=0, drop_last=True)

blue = lambda x: '\033[94m' + x + '\033[0m'  #lamba函数，终端输出文本会变成蓝色


lr = 0.01
EPOCH = 60

weights = torch.tensor(train_dataset.labelweights, dtype=torch.float64)  # 各类的权重

model = Semantic_Segmentation(14).double()  # 13：语义分割的类别总数
optimizer = optim.Adam(model.parameters(), lr)  # 优化器
criterion = Semantic_Segmentation_Loss()  # 损失函数

if torch.cuda.is_available():
    model = model.cuda()
    weights = weights.cuda()

val_losses=[]
accuracis=[]


test_losses = []
val_miou = []
val_accuracy = []
val_avg_accuracy = []

import torch
torch.cuda.empty_cache()


# checkpath='mypointnet/data/model/model_state_dict4.pkl'
# model.load_state_dict(torch.load(checkpath))



#
# #假设保存下来的损失，准确率都丢失了，但是我们保存了每一轮的权重，则可以这样，用每一轮的权重分别评估测试集与验证集，得到的效果是一样的
# model.load_state_dict(torch.load("mypointnet/data/model/model_state_dict1.pkl"))
# model.eval()  # 评估模式
#
# # 定义自定义的损失函数
# criterion = Semantic_Segmentation_Loss()  # 这里是你自定义的损失函数
#
# # 验证
# with torch.no_grad():
#     num_batch = len(train_dataloader)
#     total_correct = 0
#     total_point_number = 0
#     loss_sum = 0
#     labelweights = np.zeros(13)
#
#     total_correct_class = [0] * 13  # 各类别预测正确的总数量，同时也是IOU的分子
#     tota1_point_number_class = [0] * 13  # 各类别的总点数
#     total_iou_deno_class = [0] * 13  # IOU的分母
#
#     model = model.eval()
#     for points, labels in tqdm(train_dataloader, total=num_batch, desc="Validation", ncols=100):
#         # for points, labels in val_dataloader:
#         points = points.type(torch.float64)  # points.shape：[32, 4096, 9]
#         labels = labels.type(torch.long)  # labels.shape：[32, 4096]
#
#         if torch.cuda.is_available():
#             points = points.cuda()  # 将 points 移动到 GPU
#             labels = labels.cuda()  # 将 labels 移动到 GPU
#
#         points = points.transpose(2, 1)
#         labels = labels.reshape(-1)  # [32×4096]
#
#         sem_pre, stn64 = model(points)  # sem_pre：[B, N, 13]
#         sem_pre = sem_pre.reshape(-1, 13)  # [B×N, 13]
#
#         loss = criterion(sem_pre, labels, stn64, weights)  # 权重在这里会加入损失计算
#         loss_sum = loss_sum + loss.item()
#
#         pre_class = sem_pre.max(-1)[1]
#         correct = torch.sum(pre_class == labels)
#         total_correct = total_correct + correct
#
#         total_point_number = total_point_number + points.shape[0] * points.shape[2]
#
#         temp, _ = np.histogram(labels.cpu().numpy(), range(14))
#         labelweights = labelweights + temp
#
#         for i in range(13):
#             tota1_point_number_class[i] = tota1_point_number_class[i] + torch.sum(labels == i).item()
#             total_correct_class[i] = total_correct_class[i] + torch.sum((pre_class == i) & (labels == i)).item()
#             total_iou_deno_class[i] = total_iou_deno_class[i] + torch.sum((pre_class == i) | (labels == i)).item()
#
#     labelweights = labelweights / np.sum(labelweights)
#     mIOU = np.mean(np.array(total_correct_class) / (np.array(total_iou_deno_class) + 1e-10))
#     print("测试集 平均损失：%s，Avg mIOU：%s，准确率：%s，Avg 准确率：%s" % (str(loss_sum / num_batch), str(mIOU),
#                                                                       str(total_correct / total_point_number),
#                                                                       str(np.mean(
#                                                                           np.array(total_correct_class) / np.array(
#                                                                               tota1_point_number_class)))))
#     val_losses.append(loss_sum / num_batch)
#     val_miou.append(mIOU)
#     val_accuracy.append(total_correct / total_point_number)
#     val_avg_accuracy.append(np.mean(
#         np.array(total_correct_class) / np.array(tota1_point_number_class)
#     ))
#
#
#
#
#


import matplotlib.pyplot as plt

# # 假设你已经有了以下数据
# val_losses = []  # 训练时的损失
# accuracis = []  # 训练时的精度
# test_losses = []  # 测试时的损失
# val_miou = []  # 测试时的 mIoU
# val_accuracy = []  # 测试时的精度
# val_avg_accuracy = []  # 测试时的平均精度

# 假设这些列表已经包含了你所有的训练和测试数据

epochs = range(1, len(val_losses) + 1)  # 假设每个列表长度相同，代表训练的轮次

# 绘制训练损失和测试损失
plt.figure(figsize=(12, 8))

plt.subplot(2, 2, 1)
plt.plot(epochs, val_losses, label='Training Loss', color='blue')
plt.plot(epochs, test_losses, label='Test Loss', color='red')
plt.title('Loss Curves')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()

# 绘制训练精度和测试精度
plt.subplot(2, 2, 2)
plt.plot(epochs, accuracis, label='Training Accuracy', color='green')
plt.plot(epochs, val_accuracy, label='Validation Accuracy', color='orange')
plt.title('Accuracy Curves')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.legend()

# 绘制mIoU
plt.subplot(2, 2, 3)
plt.plot(epochs, val_miou, label='Validation mIoU', color='purple')
plt.title('Validation mIoU')
plt.xlabel('Epochs')
plt.ylabel('mIoU')
plt.legend()

# 绘制平均精度
plt.subplot(2, 2, 4)
plt.plot(epochs, val_avg_accuracy, label='Validation Avg Accuracy', color='brown')
plt.title('Validation Avg Accuracy')
plt.xlabel('Epochs')
plt.ylabel('Avg Accuracy')
plt.legend()

# 调整子图间距
plt.tight_layout()

# 显示图形
plt.show(block=True)



for batch_idx, (points, labels) in enumerate(train_dataloader):
    print(f"Batch {batch_idx}:")
    print("Labels:", labels)
    print("Unique Labels:", torch.unique(labels))
    break  # 打印一个批次后退出，避免过多输出

