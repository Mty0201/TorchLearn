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


def extract_class_names(root_dir, output_file):
    """
    遍历 S3DIS 数据集的 Annotations 文件夹，提取所有实例名称并存储到文件中。

    :param root_dir: S3DIS 数据集根目录
    :param output_file: 存储类名的文件路径
    """
    class_names = set()  # 用集合存储类名，确保不重复

    # 遍历根目录
    for dirpath, dirnames, filenames in os.walk(root_dir):
        if "Annotations" in dirpath:  # 检查是否在 Annotations 文件夹中
            for filename in filenames:
                if filename.endswith(".txt"):  # 只处理 .txt 文件
                    # 提取类名（文件名前的部分）
                    class_name = filename.split("_")[0]
                    class_names.add(class_name)

    # 将类名按字典序排序并写入文件
    with open(output_file, "w") as f:
        for name in sorted(class_names):
            f.write(name + "\n")

    print(f"已提取 {len(class_names)} 个类名，存储在 {output_file}")


# 设置数据集的根目录和输出文件路径
# s3dis_root = r"mypointnet/data/Stanford3dDataset_v1.2_Aligned_Version"  # 替换为你的 S3DIS 数据集路径
# output_txt = "mypointnet/data_utils/meta/class_names.txt"
#
# # 调用函数
# extract_class_names(s3dis_root, output_txt)



# DATA_PATH = 'mypointnet/data/Stanford3dDataset_v1.2_Aligned_Version'    # 数据集所在目录
# BASE_DIR = "mypointnet/data_utils"
# ROOT_DIR = os.path.dirname(BASE_DIR)   # "./Pointnet_Pointnet2_pytorch-master"
#
#
# #classes = [i.strip() for i in open(BASE_DIR+"/meta/class_names.txt")]    # ['ceiling', 'floor', 'wall', 'beam', 'column', 'window', 'door', 'table', 'chair', 'sofa', 'bookcase', 'board', 'clutter']
#
#
# classes=['ceiling', 'floor', 'wall', 'beam', 'column', 'window', 'door', 'table', 'chair', 'sofa', 'bookcase', 'board', 'clutter']
# classes2label = {classes[i]:i for i in range(len(classes))}     # {'ceiling': 0, 'floor': 1, 'wall': 2, 'beam': 3, 'column': 4, 'window': 5, 'door': 6, 'table': 7, 'chair': 8, 'sofa': 9, 'bookcase': 10, 'board': 11, 'clutter': 12}
# classes2color = {'ceiling':[0,255,0],'floor':[0,0,255],'wall':[0,255,255],'beam':[255,255,0],
#          'column':[255,0,255],'window':[100,100,255],'door':[200,200,100],'table':[170,120,200],
#          'chair':[255,0,0],'sofa':[200,100,100],'bookcase':[10,200,100],'board':[200,200,200],'clutter':[50,50,50]}
#
# easy_view_labels = [7,8,9,10,11,1]   # 点云进行可视化时，容易观察到的类别
#
# label2color = { classes2label[cls]:classes2color[cls] for cls in classes }   # {0: [0, 255, 0],1: [0, 0, 255],2: [0, 255, 255],3: [255, 255, 0]4: [255, 0, 255],5: [100, 100, 255],6: [200, 200, 100],7: [170, 120, 200],8: [255, 0, 0],9: [200, 100, 100],10: [10, 200, 100],11: [200, 200, 200],12: [50, 50, 50]}


def safe_loadtxt(file, **kwargs):
    data = []
    with open(file, "r", encoding="utf8") as f:
        for line in f:
            try:
                data.append(np.fromstring(line, sep=kwargs.get("delimiter", " ")))
            except ValueError:
                print(f"Skipping malformed line: {line.strip()}")
    return np.array(data)





# # 遍历 Annotations 文件夹下的 点云数据(txt格式), 然后调用 collect_point_label() 方法
# anno_paths = []
# with open(BASE_DIR+"/meta/annotations_paths.txt") as f:
#     lines = f.readlines()
#     for line in lines:
#         l = line.strip()
#         anno_paths.append(l)       # ['Area_1/conferenceRoom_1/Annotations']
#
# anno_paths = [os.path.join(DATA_PATH, p) for p in anno_paths]  # ['./Pointnet_Pointnet2_pytorch-master/data/s3dis/Stanford3dDataset_v1.2_Aligned_Version\\Area_1/conferenceRoom_1/Annotations']
#
# output_folder = os.path.join(ROOT_DIR, 'data/s3dis/alter_s3dis_my')    # 原始数据修改后，保存的文件夹。'./Pointnet_Pointnet2_pytorch-master\\data/s3dis/alter_s3dis_my'
#
# if not os.path.exists(output_folder):   # 若不存在 ./Pointnet_Pointnet2_pytorch-master\\data/stanford_indoor3d' 文件夹，则创建
#     os.mkdir(output_folder)
#
# for anno_path in tqdm(anno_paths[188:]):
#     '''
#         windows下，需要 .replace("\\", "/")，否则使用 anno_path.split("/") 后，会产生 ['.', 'Pointnet_Pointnet2_pytorch-master', 'data', 's3dis', 'Stanford3dDataset_v1.2_Aligned_Version\\Area_1', 'conferenceRoom_1', 'Annotations']
#     '''
#     anno_path = anno_path.replace("\\", "/")
#     print(anno_path)      # ./Pointnet_Pointnet2_pytorch-master/data/s3dis/Stanford3dDataset_v1.2_Aligned_Version/Area_1/conferenceRoom_1/Annotations
#     elements = anno_path.split("/")     # ['.', 'Pointnet_Pointnet2_pytorch-master', 'data', 's3dis', 'Stanford3dDataset_v1.2_Aligned_Version', 'Area_1', 'conferenceRoom_1', 'Annotations']
#     out_filename = elements[-3]+"_"+elements[-2]+".txt"     # 保存的文件，Area_1_hallway_1.txt
#     out_filename = output_folder + "/" + out_filename       # 保存文件的完整路径。./Pointnet_Pointnet2_pytorch-master\\data/s3dis/alter_s3dis_my/Area_1_hallway_1.txt
#     collect_point_label(anno_path, out_filename, ".txt")


# txt形式
class S3DISDataSetTxt(Dataset):
    def __init__(self,
                 root="mypointnet/data/s3dis/alter_s3dis_my",
                 split="train",
                 num_point=4096,
                 test_area=5,
                 block_size=1.0,
                 sample_rate=1.0,
                 transform=None):
        '''
            root：数据集所在路径
            split：训练集 或 测试集（"train"、"test"）
            num_point：采样点数
            test_area：测试集、Area_5。也可以取其他数字，论文中取的是5
            block_size：将采样房间变为block_size * block_size的大小，单位：m
            sample_rate：采样率，1表示全采样
            transform：目前不知道，后续补充
        '''

        self.num_point = num_point  # 采样点数
        self.block_size = block_size  # 将采样房间变为block_size * block_size的大小，单位：m
        self.transform = transform
        self.room_points, self.room_labels = [], []  # 点云数据，标签值（指：一个点云文件中，每行数据加上label）
        self.room_coord_min, self.room_coord_max = [], []  # 每个room（点云文件）的各个维度（X、Y、Z）最小值，最大值

        num_point_all = []  # 各room中，点的总数
        labelweights = np.zeros(13)  # array([0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0.])

        rooms = sorted(
            os.listdir(root))  # 数据集文件，['Area_1_WC_1.txt','Area_1_conferenceRoom_1.txt', ..., 'Area_6_pantry_1.txt']
        rooms = [room for room in rooms if "Area_" in room]

        # 数据集分割
        # room.split("_")[1]：即 'Area_1_WC_1.txt'.split("_")[1]
        if split == "train":
            rooms_split = [room for room in rooms if int(room.split("_")[1]) != test_area]
        else:
            rooms_split = [room for room in rooms if int(room.split("_")[1]) == test_area]


        #对每个文件，即每个小场景
        for room_name in tqdm(rooms_split, total=len(rooms_split)):
            room_path = os.path.join(root,
                                     room_name)  # 获取数据集文件， ./Pointnet_Pointnet2_pytorch-master/data/s3dis/alter_s3dis_my\Area_1_WC_1.txt
            room_data = np.loadtxt(room_path)  # 加载数据集，XYZRGBL，N*7

            points, labels = room_data[:, 0:6], room_data[:, 6]

            tmp, _ = np.histogram(labels, range(14))
            labelweights = labelweights + tmp  # 统计全部room中，各点类别的数量

            coord_min, coord_max = np.min(points, 0)[:3], np.max(points, 0)[:3]

            self.room_points.append(points), self.room_labels.append(labels)
            self.room_coord_min.append(coord_min), self.room_coord_max.append(coord_max)
            num_point_all.append(labels.size)

        labelweights = labelweights.astype(np.float32)
        labelweights = labelweights / np.sum(labelweights)  # 各类别点 占 总点数的比例
        # 最大值 / labelweights，作用：将类别数量出现最少的，赋予更多的权重
        # 开3次方：为了使得权重变平，使得它们不易变化
        self.labelweights = np.power(np.max(labelweights) / labelweights, 1 / 3.0)

        sample_prob = num_point_all / np.sum(num_point_all)  # 每个room的点云数 占 总点云数 的比例
        num_iter = int(sample_rate * np.sum(
            num_point_all) / num_point)  # sample_rate * 所有room的总点数 / 采样点数。总共需要迭代 num_iter 次，才能把所有room采样完，采样完所有的点，一个不留
        room_idxs = []
        for index in range(len(rooms_split)):
            # sample_prob[index]：对应room的点云数占总点云数的比例；num_iter：总迭代次数
            room_idxs.extend([index] * int(
                round(sample_prob[index] * num_iter)))  # sample_prob[index] * num_iter：采样第index个room，需要的次数
        self.room_idxs = np.array(room_idxs)
        print("Totally {} samples in {} set.".format(len(self.room_idxs), split))

    def __getitem__(self, index):
        #对每个room，即对每个小场景
        room_idx = self.room_idxs[index]
        points = self.room_points[room_idx]  # N × 6
        labels = self.room_labels[room_idx]  # N × 1
        N = points.shape[0]  # 点的数量

        while (True):
            center = points[np.random.choice(N), :3]  # 随机指定一个点作为block中心
            # 1m × 1m 范围
            block_min = center - [self.block_size / 2.0, self.block_size / 2.0, 0]
            block_max = center + [self.block_size / 2.0, self.block_size / 2.0, 0]
            '''
                np.where(condition, a, b)：满足condition，填充a，否则填充b
                    若没写a,b，只有np.where(condition)，则返回：(array1, array2)，array1满足条件的行，array2：满足条件的列 
            '''
            # 选定在block范围内点的索引
            point_index = np.where(
                (points[:, 0] >= block_min[0]) & (points[:, 0] <= block_max[0]) & (points[:, 1] >= block_min[1]) & (
                            points[:, 1] <= block_max[1]))[0]
            if point_index.shape[0] > 1024:
                break

        # 采样
        if point_index.shape[0] >= self.num_point:
            sample_point_index = np.random.choice(point_index, self.num_point, replace=False)
        else:
            sample_point_index = np.random.choice(point_index, self.num_point, replace=True)

        sample_points = points[sample_point_index, :]  # num_point × 6

        # 归一化
        current_points = np.zeros([self.num_point, 9])  # num_point × 9，XYZRGBX'Y'Z'，X'：X归一化后的坐标
        current_points[:, 6] = sample_points[:, 0] / self.room_coord_max[room_idx][0]
        current_points[:, 7] = sample_points[:, 1] / self.room_coord_max[room_idx][1]
        current_points[:, 8] = sample_points[:, 2] / self.room_coord_max[room_idx][2]
        sample_points[:, 0] = sample_points[:, 0] - center[0]
        sample_points[:, 1] = sample_points[:, 1] - center[1]
        sample_points[:, 3:6] = sample_points[:, 3:6] / 255
        current_points[:, 0:6] = sample_points
        current_labels = labels[sample_point_index]

        if self.transform:
            current_points, current_labels = self.transform(current_points, current_labels)
        return current_points, current_labels

    def __len__(self):
        return len(self.room_idxs)



# txt形式
class ScanNetDataSetTxt(Dataset):
    def __init__(self,
                 root="mypointnet/data/altered_scannet",
                 split="train",
                 num_point=4096*2,
                 #test_area=5,
                 block_size=1.0*1.5,
                 sample_rate=1.0,
                 transform=None):
        '''
            root：数据集所在路径
            split：训练集 或 测试集（"train"、"test"）
            num_point：采样点数
            test_area：测试集、Area_5。也可以取其他数字，论文中取的是5
            block_size：将采样房间变为block_size * block_size的大小，单位：m
            sample_rate：采样率，1表示全采样
            transform：目前不知道，后续补充
        '''

        self.num_point = num_point  # 采样点数
        self.block_size = block_size  # 将采样房间变为block_size * block_size的大小，单位：m
        self.transform = transform
        self.room_points, self.room_labels = [], []  # 点云数据，标签值（指：一个点云文件中，每行数据加上label）
        self.room_coord_min, self.room_coord_max = [], []  # 每个room（点云文件）的各个维度（X、Y、Z）最小值，最大值

        num_point_all = []  # 各room中，点的总数
        labelweights = np.zeros(14)  # array([0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0.])

        # rooms = sorted(
        #     os.listdir(root))  # 数据集文件，['Area_1_WC_1.txt','Area_1_conferenceRoom_1.txt', ..., 'Area_6_pantry_1.txt']
        # rooms = [room for room in rooms if "Area_" in room]

        # 数据集分割
        # room.split("_")[1]：即 'Area_1_WC_1.txt'.split("_")[1]
        if split == "train":
            #rooms_split = [room for room in rooms if int(room.split("_")[1]) != test_area]
            rooms_path=os.path.join(root,'train')
            rooms = sorted(
                os.listdir(rooms_path))  # 数据集文件，['Area_1_WC_1.txt','Area_1_conferenceRoom_1.txt', ..., 'Area_6_pantry_1.txt']
            rooms_split = [room for room in rooms if room.endswith("_XYZRGBL.txt")]
        else:
            #rooms_split = [room for room in rooms if int(room.split("_")[1]) != test_area]
            rooms_path=os.path.join(root,'test')
            rooms = sorted(
                os.listdir(rooms_path))  # 数据集文件，['Area_1_WC_1.txt','Area_1_conferenceRoom_1.txt', ..., 'Area_6_pantry_1.txt']
            rooms_split = [room for room in rooms if room.endswith("_XYZRGBL.txt")]


        #对每个文件，即每个小场景
        for room_name in tqdm(rooms_split, total=len(rooms_split)):
            room_path = os.path.join(root,
                                     split,room_name)  # 获取数据集文件， ./Pointnet_Pointnet2_pytorch-master/data/s3dis/alter_s3dis_my\Area_1_WC_1.txt
            room_data = np.loadtxt(room_path)  # 加载数据集，XYZRGBL，N*7

            points, labels = room_data[:, 0:6], room_data[:, 6]
            #labels=labels-1

            tmp, _ = np.histogram(labels, range(15))
            labelweights = labelweights + tmp  # 统计全部room中，各点类别的数量

            coord_min, coord_max = np.min(points, 0)[:3], np.max(points, 0)[:3]

            self.room_points.append(points), self.room_labels.append(labels)
            self.room_coord_min.append(coord_min), self.room_coord_max.append(coord_max)
            num_point_all.append(labels.size)

        labelweights = labelweights.astype(np.float32)
        labelweights = labelweights / np.sum(labelweights)  # 各类别点 占 总点数的比例
        # 最大值 / labelweights，作用：将类别数量出现最少的，赋予更多的权重
        # 开3次方：为了使得权重变平，使得它们不易变化
        self.labelweights = np.power(np.max(labelweights) / labelweights, 1 / 3.0)

        sample_prob = num_point_all / np.sum(num_point_all)  # 每个room的点云数 占 总点云数 的比例
        num_iter = int(sample_rate * np.sum(
            num_point_all) / num_point)  # sample_rate * 所有room的总点数 / 采样点数。总共需要迭代 num_iter 次，才能把所有room采样完，采样完所有的点，一个不留
        room_idxs = []
        for index in range(len(rooms_split)):
            # sample_prob[index]：对应room的点云数占总点云数的比例；num_iter：总迭代次数
            room_idxs.extend([index] * int(
                round(sample_prob[index] * num_iter)))  # sample_prob[index] * num_iter：采样第index个room，需要的次数
        self.room_idxs = np.array(room_idxs)
        print("Totally {} samples in {} set.".format(len(self.room_idxs), split))

    def __getitem__(self, index):
        #对每个room，即对每个小场景
        room_idx = self.room_idxs[index]
        points = self.room_points[room_idx]  # N × 6
        labels = self.room_labels[room_idx]  # N × 1
        N = points.shape[0]  # 点的数量

        while (True):
            center = points[np.random.choice(N), :3]  # 随机指定一个点作为block中心
            # 1m × 1m 范围
            block_min = center - [self.block_size / 2.0, self.block_size / 2.0, 0]
            block_max = center + [self.block_size / 2.0, self.block_size / 2.0, 0]
            '''
                np.where(condition, a, b)：满足condition，填充a，否则填充b
                    若没写a,b，只有np.where(condition)，则返回：(array1, array2)，array1满足条件的行，array2：满足条件的列 
            '''
            # 选定在block范围内点的索引
            point_index = np.where(
                (points[:, 0] >= block_min[0]) & (points[:, 0] <= block_max[0]) & (points[:, 1] >= block_min[1]) & (
                            points[:, 1] <= block_max[1]))[0]
            if point_index.shape[0] > 1024:
                break

        # 采样
        if point_index.shape[0] >= self.num_point:
            sample_point_index = np.random.choice(point_index, self.num_point, replace=False)
        else:
            sample_point_index = np.random.choice(point_index, self.num_point, replace=True)

        sample_points = points[sample_point_index, :]  # num_point × 6

        # 归一化
        current_points = np.zeros([self.num_point, 9])  # num_point × 9，XYZRGBX'Y'Z'，X'：X归一化后的坐标
        current_points[:, 6] = sample_points[:, 0] / self.room_coord_max[room_idx][0]
        current_points[:, 7] = sample_points[:, 1] / self.room_coord_max[room_idx][1]
        current_points[:, 8] = sample_points[:, 2] / self.room_coord_max[room_idx][2]
        sample_points[:, 0] = sample_points[:, 0] - center[0]
        sample_points[:, 1] = sample_points[:, 1] - center[1]
        sample_points[:, 3:6] = sample_points[:, 3:6] / 255
        current_points[:, 0:6] = sample_points
        current_labels = labels[sample_point_index]

        if self.transform:
            current_points, current_labels = self.transform(current_points, current_labels)
        return current_points, current_labels

    def __len__(self):
        return len(self.room_idxs)








# anno_path='mypointnet/data/Stanford3dDataset_v1.2_Aligned_Version/Area_5/office_20/Annotations'
# out_filename='mypointnet\\data/s3dis/alter_s3dis_my/Area_5_office_20.txt'
# points_list = []
# anno_files = [anno_path + "/" + i for i in os.listdir(anno_path) if
#               i.endswith(".txt")]  # 把 Annotations 文件夹下，以.txt结尾的文件取出
#
# for file in anno_files:
#     # print(file)    # ./Pointnet_Pointnet2_pytorch-master/data/s3dis/Stanford3dDataset_v1.2_Aligned_Version/Area_1/conferenceRoom_1/Annotations/beam_1.txt
#     cls = os.path.basename(file).split("_")[0]  # beam
#     if cls == "stairs":  # 有些 Annotations 文件夹下，有 stairs 类别，例如：Area_1/hallway_8/Annotations
#         cls = "clutter"
#
#     points = np.loadtxt(file, encoding="utf8")  # 加载点云数据（XYZRGB）
#     labels = np.ones([points.shape[0], 1]) * classes2label[cls]  # L：label
#     points_list.append(
#         np.concatenate([points, labels], 1))  # np.concatenate((a1, a2, ...), axis)。axis：0 将a1与a2行连接；1 将a1与a2列连接
#
# data_label = np.concatenate(points_list, 0)  # 将 points_list 中的数据，全部进行 行连接
#
# xyz_min = np.min(data_label[:, 0:3], axis=0)  # 为什么这样？在该方法定义处，有解释
# data_label[:, 0:3] = data_label[:, 0:3] - xyz_min
#
# # 保存data_label   （PS：在这我个人比较喜欢使用 .txt格式保存，因为 .npy格式没有使用过）
# with open(out_filename, "w") as f:
#      for i in data_label:  # 遍历 data_label 每行
#         f.write("%f %f %f %d %d %d %d\n" % (i[0], i[1], i[2], i[3], i[4], i[5], i[6]))



# file_path = 'mypointnet/data/Stanford3dDataset_v1.2_Aligned_Version/Area_5/hallway_6/Annotations/ceiling_1.txt'  # 替换为实际文件路径
# line_number = 180389  # 出错的行号
#
# with open(file_path, 'r', encoding='utf8') as file:
#     # 遍历文件并打印特定行
#     for current_line_number, line in enumerate(file, start=1):
#         if current_line_number == line_number:
#             print(f"Line {line_number}: {line}")
#             break