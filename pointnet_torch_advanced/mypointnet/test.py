#test文件会做一些额外的处理或者测试



#先参照S3DIS，对Scannet做类似的处理

#首先以第一个场景为


import numpy as np
import os
import numpy as np
import os

# 设置数据目录和输出目录
data_dir = r"D:\mty\pythonfolder\torchlearn\pointnet_torch\mypointnet\data\scannet\train"
output_dir = r"D:\mty\pythonfolder\torchlearn\pointnet_torch\mypointnet\data\altered_scannet\train"

# 获取目录下所有文件
file_list = os.listdir(data_dir)

# 记录所有包含 '_vert.npy' 文件的场景名
scene_names = []
for file in file_list:
    if file.endswith('_vert.npy'):
        scene_name = file.split('_vert.npy')[0]  # 提取场景编号（scene0000_00）
        scene_names.append(scene_name)

# 遍历每个场景
for scene_name in scene_names:
    # 构建 vert 和 sem_label 文件名
    vert_file = os.path.join(data_dir, f"{scene_name}_vert.npy")
    label_file = os.path.join(data_dir, f"{scene_name}_sem_label.npy")

    # 检查是否存在对应的 label 文件
    if os.path.exists(vert_file) and os.path.exists(label_file):
        # 读取顶点数据 (XYZRGB)
        vertices = np.load(vert_file)

        # 读取标签数据 (sem_label)
        labels = np.load(label_file)

        # 将标签转换为整数类型
        labels = labels.astype(int)

        # 检查顶点数据和标签数据的数量是否一致
        if vertices.shape[0] == labels.shape[0]:
            # 将标签数据与顶点数据拼接 (XYZRGB + L)
            data_with_labels = np.concatenate((vertices, labels[:, np.newaxis]),
                                              axis=1)  # labels[:, np.newaxis] 确保标签是列向量

            # 创建输出目录（如果不存在）
            if not os.path.exists(output_dir):
                os.makedirs(output_dir)

            # 保存处理后的数据到新路径（保存为 .txt 格式）
            output_file = os.path.join(output_dir, f"{scene_name}_XYZRGBL.txt")
            np.savetxt(output_file, data_with_labels, fmt='%.6f %.6f %.6f %d %d %d %d', delimiter=' ', comments='')

            print(f"Processed {scene_name} and saved to {output_file}")
        else:
            print(f"Warning: Mismatch in number of vertices and labels for {scene_name}. Skipping.")
    else:
        print(f"Warning: Missing vert or label file for {scene_name}. Skipping.")

import numpy as np
import os

# 设置数据目录和输出目录
data_dir = r"D:\mty\pythonfolder\torchlearn\pointnet_torch\mypointnet\data\altered_scannet\train"
output_dir = r"D:\mty\pythonfolder\torchlearn\pointnet_torch\mypointnet\data\altered_scannet\train"

file_list = os.listdir(data_dir)
# 遍历所有的文件
for file_name in file_list:
    if file_name.endswith('_XYZRGBL.txt'):
        # 构建文件路径
        file_path = os.path.join(data_dir, file_name)

        # 读取数据 (XYZRGBL)
        data = np.loadtxt(file_path)

        # 数据列：[X, Y, Z, R, G, B, L]
        vertices = data[:, :6]  # 取前三列 (X, Y, Z, R, G, B)
        labels = data[:, 6].astype(int)  # 取最后一列 (L) 并转换为整数类型

        # 获取场景名（假设场景名是文件名的一部分，去掉后缀）
        scene_name = file_name.split('_')[0]

        # 为每个场景创建文件夹（如果不存在）
        scene_folder = os.path.join(output_dir, scene_name)
        if not os.path.exists(scene_folder):
            os.makedirs(scene_folder)

        # 获取唯一标签
        unique_labels = np.unique(labels)

        # 对于每个唯一标签，分割数据并保存
        for label in unique_labels:
            # 获取该标签的数据
            label_data = data[labels == label]

            # 保存数据到对应标签的文件中
            output_file = os.path.join(scene_folder, f"{scene_name}_label_{label}.txt")

            # 保存数据为 .txt 文件，格式与原始数据一致
            np.savetxt(output_file, label_data, fmt='%.6f %.6f %.6f %d %d %d %d', delimiter=' ', comments='')

            print(f"Processed {file_name} for label {label}, saved to {output_file}")



#测试某个场景的分割采样结果

import numpy as np
import os


def process_and_save_scene(scene_file, output_file, num_point=4096, block_size=1.0):
    """
    对某个场景的点云数据进行加载和采样，并保存为 .txt 文件。

    参数：
    - scene_file: 场景文件路径（包含点云数据和标签的文件）。
    - output_file: 保存采样结果的文件路径。
    - num_point: 每次采样的点数。
    - block_size: 采样块的边长（默认1m×1m）。

    返回：
    - None
    """
    # 加载场景数据 (假设是 XYZRGBL 格式的 txt 文件)
    data = np.loadtxt(scene_file)
    points = data[:, :6]  # 提取 XYZRGB (N × 6)
    labels = data[:, 6].astype(int)  # 提取 L (N × 1)

    N = points.shape[0]  # 点的总数
    num_blocks = int(np.ceil(N / num_point))  # 计算所需分块数

    # 保存分块
    for block_idx in range(num_blocks):
        while True:
            center = points[np.random.choice(N), :3]  # 随机选择一个点作为块中心
            block_min = center - [block_size / 2.0, block_size / 2.0, 0]
            block_max = center + [block_size / 2.0, block_size / 2.0, 0]

            # 找到块范围内的点索引
            point_index = np.where(
                (points[:, 0] >= block_min[0]) & (points[:, 0] <= block_max[0]) &
                (points[:, 1] >= block_min[1]) & (points[:, 1] <= block_max[1])
            )[0]

            # 如果块内点数大于 num_point，则跳出循环
            if point_index.shape[0] > 1024:
                break

        # 对块内点进行采样
        if point_index.shape[0] >= num_point:
            sample_point_index = np.random.choice(point_index, num_point, replace=False)
        else:
            sample_point_index = np.random.choice(point_index, num_point, replace=True)

        # 获取采样后的点云数据 (num_point × 6)
        sample_points = points[sample_point_index, :]
        sample_labels = labels[sample_point_index].reshape(-1, 1)  # 转为列向量

        # 将 XYZRGB 和标签拼接为 (num_point × 7)
        sample_data = np.hstack((sample_points, sample_labels))

        # 创建输出路径
        block_file = os.path.join(output_dir, f"{os.path.basename(scene_file).split('.')[0]}_block_{block_idx + 1}.txt")

        # 保存到 .txt 文件
        np.savetxt(block_file, sample_data, fmt="%.6f %.6f %.6f %d %d %d %d", delimiter=" ", comments="")

        print(f"块 {block_idx + 1}/{num_blocks} 保存到：{block_file}")


# 示例用法
scene_file = r"D:\mty\pythonfolder\torchlearn\pointnet_torch\mypointnet\data\altered_scannet\train\scene0000_00_XYZRGBL.txt"
output_file = r"D:\mty\pythonfolder\torchlearn\pointnet_torch\mypointnet\data\testdata\scene0000_00_sampled.txt"

# 创建输出文件夹（如果不存在）
os.makedirs(os.path.dirname(output_file), exist_ok=True)

# 处理并保存
process_and_save_scene(scene_file, output_file)







#提供一个小型的网络测试脚本，即为用mnist数据集训练一个简单且小型的分类网络架构。来验证我的编译环境有效

import torch

import torch
import numpy as np
from matplotlib import pyplot as plt
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision import datasets
import torch.nn.functional as F

"""
卷积运算 使用mnist数据集，和10-4，11类似的，只是这里：1.输出训练轮的acc 2.模型上使用torch.nn.Sequential
"""
# Super parameter ------------------------------------------------------------------------------------
batch_size = 64
learning_rate = 0.01
momentum = 0.5
EPOCH = 10

# Prepare dataset ------------------------------------------------------------------------------------
transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])
# softmax归一化指数函数(https://blog.csdn.net/lz_peter/article/details/84574716),其中0.1307是mean均值和0.3081是std标准差

train_dataset = datasets.MNIST(root='./data/mnist', train=True, transform=transform)  # 本地没有就加上download=True
test_dataset = datasets.MNIST(root='./data/mnist', train=False, transform=transform)  # train=True训练集，=False测试集
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

fig = plt.figure()
for i in range(12):
    plt.subplot(3, 4, i+1)
    plt.tight_layout()
    plt.imshow(train_dataset.train_data[i], cmap='gray', interpolation='none')
    plt.title("Labels: {}".format(train_dataset.train_labels[i]))
    plt.xticks([])
    plt.yticks([])
plt.show()


# 训练集乱序，测试集有序
# Design model using class ------------------------------------------------------------------------------
class Net(torch.nn.Module):
    def __init__(self):
        super(Net, self).__init__()
        self.conv1 = torch.nn.Sequential(
            torch.nn.Conv2d(1, 10, kernel_size=5),
            torch.nn.ReLU(),
            torch.nn.MaxPool2d(kernel_size=2),
        )
        self.conv2 = torch.nn.Sequential(
            torch.nn.Conv2d(10, 20, kernel_size=5),
            torch.nn.ReLU(),
            torch.nn.MaxPool2d(kernel_size=2),
        )
        self.fc = torch.nn.Sequential(
            torch.nn.Linear(320, 50),
            torch.nn.Linear(50, 10),
        )

    def forward(self, x):
        batch_size = x.size(0)
        x = self.conv1(x)  # 一层卷积层,一层池化层,一层激活层(图是先卷积后激活再池化，差别不大)
        x = self.conv2(x)  # 再来一次
        x = x.view(batch_size, -1)  # flatten 变成全连接网络需要的输入 (batch, 20,4,4) ==> (batch,320), -1 此处自动算出的是320
        x = self.fc(x)
        return x  # 最后输出的是维度为10的，也就是（对应数学符号的0~9）


model = Net()


# Construct loss and optimizer ------------------------------------------------------------------------------
criterion = torch.nn.CrossEntropyLoss()  # 交叉熵损失
optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate, momentum=momentum)  # lr学习率，momentum冲量


# Train and Test CLASS --------------------------------------------------------------------------------------
# 把单独的一轮一环封装在函数类里
def train(epoch):
    running_loss = 0.0  # 这整个epoch的loss清零
    running_total = 0
    running_correct = 0
    for batch_idx, data in enumerate(train_loader, 0):
        inputs, target = data
        optimizer.zero_grad()

        # forward + backward + update
        outputs = model(inputs)
        loss = criterion(outputs, target)

        loss.backward()
        optimizer.step()

        # 把运行中的loss累加起来，为了下面300次一除
        running_loss += loss.item()
        # 把运行中的准确率acc算出来
        _, predicted = torch.max(outputs.data, dim=1)
        running_total += inputs.shape[0]
        running_correct += (predicted == target).sum().item()

        if batch_idx % 300 == 299:  # 不想要每一次都出loss，浪费时间，选择每300次出一个平均损失,和准确率
            print('[%d, %5d]: loss: %.3f , acc: %.2f %%'
                  % (epoch + 1, batch_idx + 1, running_loss / 300, 100 * running_correct / running_total))
            running_loss = 0.0  # 这小批300的loss清零
            running_total = 0
            running_correct = 0  # 这小批300的acc清零

        # torch.save(model.state_dict(), './model_Mnist.pth')
        # torch.save(optimizer.state_dict(), './optimizer_Mnist.pth')


def test():
    correct = 0
    total = 0
    with torch.no_grad():  # 测试集不用算梯度
        for data in test_loader:
            images, labels = data
            outputs = model(images)
            _, predicted = torch.max(outputs.data, dim=1)  # dim = 1 列是第0个维度，行是第1个维度，沿着行(第1个维度)去找1.最大值和2.最大值的下标
            total += labels.size(0)  # 张量之间的比较运算
            correct += (predicted == labels).sum().item()
    acc = correct / total
    print('[%d / %d]: Accuracy on test set: %.1f %% ' % (epoch+1, EPOCH, 100 * acc))  # 求测试的准确率，正确数/总数
    return acc


# Start train and Test --------------------------------------------------------------------------------------
if __name__ == '__main__':
    acc_list_test = []
    for epoch in range(EPOCH):
        train(epoch)
        # if epoch % 10 == 9:  #每训练10轮 测试1次
        acc_test = test()
        acc_list_test.append(acc_test)

    plt.plot(acc_list_test)
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy On TestSet')
    plt.show()






#现在试试FPS算法的分类效果，到时候再看看分层次采样是怎么做到的。










