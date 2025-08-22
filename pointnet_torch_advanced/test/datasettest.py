#关于数据集的各种测试

import numpy as np
import random
import open3d as o3d
import matplotlib.pyplot as plt


# 加载单个房间的点云数据
def load_room_data(file_path):
    room_data = np.loadtxt(file_path)  # xyzrgb, N*7
    points, labels = room_data[:, 0:6], room_data[:, 6]  # xyzrgb, N*6; l, N
    return points, labels


# 点云切割与采样
def sample_points(points, labels, num_point=4096, block_size=1.0):
    N_points = points.shape[0]

    # 随机选择一个点作为中心点
    center = points[np.random.choice(N_points)][:3]
    block_min = center - [block_size / 2.0, block_size / 2.0, 0]
    block_max = center + [block_size / 2.0, block_size / 2.0, 0]

    # 选择块内的点
    point_idxs = np.where((points[:, 0] >= block_min[0]) & (points[:, 0] <= block_max[0]) &
                          (points[:, 1] >= block_min[1]) & (points[:, 1] <= block_max[1]))[0]

    # 确保我们至少选择了 `num_point` 个点
    if point_idxs.size >= num_point:
        selected_point_idxs = np.random.choice(point_idxs, num_point, replace=False)
    else:
        selected_point_idxs = np.random.choice(point_idxs, num_point, replace=True)

    # 选择相应的点和标签
    selected_points = points[selected_point_idxs, :]
    selected_labels = labels[selected_point_idxs]

    return selected_points, selected_labels


# 可视化
def visualize_point_cloud(points, labels):
    # 使用 Open3D 可视化
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points[:, :3])  # xyz部分作为点云

    # 根据标签为每个点着色
    colors = plt.get_cmap("tab10")(labels / 13.0)[:, :3]  # 假设有13类标签
    pcd.colors = o3d.utility.Vector3dVector(colors)

    # 可视化
    o3d.visualization.draw_geometries([pcd])


# 示例：对单个房间数据进行处理
room_path = 'mypointnet/data/alter_s3dis_my/Area_1_conferenceRoom_1.txt'  # 替换成你房间的路径
points, labels = load_room_data(room_path)

# 对点云进行切割和采样
sampled_points, sampled_labels = sample_points(points, labels, num_point=4096, block_size=1.0)

# 可视化
visualize_point_cloud(sampled_points, sampled_labels)

import os
import numpy as np


# 保存点云数据到文件
def save_point_cloud_as_txt(points, labels, save_path):
    # 合并点云数据和标签
    points_with_labels = np.hstack((points, labels[:, np.newaxis]))

    # 创建文件夹，如果不存在的话
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    # 保存为 .txt 文件
    np.savetxt(save_path, points_with_labels, fmt='%.6f', delimiter=' ')


# 保存处理后的点云
save_dir = 'test/data'  # 数据保存路径
save_file = os.path.join(save_dir, 'sampled_points_room_1.txt')  # 文件名

save_point_cloud_as_txt(sampled_points, sampled_labels, save_file)
print(f"点云已保存到: {save_file}")

