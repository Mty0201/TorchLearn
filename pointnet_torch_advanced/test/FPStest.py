import numpy as np
import open3d as o3d
import torch
import matplotlib as plt

# 设置文件路径
file_path = 'E:/rubishcanforstudy/pythonProjectFolder/torchlearn/pointnet_torch_advanced/test/data/sampled_points_room_1.txt'

# 读取数据
data = np.loadtxt(file_path)

# 打印数据的前几行，查看格式
#print(data[:10])  # 查看前10行数据
# 如果需要将数据可视化，可以使用 Matplotlib 或 Open3D 来进行展示

# 假设前3列是坐标 (x, y, z)，并且 RGB 信息分别是 4, 5, 6 列
points = data[:, :3]
rgb = data[:, 3:6] / 255.0  # RGB 信息归一化到 [0, 1] 范围

# 转换为 open3d 点云格式
pcd = o3d.geometry.PointCloud()
pcd.points = o3d.utility.Vector3dVector(points)
pcd.colors = o3d.utility.Vector3dVector(rgb)

# 可视化点云
o3d.visualization.draw_geometries([pcd])


# farthest_point_sample 和 query_ball_point 函数的定义


#FPS算法，在整个场景中，采样出最能代表场景的点云。最大程度保留特征
def farthest_point_sample(xyz, npoint):
    """
    Input:
        xyz: pointcloud data, [B, N, 3]
        npoint: number of samples
    Return:
        centroids: sampled pointcloud index, [B, npoint]
    """
    device = xyz.device
    B, N, C = xyz.shape
    centroids = torch.zeros(B, npoint, dtype=torch.long).to(device)
    distance = torch.ones(B, N).to(device) * 1e10
    farthest = torch.randint(0, N, (B,), dtype=torch.long).to(device)
    batch_indices = torch.arange(B, dtype=torch.long).to(device)
    for i in range(npoint):
        centroids[:, i] = farthest
        centroid = xyz[batch_indices, farthest, :].view(B, 1, 3)
        dist = torch.sum((xyz - centroid) ** 2, -1)
        mask = dist < distance
        distance[mask] = dist[mask]
        farthest = torch.max(distance, -1)[1]
    return centroids

#按照范围，选定每个点附近邻域点
def query_ball_point(radius, nsample, xyz, new_xyz):
    """
    Query points in a local ball region.

    Input:
        radius: local region radius
        nsample: max sample number in local region
        xyz: all points, [B, N, 3]
        new_xyz: query points, [B, S, 3]
    Return:
        group_idx: grouped points index, [B, S, nsample]
    """
    device = xyz.device
    B, N, C = xyz.shape
    _, S, _ = new_xyz.shape
    group_idx = torch.arange(N, dtype=torch.long).to(device).view(1, 1, N).repeat([B, S, 1])
    sqrdists = square_distance(new_xyz, xyz)
    group_idx[sqrdists > radius ** 2] = N
    group_idx = group_idx.sort(dim=-1)[0][:, :, :nsample]
    group_first = group_idx[:, :, 0].view(B, S, 1).repeat([1, 1, nsample])
    mask = group_idx == N
    group_idx[mask] = group_first[mask]
    return group_idx


def square_distance(src, dst):
    """
    Calculate Euclid distance between each two points.
    """
    B, N, _ = src.shape
    _, M, _ = dst.shape
    dist = -2 * torch.matmul(src, dst.permute(0, 2, 1))
    dist += torch.sum(src ** 2, -1).view(B, N, 1)
    dist += torch.sum(dst ** 2, -1).view(B, 1, M)
    return dist


# 将数据转换为 torch 张量
xyz_tensor = torch.tensor(points, dtype=torch.float32).unsqueeze(0)  # 添加 batch 维度
npoint = 1024  # 采样点数量

# 使用 farthest_point_sample 进行采样
sampled_idx = farthest_point_sample(xyz_tensor, npoint)
sampled_points = points[sampled_idx[0].cpu().numpy()]  # 获取采样后的点云

# 可视化采样后的点
sampled_pcd = o3d.geometry.PointCloud()
sampled_pcd.points = o3d.utility.Vector3dVector(sampled_points)
red = np.zeros((data.shape[0], 3))  # 创建一个和点数相同的颜色数组
red[:, 0] = 1  # 设置每个点的红色通道为 1
sampled_pcd.colors = o3d.utility.Vector3dVector(red[sampled_idx[0].cpu().numpy()])  # 使用相同的 RGB 信息

o3d.visualization.draw_geometries([sampled_pcd])


# 查询球形区域的点
# 选择某些点作为查询点，这里我们使用 `farthest_point_sample` 得到的点作为查询点
new_xyz = torch.tensor(sampled_points, dtype=torch.float32).unsqueeze(0)  # 变成 B, S, 3 的形状
radius = 0.1  # 半径
nsample = 32  # 每个查询点的最大邻域点数

# 使用 query_ball_point 查询邻域点
group_idx = query_ball_point(radius, nsample, xyz_tensor, new_xyz)
group_idx = group_idx[0].cpu().numpy()  # [S, nsample]

# 创建一个集合来存储需要显示的点的索引
display_idx = set(sampled_idx[0].cpu().numpy())

# 将每个采样点的邻域点索引添加到集合中
for indices in group_idx:
    display_idx.update(indices)

# 将集合转换为列表并排序
display_idx = list(display_idx)
display_idx=sorted(display_idx)
#print(display_idx[1000])
# 提取需要显示的点的坐标和颜色
display_points = points[display_idx]
display_colors = rgb[display_idx]

# 将采样点设置为红色
for i, idx in enumerate(display_idx):
    if idx in sampled_idx:
        display_colors[i] = [1, 0, 0]  # 红色

# 创建新的点云用于可视化
display_pcd = o3d.geometry.PointCloud()
display_pcd.points = o3d.utility.Vector3dVector(display_points)
display_pcd.colors = o3d.utility.Vector3dVector(display_colors)

# 可视化点云
o3d.visualization.draw_geometries([display_pcd])




"""
以上是关于FPS算法和球邻域查询的测试，进一步的，pointnet++项目将这两步打包，就实现了采样与分组算法：sample_and_group（）
于是下面测试一下这个函数的作用。
"""

"""
首先一样的，打开一个场景
"""

import numpy as np
import open3d as o3d
import torch
import matplotlib as plt

# 设置文件路径
file_path = 'E:/rubishcanforstudy/pythonProjectFolder/torchlearn/pointnet_torch_advanced/test/data/sampled_points_room_1.txt'

# 读取数据
data = np.loadtxt(file_path)

# 假设前3列是坐标 (x, y, z)，并且 RGB 信息分别是 4, 5, 6 列
points = data[:, :3]
rgb = data[:, 3:6] / 255.0  # RGB 信息归一化到 [0, 1] 范围

# 转换为 open3d 点云格式
pcd = o3d.geometry.PointCloud()
pcd.points = o3d.utility.Vector3dVector(points)
pcd.colors = o3d.utility.Vector3dVector(rgb)

# 可视化点云
o3d.visualization.draw_geometries([pcd])


# 读取数据
data = np.loadtxt(file_path)

# 假设前3列是坐标 (x, y, z)，标签在第七列
points = data[:, :3]
labels = data[:, 6].astype(int)  # 获取标签信息，转换为整数

from matplotlib import cm
# 创建一个颜色映射
unique_labels = np.unique(labels)
colors = cm.get_cmap("tab20")(labels / unique_labels.max())[:, :3]  # 使用 'tab20' 调色板并归一化标签

# 转换为 open3d 点云格式
pcd = o3d.geometry.PointCloud()
pcd.points = o3d.utility.Vector3dVector(points)
pcd.colors = o3d.utility.Vector3dVector(colors)

# 可视化点云
o3d.visualization.draw_geometries([pcd])



"""
然后，载入函数
"""

#计算了源点集 (src) 和目标点集 (dst) 之间的平方欧几里得距离
def square_distance(src, dst):
    """
    Calculate Euclid distance between each two points.

    src^T * dst = xn * xm + yn * ym + zn * zm；
    sum(src^2, dim=-1) = xn*xn + yn*yn + zn*zn;
    sum(dst^2, dim=-1) = xm*xm + ym*ym + zm*zm;
    dist = (xn - xm)^2 + (yn - ym)^2 + (zn - zm)^2
         = sum(src**2,dim=-1)+sum(dst**2,dim=-1)-2*src^T*dst

    Input:
        src: source points, [B, N, C]
        dst: target points, [B, M, C]
    Output:
        dist: per-point square distance, [B, N, M]
    """
    B, N, _ = src.shape
    _, M, _ = dst.shape
    dist = -2 * torch.matmul(src, dst.permute(0, 2, 1))
    dist += torch.sum(src ** 2, -1).view(B, N, 1)
    dist += torch.sum(dst ** 2, -1).view(B, 1, M)
    return dist

#用于从输入的点云数据points中根据给定的索引提取特定的点，最后返回查询得到的点集。
def index_points(points, idx):
    """

    Input:
        points: input points data, [B, N, C]
        idx: sample index data, [B, S]
    Return:
        new_points:, indexed points data, [B, S, C]
    """
    device = points.device
    B = points.shape[0]
    view_shape = list(idx.shape)
    view_shape[1:] = [1] * (len(view_shape) - 1)
    repeat_shape = list(idx.shape)
    repeat_shape[0] = 1
    batch_indices = torch.arange(B, dtype=torch.long).to(device).view(view_shape).repeat(repeat_shape)
    new_points = points[batch_indices, idx, :]
    return new_points

#FPS算法，给定查采样点数npoints，算法会尽可能均匀且有代表性的去进行采样工作，这样得到的点可以视为对应小区域的中心，也就是说，采样点近似代表着这个点云的“骨架”
#最后，算法会给出采样点集。
def farthest_point_sample(xyz, npoint):
    """
    Input:
        xyz: pointcloud data, [B, N, 3]
        npoint: number of samples
    Return:
        centroids: sampled pointcloud index, [B, npoint]
    """
    device = xyz.device
    B, N, C = xyz.shape
    centroids = torch.zeros(B, npoint, dtype=torch.long).to(device)
    distance = torch.ones(B, N).to(device) * 1e10
    farthest = torch.randint(0, N, (B,), dtype=torch.long).to(device)
    batch_indices = torch.arange(B, dtype=torch.long).to(device)
    for i in range(npoint):
        centroids[:, i] = farthest
        centroid = xyz[batch_indices, farthest, :].view(B, 1, 3)
        dist = torch.sum((xyz - centroid) ** 2, -1)
        mask = dist < distance
        distance[mask] = dist[mask]
        farthest = torch.max(distance, -1)[1]
    return centroids

def query_ball_point(radius, nsample, xyz, new_xyz):
    """
    球查询算法：

    Input:
        radius: local region radius                     局部邻域半径
        nsample: max sample number in local region      每个局部邻域的最大采样点
        xyz: all points, [B, N, 3]                      整个场景的点，格式为[B,N,3]
        new_xyz: query points, [B, S, 3]                邻域中心点，这里应该就是FPS的采样点
    Return:
        group_idx: grouped points index, [B, S, nsample] 分类索引，也就是每个FPS采样点对应邻域的索引
    """
    device = xyz.device
    B, N, C = xyz.shape
    _, S, _ = new_xyz.shape
    group_idx = torch.arange(N, dtype=torch.long).to(device).view(1, 1, N).repeat([B, S, 1])
    sqrdists = square_distance(new_xyz, xyz)
    group_idx[sqrdists > radius ** 2] = N
    group_idx = group_idx.sort(dim=-1)[0][:, :, :nsample]
    group_first = group_idx[:, :, 0].view(B, S, 1).repeat([1, 1, nsample])
    mask = group_idx == N
    group_idx[mask] = group_first[mask]
    return group_idx

def sample_and_group(npoint, radius, nsample, xyz, points, returnfps=False):
    """
    重头戏：采样和分组
    Input:
        npoint:    和之前的一样，是采样点数，FPS算法用
        radius:    邻域半径，求查询只在半径范围内进行采样
        nsample:    邻域点数，球查询每个邻域的点数
        xyz: input points position data, [B, N, 3]    输入点云的坐标信息
        points: input points data, [B, N, D]          输入点云的所有信息
    Return:
        new_xyz: sampled points position data, [B, npoint, nsample, 3]   所有FPS采样点与对应邻域的坐标信息
        new_points: sampled points data, [B, npoint, nsample, 3+D]       所有采样点及邻域的全部信息
    """
    B, N, C = xyz.shape
    S = npoint
    fps_idx = farthest_point_sample(xyz, npoint) # [B, npoint, C]
    new_xyz = index_points(xyz, fps_idx)
    idx = query_ball_point(radius, nsample, xyz, new_xyz)
    grouped_xyz = index_points(xyz, idx) # [B, npoint, nsample, C]
    grouped_xyz_norm = grouped_xyz - new_xyz.view(B, S, 1, C)

    if points is not None:
        grouped_points = index_points(points, idx)
        new_points = torch.cat([grouped_xyz, grouped_points], dim=-1) # [B, npoint, nsample, C+D]
    else:
        new_points = grouped_xyz_norm
    if returnfps:
        return new_xyz, new_points, grouped_xyz, fps_idx
    else:
        return new_xyz, new_points


def sample_and_group_all(xyz, points):
    """
    该函数实际上不进行任何采样，
    它只是将输入点云的所有点作为一个大组，返回第一个（通常是参考点）采样点的坐标（new_xyz）以及所有点的坐标和特征（new_points）。
    这个操作对所有点进行一个“全局分组”，相当于将整个点云的一切都包括在内。
    Input:
        xyz: input points position data, [B, N, 3]
        points: input points data, [B, N, D]
    Return:
        new_xyz: sampled points position data, [B, 1, 3]
        new_points: sampled points data, [B, 1, N, 3+D]
    """
    device = xyz.device
    B, N, C = xyz.shape
    new_xyz = torch.zeros(B, 1, C).to(device)
    grouped_xyz = xyz.view(B, 1, N, C)
    if points is not None:
        new_points = torch.cat([grouped_xyz, points.view(B, 1, N, -1)], dim=-1)
    else:
        new_points = grouped_xyz
    return new_xyz, new_points

# 将数据转换为 torch 张量
xyz_tensor = torch.tensor(points, dtype=torch.float32).unsqueeze(0)  # 添加 batch 维度
points_tensor = torch.tensor(data, dtype=torch.float32).unsqueeze(0)  # 添加 batch 维度

# 参数设置
npoint=1024
radius=0.1
nsample=32
xyz=xyz_tensor
points=points_tensor
returnfps=False

B, N, C = xyz.shape
S = npoint
fps_idx = farthest_point_sample(xyz, npoint)  # [B, npoint, C]
new_xyz = index_points(xyz, fps_idx)
idx = query_ball_point(radius, nsample, xyz, new_xyz)
grouped_xyz = index_points(xyz, idx)  # [B, npoint, nsample, C]
grouped_xyz_norm = grouped_xyz - new_xyz.view(B, S, 1, C)

# 将结果从 GPU 移动到 CPU
fps_idx = fps_idx.cpu()  # 如果fps_idx在GPU上，转到CPU
new_xyz = new_xyz.cpu()  # 如果new_xyz在GPU上，转到CPU
idx = idx.cpu()  # 如果idx在GPU上，转到CPU
grouped_xyz = grouped_xyz.cpu()  # 如果grouped_xyz在GPU上，转到CPU
grouped_xyz_norm = grouped_xyz_norm.cpu()  # 如果grouped_xyz_norm在GPU上，转到CPU

if points is not None:
    grouped_points = index_points(points, idx)
    new_points = torch.cat([grouped_xyz, grouped_points], dim=-1)  # [B, npoint, nsample, C+D]
    grouped_points = grouped_points.cpu()  # 如果grouped_points在GPU上，转到CPU
    new_points = new_points.cpu()  # 如果new_points在GPU上，转到CPU
else:
    new_points = grouped_xyz_norm

fps_points = points[fps_idx.numpy()]  # 获取 FPS 采样点的坐标
# 使用 Open3D 可视化时，确保点云数据是 CPU 上的
fps_points_cpu = fps_points.cpu().numpy()  # 如果 fps_points 在 GPU 上，转到 CPU 并转换为 numpy 数组
points_cpu = points.cpu().numpy()  # 同样，points 也要转到 CPU

# 之后可以使用 open3d 进行可视化
pcd = o3d.geometry.PointCloud()
pcd.points = o3d.utility.Vector3dVector(points_cpu)
pcd.colors = o3d.utility.Vector3dVector(colors)

fps_pcd = o3d.geometry.PointCloud()
fps_pcd.points = o3d.utility.Vector3dVector(fps_points_cpu)
fps_pcd.colors = o3d.utility.Vector3dVector(np.ones((len(fps_points_cpu), 3)))  # 红色

# 可视化
o3d.visualization.draw_geometries([pcd, fps_pcd])




# 将 FPS 采样点提取出来
fps_points = points[fps_idx[0].numpy()]  # 获取 FPS 采样点的坐标

# 创建Open3D点云对象
pcd = o3d.geometry.PointCloud()
pcd.points = o3d.utility.Vector3dVector(points)
pcd.colors = o3d.utility.Vector3dVector(colors)

# 可视化：首先将原点云（分组采样后）显示为原始颜色
vis = o3d.visualization.Visualizer()
vis.create_window()

# 显示原始点云
vis.add_geometry(pcd)

# 将 FPS 采样的点显示为红色
fps_pcd = o3d.geometry.PointCloud()
fps_pcd.points = o3d.utility.Vector3dVector(fps_points)
fps_pcd.colors = o3d.utility.Vector3dVector(np.ones((len(fps_points), 3)))  # 红色

vis.add_geometry(fps_pcd)

# 开始可视化
vis.run()
vis.destroy_window()















# 使用 sample_and_group 函数进行采样和邻域点查询
new_xyz, new_points = sample_and_group(npoint, radius, nsample, xyz_tensor, points_tensor)


# 提取采样点坐标 (new_xyz) 和邻域点特征 (new_points)
sampled_xyz = new_xyz[0].cpu().numpy()  # [1024, 3]
sampled_points = new_points[0].cpu().numpy()  # [1024, 32, 9]

# 采样点的坐标
sampled_points_xyz = sampled_points[:, :, :3].reshape(-1, 3)  # [1024 * 32, 3]：邻域点的坐标

# 计算每个邻域点相对于其采样点的偏移量
sampled_points_offset = sampled_points[:, :, 3:6].reshape(-1, 3)  # [1024 * 32, 3]：相对坐标偏移量


# 提取 RGB 信息（假设最后三个维度为 RGB）
rgb_info = sampled_points[:, :, 6:9] / 255.0  # 归一化到[0, 1]范围

# 展开成一个二维数组，用于 Open3D 可视化
# sampled_points是一个 [1024, 32, 9] 的tensor，所以我们取前面的 xyz 坐标信息
sampled_points_xyz = sampled_points[:, :, :3].reshape(-1, 3)  # 1024 * 32, 3，坐标信息

# RGB 信息也是一样的（展开）
rgb_info = rgb_info.reshape(-1, 3)  # 1024 * 32, 3，RGB信息

# 创建 Open3D 点云对象
pcd = o3d.geometry.PointCloud()
pcd.points = o3d.utility.Vector3dVector(sampled_points_xyz)  # 点坐标
pcd.colors = o3d.utility.Vector3dVector(rgb_info)  # 点颜色

# 处理红色采样点
red_points_xyz = sampled_xyz.reshape(-1, 3)  # 所有采样点的坐标
red_points_colors = np.ones_like(red_points_xyz) * [1.0, 0.0, 0.0]  # 将采样点显示为红色

# 创建红色采样点并与邻域点一起显示
red_pcd = o3d.geometry.PointCloud()
red_pcd.points = o3d.utility.Vector3dVector(red_points_xyz)
red_pcd.colors = o3d.utility.Vector3dVector(red_points_colors)

# 可视化采样点及邻域点
o3d.visualization.draw_geometries([pcd, red_pcd])