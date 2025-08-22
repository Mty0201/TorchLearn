import numpy as np
from collections import defaultdict


def downsample_xyz_with_extra_columns(input_path, output_path, voxel_size=0.1):
    """
    处理带额外列的.xyz文件下采样
    :param input_path: 输入文件路径
    :param output_path: 输出文件路径
    :param voxel_size: 体素大小（单位：与坐标一致）
    """
    # 读取数据并跳过第一行
    with open(input_path, 'r') as f:
        header = next(f)  # 读取并跳过第一行
        data = [line.strip().split() for line in f]

    # 转换为numpy数组
    data = np.array(data, dtype=object)

    # 分离坐标和其他列
    xyz = data[:, :3].astype(float)
    extra_columns = data[:, 3:]

    # 创建体素网格字典（保留所有原始数据）
    voxel_grid = defaultdict(list)
    for i, (x, y, z) in enumerate(xyz):
        voxel_idx = tuple(np.floor([x / voxel_size, y / voxel_size, z / voxel_size]).astype(int))
        voxel_grid[voxel_idx].append(i)

    # 处理每个体素
    downsampled_data = []
    for voxel, indices in voxel_grid.items():
        # 计算体素中心坐标
        centroid = np.mean(xyz[indices], axis=0)

        # 保留其他列的众数（适用于标签类数据）
        # 如果需要取平均值，改为：np.mean(extra_columns[indices], axis=0)
        preserved_columns = []
        for col in range(extra_columns.shape[1]):
            unique, counts = np.unique(extra_columns[indices, col], return_counts=True)
            preserved_columns.append(unique[np.argmax(counts)])

        # 构造新行数据
        new_row = np.concatenate([
            centroid.astype(str),
            np.array(preserved_columns)
        ])
        downsampled_data.append(new_row)

    # 保存结果
    with open(output_path, 'w') as f:
        f.write(header)  # 保留原始头文件
        for row in downsampled_data:
            f.write(' '.join(row) + '\n')


# 使用示例
downsample_xyz_with_extra_columns(
    input_path="test/data/DEBY_LOD2_4906965/DEBY_LOD2_4906965.xyz",
    output_path="test/data/downsampled.xyz",
    voxel_size=0.1
)

import open3d as o3d


def downsample_pcd(input_path, output_path, voxel_size=0.5):
    """ 体素降采样并保存结果 """
    # 读取点云
    pcd = o3d.io.read_point_cloud(input_path)

    # 执行体素下采样
    down_pcd = pcd.voxel_down_sample(voxel_size)

    # 保存结果
    o3d.io.write_point_cloud(output_path, down_pcd)
    print(f"降采样完成！原始点数: {len(pcd.points)}, 降采样后点数: {len(down_pcd.points)}")

# 使用示例
downsample_pcd(
    input_path="test/data/downsampled_2.pcd",
    output_path="test/data/downsampled_3.pcd",
    voxel_size=0.1  # 根据需求调整体素大小
)

#再进行随机降采样。

import open3d as o3d
import numpy as np

# 读取点云文件 (PCD)
pcd = o3d.io.read_point_cloud("test/data/downsampled_2.pcd", format='pcd')

# 提取所有属性
points = np.asarray(pcd.points)
colors = np.asarray(pcd.colors) if pcd.has_colors() else None
normals = np.asarray(pcd.normals) if pcd.has_normals() else None

# 打印原始点数
print(f"原始点云点数: {len(points)}")

# 设置保留比例 (0 到 1 之间)
retain_ratio = 0.5  # 比如保留 50% 的点
num_points = len(points)
num_sampled = int(num_points * retain_ratio)

# 确保保留数量不超过总点数
if num_sampled == 0:
    raise ValueError("保留的点数为 0，采样比例太小了！请增加 retain_ratio 值。")

# 随机选择点的索引
indices = np.random.choice(num_points, num_sampled, replace=False)

# 创建新的点云对象
sampled_pcd = o3d.geometry.PointCloud()
sampled_pcd.points = o3d.utility.Vector3dVector(points[indices])

# 如果点云有颜色信息
if colors is not None:
    sampled_pcd.colors = o3d.utility.Vector3dVector(colors[indices])

# 如果点云有法向量信息
if normals is not None:
    sampled_pcd.normals = o3d.utility.Vector3dVector(normals[indices])

# 显示下采样后的点云
print(f"随机下采样后点云点数: {len(sampled_pcd.points)}")
o3d.visualization.draw_geometries([sampled_pcd], window_name="按比例随机下采样点云")

# 保存为新的 .pcd 文件
o3d.io.write_point_cloud("test/data/downsampled_3.pcd", sampled_pcd)



import open3d as o3d
import numpy as np

# 读取点云文件 (PCD)
pcd = o3d.io.read_point_cloud("test/data/downsampled_3.pcd", format='pcd')

# 提取点的坐标
points = np.asarray(pcd.points)

# 检测点云中 z 方向的最小值
min_z = np.min(points[:, 2])
print(f"点云中 z 方向的最小值: {min_z}")

# 设置滤波的高度阈值（相对最小值）
ground_threshold = min_z + 5
print(f"滤波阈值 (z > {ground_threshold})")

# 找到所有高于阈值的点
filtered_indices = np.where(points[:, 2] > ground_threshold)[0]
filtered_points = points[filtered_indices]

# 创建新的点云对象
filtered_pcd = o3d.geometry.PointCloud()
filtered_pcd.points = o3d.utility.Vector3dVector(filtered_points)

# 如果点云有颜色信息
if pcd.has_colors():
    colors = np.asarray(pcd.colors)
    filtered_pcd.colors = o3d.utility.Vector3dVector(colors[filtered_indices])

# 如果点云有法向量信息
if pcd.has_normals():
    normals = np.asarray(pcd.normals)
    filtered_pcd.normals = o3d.utility.Vector3dVector(normals[filtered_indices])

# 显示过滤后的点云
o3d.visualization.draw_geometries([filtered_pcd], window_name="过滤后的点云")

# 保存为新的 .pcd 文件
o3d.io.write_point_cloud("test/data/downsampled_4.pcd", filtered_pcd)




# =================== 去噪处理 ===================
# 使用统计性去噪法 (可以换成 radius_outlier_removal() 尝试)
filtered_pcd, ind = filtered_pcd.remove_statistical_outlier(nb_neighbors=50, std_ratio=1.0)

# =================== 投影到 XOY 平面 ===================
projected_points = np.asarray(filtered_pcd.points)
projected_points[:, 2] = 0  # 将所有 z 值设置为 0
filtered_pcd.points = o3d.utility.Vector3dVector(projected_points)

# 显示处理后的点云
o3d.visualization.draw_geometries([filtered_pcd], window_name="去噪 & 投影后的点云")

# 保存为新的 .pcd 文件
o3d.io.write_point_cloud("test/data/downsampled_6.pcd", filtered_pcd)
from sklearn.decomposition import PCA
from sklearn.linear_model import RANSACRegressor
import numpy as np


def detect_building_lines(points, distance_threshold=0.02, min_points=50, min_length=0.2):
    """
    检测点云中建筑物的主要直线（例如墙面投影形成的直线）。
    Args:
        points: 点云数据，形状为 (N, 2)，即只包含 (x, y)。
        distance_threshold: RANSAC 拟合的最大距离阈值。
        min_points: 每条直线的最小点数。
        min_length: 直线的最小长度过滤。
    Returns:
        main_lines: 检测出的主要直线参数 [(k, b), ...]。
    """
    # 主成分分析 (PCA)
    pca = PCA(n_components=2)
    pca.fit(points)

    # 提取主方向和次方向
    main_direction = pca.components_[0]
    secondary_direction = pca.components_[1]

    # 按两个方向投影点云，分离为两组
    projected_main = points @ main_direction.reshape(2, 1)
    projected_secondary = points @ secondary_direction.reshape(2, 1)

    # 分离点云
    points_main = points[projected_main[:, 0] > 0]
    points_secondary = points[projected_main[:, 0] <= 0]

    main_lines = []

    for points_subset in [points_main, points_secondary]:
        if len(points_subset) < min_points:
            continue

        remaining_points = points_subset.copy()

        while len(remaining_points) > min_points:
            # 使用 RANSAC 拟合直线
            ransac = RANSACRegressor(residual_threshold=distance_threshold)
            X = remaining_points[:, 0].reshape(-1, 1)
            y = remaining_points[:, 1]

            ransac.fit(X, y)
            inliers = ransac.inlier_mask_

            if np.sum(inliers) < min_points:
                break

            # 提取拟合直线的参数
            k = ransac.estimator_.coef_[0]
            b = ransac.estimator_.intercept_

            # 计算直线长度 (在点云的 x 范围内)
            inlier_points = remaining_points[inliers]
            x_min, x_max = np.min(inlier_points[:, 0]), np.max(inlier_points[:, 0])
            length = np.sqrt((x_max - x_min) ** 2 + (k * (x_max - x_min)) ** 2)

            if length >= min_length:  # 只保留足够长的主要直线
                main_lines.append((k, b))

            # 移除已检测的内点
            remaining_points = remaining_points[~inliers]

    return main_lines


# 读取点云文件 (PCD)
pcd = o3d.io.read_point_cloud("test/data/downsampled_6.pcd", format='pcd')

# 提取点的坐标
points = np.asarray(pcd.points)
points = np.asarray(pcd.points)[:, :2]  # 提取 x 和 y 两个维度
main_lines = detect_building_lines(points, distance_threshold=0.2, min_points=100000, min_length=10)
print(f"检测到的主要直线数：{len(main_lines)}")
print("主要直线参数：", main_lines)

import numpy as np
from sklearn.cluster import DBSCAN
from sklearn.linear_model import RANSACRegressor

def merge_similar_lines(lines, angle_threshold=5):
    """
    合并方向相近的直线
    Args:
        lines: [(k, b), ...]，斜率和截距的列表
        angle_threshold: 方向相似的角度阈值（单位：度）
    Returns:
        merged_lines: 合并后的直线列表
    """
    def angle_between(k1, k2):
        """计算两个斜率之间的夹角（角度）"""
        angle = np.arctan(abs((k1 - k2) / (1 + k1 * k2))) * 180 / np.pi
        return angle

    merged_lines = []
    used = [False] * len(lines)

    for i, (k1, b1) in enumerate(lines):
        if used[i]:
            continue

        similar_lines = [(k1, b1)]
        used[i] = True

        for j, (k2, b2) in enumerate(lines):
            if not used[j] and angle_between(k1, k2) < angle_threshold:
                similar_lines.append((k2, b2))
                used[j] = True

        # 合并相近直线（计算平均斜率和截距）
        avg_k = np.mean([line[0] for line in similar_lines])
        avg_b = np.mean([line[1] for line in similar_lines])
        merged_lines.append((avg_k, avg_b))

    return merged_lines

merged_lines = merge_similar_lines(main_lines, angle_threshold=5)
print(f"合并后的主要直线数：{len(merged_lines)}")
print("合并后的直线参数：", merged_lines)

import open3d as o3d
import numpy as np
import matplotlib.pyplot as plt


def visualize_points_and_lines(points, lines, intersection_points=None, line_length=5.0):
    """
    可视化点云、检测到的多条直线以及所有拐点（如果提供）。

    Args:
        points: 点云数据 (N, 3) 或 (N, 2)，如果是 2D，会自动加上 z=0。
        lines: 检测到的直线列表 [(k, b), ...]。
        intersection_points: 所有检测到的拐点列表 [(x, y), ...]。
        line_length: 直线的显示长度。
    """
    if points.shape[1] == 2:
        points = np.hstack((points, np.zeros((points.shape[0], 1))))  # 添加 z=0 列

    # 创建点云对象
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    pcd.paint_uniform_color([0.7, 0.7, 0.7])  # 灰色显示点云

    line_set = o3d.geometry.LineSet()
    line_points = []
    line_edges = []
    color_list = []

    # 使用 colormap 生成不同颜色
    cmap = plt.get_cmap("hsv")
    num_lines = len(lines)

    for idx, (k, b) in enumerate(lines):
        x1, x2 = -line_length, line_length
        y1, y2 = k * x1 + b, k * x2 + b
        line_points.append([x1, y1, 0])
        line_points.append([x2, y2, 0])
        line_edges.append([2 * idx, 2 * idx + 1])

        # 用不同的颜色显示不同的直线
        color = cmap(idx / num_lines)[:3]  # 提取 RGB
        color_list.append(color)

    # 添加检测到的线
    line_set.points = o3d.utility.Vector3dVector(np.array(line_points))
    line_set.lines = o3d.utility.Vector2iVector(np.array(line_edges))
    line_set.colors = o3d.utility.Vector3dVector(np.array(color_list))

    # 创建可视化列表
    geometries = [pcd, line_set]

    # 如果提供了多个拐点，添加小球体表示
    if intersection_points is not None:
        for point in intersection_points:
            sphere = o3d.geometry.TriangleMesh.create_sphere(radius=0.05)
            sphere.translate([point[0], point[1], 0])
            sphere.paint_uniform_color([0, 1, 0])  # 绿色显示拐点
            geometries.append(sphere)

    # 可视化
    o3d.visualization.draw_geometries(geometries)


visualize_points_and_lines(points, merged_lines)


def split_point_cloud_multiple_lines(points, lines):
    """
    根据多条直线将点云分割成多个区域，每条直线对应一部分点云。

    Args:
        points: 点云数据 (N, 2) 或 (N, 3)，如果是 (N, 3) 则只使用前两列 (x, y)。
        lines: 直线的参数列表 [(k1, b1), (k2, b2), ...]，每条直线一个 (k, b)。

    Returns:
        regions: 一个列表，每个元素为一个区域的点云。
    """
    if points.shape[1] == 3:  # 如果是三维点云，忽略 z 轴
        points = points[:, :2]

    regions = []

    # 遍历每条直线
    for k, b in lines:
        # 判断每个点相对于该直线的位置
        above_line = points[:, 1] > (k * points[:, 0] + b)

        # 分割出该直线对应的区域
        region_points = points[above_line]
        regions.append(region_points)

    return regions


# 分割点云
regions = split_point_cloud_multiple_lines(points, merged_lines)

# 输出每个区域的点云数量
for idx, region in enumerate(regions):
    print(f"区域 {idx + 1} 点的数量：{len(region)}")

#基于拐点的提取与分割。
# 读取点云
pcd = o3d.io.read_point_cloud("test/data/downsampled_2.pcd")
cl, _ = pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=1.5)


# 计算法线（关键参数：搜索半径）
cl.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.3, max_nn=30))

# 计算曲率（基于PCA）
def compute_curvatures(pcd):
    points = np.asarray(pcd.points)
    curvatures = []
    pcd_tree = o3d.geometry.KDTreeFlann(pcd)
    for i in range(len(points)):
        [k, idx, _] = pcd_tree.search_radius_vector_3d(points[i], 0.3)
        if k < 3:
            curvatures.append(0)
            continue
        cov_matrix = np.cov(points[idx].T)
        eigenvalues = np.linalg.eigvals(cov_matrix)
        curvatures.append(eigenvalues[2] / (eigenvalues.sum() + 1e-6))
    return np.array(curvatures)

curvatures = compute_curvatures(cl)


# 使用RANSAC检测多个平面
planes = []
remaining = cl
min_points = 1000  # 平面最小点数

while len(remaining.points) > min_points:
    plane, inliers = remaining.segment_plane(
        distance_threshold=0.05, ransac_n=3, num_iterations=1000)
    if len(inliers) < min_points:
        break
    planes.append(plane)
    remaining = remaining.select_by_index(inliers, invert=True)

# 计算平面交线
def plane_intersection(plane1, plane2):
    a1, b1, c1, d1 = plane1
    a2, b2, c2, d2 = plane2
    direction = np.cross([a1,b1,c1], [a2,b2,c2])
    if np.linalg.norm(direction) < 1e-6:
        return None  # 平行平面无交线
    # 构造直线上一点
    point = np.linalg.solve([[a1, b1, c1], [a2, b2, c2]], [-d1, -d2])
    return (point, direction)

# 提取交线附近点作为拐角候选
corner_lines = []
for i in range(len(planes)):
    for j in range(i+1, len(planes)):
        line = plane_intersection(planes[i], planes[j])
        if line is not None:
            corner_lines.append(line)

# 提取交线附近点（阈值0.1米）
def extract_near_line(pcd, line, distance_threshold=0.1):
    points = np.asarray(pcd.points)
    line_pt, line_dir = line
    projections = np.dot(points - line_pt, line_dir)
    distances = np.linalg.norm((points - line_pt) - np.outer(projections, line_dir), axis=1)
    return pcd.select_by_index(np.where(distances < distance_threshold)[0])

# 合并所有交线附近的点
all_corners = o3d.geometry.PointCloud()
for line in corner_lines:
    all_corners += extract_near_line(cl, line)

# DBSCAN聚类拐角点
labels = np.array(all_corners.cluster_dbscan(eps=0.3, min_points=10))
clustered_corners = [all_corners.select_by_index(np.where(labels == i)[0])
                    for i in np.unique(labels) if i != -1]



