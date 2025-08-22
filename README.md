# 点云深度神经网络学习项目

## 项目简介

本项目是一个点云深度神经网络的学习和研究项目，包含了自己构建的模型项目和其它现有成熟模型项目，旨在深入理解和掌握点云处理的深度学习技术。

## 项目结构

### 🔬 自研模型
- **Mynet_pytorch/** - 自己构建的点云神经网络模型

### 📚 经典模型实现
- **Pointnet_Pointnet2_pytorch/** - PointNet 和 PointNet++ 的 PyTorch 实现
- **pointnet_torch_advanced/** - PointNet++ 的改进版本（轻量化实现）
- **RandLA-Net-pytorch/** - RandLA-Net 大规模点云语义分割模型

### 📊 数据集
- **data/** - 包含多种点云数据集
  - MNIST 手写数字识别数据集
  - ShapeNet 部件分割数据集
  - ScanNet 室内场景语义分割数据集
  - Stanford 3D 数据集

## 功能特性

- ✅ **多种网络架构**：涵盖分类、分割、检测等任务
- ✅ **完整训练流程**：从数据预处理到模型评估
- ✅ **可视化工具**：点云可视化和结果分析
- ✅ **基准测试**：标准数据集上的性能评估

## 快速开始

### 环境要求
```bash
Python 3.7+
PyTorch 1.7+
NumPy
Open3D (可视化)
```

### 安装依赖
```bash
pip install torch torchvision
pip install numpy matplotlib
pip install open3d  # 用于点云可视化
```

### 运行示例
```bash
# PointNet 分类
cd Pointnet_Pointnet2_pytorch
python train_classification.py

# PointNet++ 语义分割
python train_semseg.py

# RandLA-Net 大规模点云分割
cd RandLA-Net-pytorch
python main.py
```

## 项目历史

### 2025/2/8 - pointnet_torch_advanced
- 创建轻量化 PointNet++ 项目
- 解决原有 PointNet 项目过大导致的索引加载复杂和解释器宕机问题
- 实现 PointNet++ 的改进版本，提升性能和稳定性

## 学习目标

1. **理解点云特性**：掌握点云数据的特点和处理方法
2. **网络架构设计**：学习经典点云神经网络的设计思路
3. **算法优化**：研究提升点云处理效率和精度的方法
4. **实际应用**：将理论知识应用到具体的点云处理任务中

## 贡献指南

欢迎提交 Issue 和 Pull Request！

## 许可证

本项目仅用于学习和研究目的。
