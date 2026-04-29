# LiDAR + Camera 融合 3D 检测增强模块

## 项目概述

本项目在 OpenPCDet 框架中实现了一个 LiDAR + Camera 融合的 3D 检测模块，采用 late fusion 策略在 ROI 级别融合点云特征和图像特征。

## 1. 架构设计

### 1.1 整体架构

```
点云输入 ──► VFE ──► 3D Backbone ──► BEV ──► 2D Backbone ──► RPN ──► ROI Proposal
                                                         │
图像输入 ──► Image Backbone ──► Image Features ────────┼──► Fusion ROI Head
                                                         │     (Late Fusion)
                                                         ▼
                                                    3D Detection Output
```

### 1.2 核心模块

#### 1.2.1 图像特征提取器 (`SimpleImageBackbone`)

- **位置**: `pcdet/models/backbones_image/simple_image_backbone.py`
- **架构**: 轻量级 CNN，包含 4 个卷积阶段
- **输出**: 256 通道的图像特征图
- **特点**: 
  - 输入: RGB 图像 (H, W, 3)
  - 输出: 特征图 (256, H/32, W/32)
  - 使用 BatchNorm 和 ReLU 激活

#### 1.2.2 融合 ROI Head (`FusionRoIHead`)

- **位置**: `pcdet/models/roi_heads/fusion_roi_head.py`
- **融合策略**: Late Fusion (在 ROI 级别融合)

**关键组件**:

1. **RoI Grid Pool**: 从点云中提取 ROI 网格特征
2. **Image RoI Pool**: 从图像特征图中采样对应 ROI 的特征
3. **融合模块**:
   - **Concat Fusion**: 简单拼接点云和图像特征
   - **Attention Fusion**: 可学习的注意力融合机制

**融合流程**:
```
1. 生成 ROI Proposal (来自 RPN)
2. 对每个 ROI 生成 6x6x6 的网格点
3. 点云特征: 使用 PointNet++ 从点云中采样特征
4. 图像特征: 
   - 将 ROI 网格点投影到图像平面 (使用相机标定)
   - 使用双线性插值从图像特征图采样
5. 融合: Concat 或 Attention 融合
6. 分类和回归: 使用全连接层进行最终检测
```

#### 1.2.3 融合检测器 (`PVRCNNFusion`)

- **位置**: `pcdet/models/detectors/pv_rcnn_fusion.py`
- **继承**: 基于 `Detector3DTemplate`
- **模块拓扑**:
  ```python
  module_topology = [
      'vfe', 'backbone_3d', 'map_to_bev_module', 'pfe',
      'image_backbone', 'backbone_2d', 'dense_head', 
      'point_head', 'roi_head'
  ]
  ```

## 2. 配置文件

### 2.1 数据集配置

**LiDAR-only 配置**:
- 文件: `tools/cfgs/dataset_configs/kitti_dataset.yaml`
- 只加载点云数据

**融合配置**:
- 文件: `tools/cfgs/dataset_configs/kitti_dataset_fusion.yaml`
- 同时加载点云和图像数据:
  ```yaml
  GET_ITEM_LIST: ["points", "images"]
  ```

### 2.2 模型配置

**LiDAR-only 模型**:
- 文件: `tools/cfgs/kitti_models/pv_rcnn_lidar_only.yaml`
- 使用标准 `PVRCNNHead`

**融合模型**:
- 文件: `tools/cfgs/kitti_models/pv_rcnn_fusion.yaml`
- 关键配置:
  ```yaml
  MODEL:
    NAME: PVRCNNFusion
    
    IMAGE_BACKBONE:
      NAME: SimpleImageBackbone
      INPUT_CHANNELS: 3
      OUTPUT_CHANNELS: 256
    
    ROI_HEAD:
      NAME: FusionRoIHead
      FUSION_TYPE: concat  # 或 'attention'
      IMAGE_FEATURE_CHANNELS: 256
  ```

## 3. 训练流程

### 3.1 数据准备

1. **准备 KITTI 数据集**:
   ```
   data/kitti/
   ├── training/
   │   ├── velodyne/    # 点云数据 (.bin)
   │   ├── image_2/     # 图像数据 (.png)
   │   ├── calib/       # 标定文件 (.txt)
   │   └── label_2/     # 标注文件 (.txt)
   ├── ImageSets/
   │   ├── train.txt
   │   └── val.txt
   └── kitti_infos_train.pkl
   ```

2. **生成数据信息文件**:
   ```bash
   cd tools
   python -m pcdet.datasets.kitti.kitti_dataset create_kitti_infos \
       cfgs/dataset_configs/kitti_dataset.yaml
   ```

### 3.2 训练命令

**LiDAR-only 训练**:
```bash
cd tools
python train.py --cfg_file cfgs/kitti_models/pv_rcnn_lidar_only.yaml \
    --batch_size 2 --epochs 80
```

**Fusion 训练**:
```bash
cd tools
python train.py --cfg_file cfgs/kitti_models/pv_rcnn_fusion.yaml \
    --batch_size 2 --epochs 80
```

### 3.3 评估命令

```bash
cd tools
python test.py --cfg_file cfgs/kitti_models/pv_rcnn_fusion.yaml \
    --ckpt ../output/kitti_models/pv_rcnn_fusion/default/ckpt/checkpoint_epoch_80.pth \
    --batch_size 1
```

## 4. Python 推理性能测试

### 4.1 测试脚本

- **位置**: `tools/test_python_inference.py`

### 4.2 使用方法

```bash
cd tools
python test_python_inference.py \
    --cfg_file cfgs/kitti_models/pv_rcnn_fusion.yaml \
    --ckpt ../output/kitti_models/pv_rcnn_fusion/default/ckpt/checkpoint_epoch_80.pth \
    --num_samples 50 \
    --warmup_iterations 10 \
    --test_iterations 100
```

### 4.3 输出指标

脚本会输出以下性能指标:
- **延迟 (Latency)**:
  - Mean, Std, Min, Max
  - Median, P90, P95, P99
- **帧率 (FPS)**: Mean FPS

结果会保存到 `{config_name}_python_performance.txt`。

## 5. C++ LibTorch 推理模块

### 5.1 项目结构

```
cpp_inference/
├── CMakeLists.txt
├── include/
│   ├── calibration.h      # 相机标定类
│   └── inference_engine.h # 推理引擎
└── src/
    ├── calibration.cpp    # 标定类实现
    ├── inference_engine.cpp # 推理引擎实现
    └── main.cpp           # 测试主程序
```

### 5.2 核心模块

#### 5.2.1 Calibration 类

**功能**:
- 读取 KITTI 标定文件
- 实现坐标变换:
  - `lidar_to_rect`: 激光雷达坐标系 -> 相机矫正坐标系
  - `rect_to_lidar`: 相机矫正坐标系 -> 激光雷达坐标系
  - `lidar_to_img`: 激光雷达点 -> 图像像素坐标
  - `rect_to_img`: 相机矫正点 -> 图像像素坐标

#### 5.2.2 InferenceEngine 类

**功能**:
- 加载 TorchScript 模型
- 点云前处理:
  - 读取 `.bin` 点云文件
  - 体素化 (Voxelization)
- 图像前处理:
  - 读取图像文件
  - 归一化和尺寸调整
  - 转换为 Tensor 格式
- 前向推理
- 后处理: 提取检测框

### 5.3 编译方法

#### 5.3.1 依赖项

- **LibTorch**: PyTorch C++ API
- **OpenCV**: 图像处理
- **CMake**: 构建系统

#### 5.3.2 编译步骤

```bash
cd cpp_inference
mkdir build && cd build

# 设置 LibTorch 路径
export Torch_DIR=/path/to/libtorch/share/cmake/Torch

cmake ..
make -j4
```

### 5.4 运行方法

```bash
./build/test_inference \
    <model_path> \
    <point_cloud_path> \
    <image_path> \
    <calib_path> \
    [--warmup N] \
    [--test N] \
    [--output filename] \
    [--cpu]
```

**参数说明**:
- `model_path`: TorchScript 模型路径 (.pt)
- `point_cloud_path`: 点云文件路径 (.bin)
- `image_path`: 图像文件路径 (.png)
- `calib_path`: 标定文件路径 (.txt)
- `--warmup`: Warmup 迭代次数 (默认 10)
- `--test`: 测试迭代次数 (默认 100)
- `--output`: 输出文件名 (默认 cpp_performance_results.txt)
- `--cpu`: 使用 CPU 推理 (默认使用 CUDA)

## 6. 模型导出到 TorchScript

为了在 C++ 中使用模型，需要将 PyTorch 模型导出为 TorchScript 格式。

### 6.1 导出脚本示例

```python
import torch
from pcdet.config import cfg, cfg_from_yaml_file
from pcdet.models import build_network
from pcdet.datasets import build_dataloader

# 加载配置
cfg_from_yaml_file('cfgs/kitti_models/pv_rcnn_fusion.yaml', cfg)

# 创建数据集
test_set, test_loader, sampler = build_dataloader(
    dataset_cfg=cfg.DATA_CONFIG,
    class_names=cfg.CLASS_NAMES,
    batch_size=1,
    dist=False,
    training=False
)

# 加载模型
model = build_network(model_cfg=cfg.MODEL, num_class=len(cfg.CLASS_NAMES), dataset=test_set)
model.load_params_from_file(filename='checkpoint_epoch_80.pth', to_cpu=False)
model.cuda()
model.eval()

# 示例输入 (用于 tracing)
example_batch = next(iter(test_loader))
voxels = example_batch['voxels'].cuda()
images = example_batch['images'].cuda() if 'images' in example_batch else None

# 导出模型
traced_model = torch.jit.trace(model, (voxels, images))
traced_model.save('pv_rcnn_fusion.pt')

print("Model saved to pv_rcnn_fusion.pt")
```

## 7. 性能对比

### 7.1 mAP 对比 (LiDAR-only vs Fusion)

| 模型 | Car (Easy) | Car (Moderate) | Car (Hard) | Pedestrian | Cyclist | Overall mAP |
|------|-----------|----------------|------------|------------|---------|-------------|
| LiDAR-only | - | - | - | - | - | - |
| Fusion | - | - | - | - | - | - |

**预期结果**:
- Fusion 模型在小目标检测 (Pedestrian, Cyclist) 上应有提升
- 图像特征提供了语义信息，有助于减少误检

### 7.2 推理性能对比 (Python vs C++)

| 指标 | Python (PyTorch) | C++ (LibTorch) | 加速比 |
|------|------------------|-----------------|--------|
| Mean Latency (ms) | - | - | - |
| Mean FPS | - | - | - |
| P95 Latency (ms) | - | - | - |

**预期结果**:
- C++ 推理通常比 Python 快 1.2-2 倍
- C++ 延迟更稳定 (Std 更小)

## 8. 文件清单

### 8.1 Python 模块

| 文件 | 说明 |
|------|------|
| `pcdet/models/backbones_image/simple_image_backbone.py` | 图像特征提取器 |
| `pcdet/models/roi_heads/fusion_roi_head.py` | 融合 ROI Head |
| `pcdet/models/detectors/pv_rcnn_fusion.py` | 融合检测器 |
| `tools/test_python_inference.py` | Python 推理性能测试 |
| `tools/cfgs/dataset_configs/kitti_dataset_fusion.yaml` | 融合数据集配置 |
| `tools/cfgs/kitti_models/pv_rcnn_lidar_only.yaml` | LiDAR-only 模型配置 |
| `tools/cfgs/kitti_models/pv_rcnn_fusion.yaml` | Fusion 模型配置 |

### 8.2 C++ 模块

| 文件 | 说明 |
|------|------|
| `cpp_inference/CMakeLists.txt` | CMake 构建配置 |
| `cpp_inference/include/calibration.h` | 标定类头文件 |
| `cpp_inference/src/calibration.cpp` | 标定类实现 |
| `cpp_inference/include/inference_engine.h` | 推理引擎头文件 |
| `cpp_inference/src/inference_engine.cpp` | 推理引擎实现 |
| `cpp_inference/src/main.cpp` | 测试主程序 |

## 9. 使用流程总结

### 9.1 训练流程

```
1. 准备 KITTI 数据集
2. 生成 kitti_infos 文件
3. 训练 LiDAR-only 模型 (baseline)
4. 训练 Fusion 模型
5. 评估并对比 mAP
```

### 9.2 推理性能测试流程

```
1. 训练完成后导出模型为 TorchScript
2. 运行 Python 性能测试
3. 编译 C++ 推理模块
4. 运行 C++ 性能测试
5. 对比 Python 和 C++ 的结果
```

## 10. 注意事项

### 10.1 数据截断

用户要求数据截断保持在 50 个以内。可以通过以下方式实现:

1. **修改 ImageSets**: 创建只包含前 50 个样本的 `train_small.txt`
2. **修改 Dataset 类**: 在 `__len__` 中限制样本数量
3. **使用参数**: 在训练时使用 `--epochs 1` 快速测试

### 10.2 融合策略

当前实现提供了两种融合策略:

1. **Concat Fusion**: 简单拼接特征，计算快，但缺乏自适应能力
2. **Attention Fusion**: 可学习的注意力权重，能自适应地融合不同模态的信息

可以通过配置文件中的 `FUSION_TYPE` 参数选择。

### 10.3 可复现性

为确保结果可复现:

1. **固定随机种子**:
   ```python
   # 在 train.py 中使用 --fix_random_seed 参数
   python train.py --fix_random_seed ...
   ```

2. **使用相同的超参数**: 保持配置文件一致
3. **相同的硬件环境**: GPU 型号和驱动版本可能影响结果

## 11. 扩展方向

1. **更复杂的融合策略**:
   - Early Fusion (特征层面融合)
   - Middle Fusion (BEV 层面融合)
   - Multi-scale Fusion

2. **更强大的图像 Backbone**:
   - 使用预训练的 ResNet
   - 使用 Swin Transformer
   - 使用 FPN 提取多尺度特征

3. **优化 C++ 推理**:
   - 使用 TensorRT 优化
   - 实现 CUDA 版本的体素化
   - 使用多线程加速前处理

4. **量化和蒸馏**:
   - 模型量化 (INT8)
   - 知识蒸馏压缩模型

---

**文档更新日期**: 2026-04-28
**作者**: OpenPCDet Fusion Module
