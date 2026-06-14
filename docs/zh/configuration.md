# 配置

本文档描述 **训练参数**（`TrainingConfig`）。conda 环境与 Python 依赖见 [setup.md](setup.md)（`environment.yml`）。

配置相关文件分工：

| 文件 | 作用 |
|------|------|
| `config.py` | 本次实验实际使用的配置（默认加载） |
| `schema.py` | `TrainingConfig` 类、默认值与示例预设 |
| `constants.py` | 物理/算法常量与预筛选 cut 阈值 |

## 配置方式

训练入口只保留 `--config`。省略时默认加载 `src/config/config.py`：

```bash
cd src
python train.py
```

也可显式指定配置文件：

```bash
cd src
python train.py --config /path/to/config.py
```

配置文件需导出 `config` 变量，或定义可直接实例化的 `TrainingConfig` 类。

## 默认配置

项目默认配置位于 `src/config/config.py`，可直接编辑该文件设置 `root_dir`、`geopath` 和训练超参数。

```python
from config import TrainingConfig

config = TrainingConfig()
config.root_dir = "/path/to/root/files"
config.geopath = "/path/to/geometry.root"
config.epochs = 10
config.batch_size = 8
config.d_model = 128
config.spacal_pb_presel = True
```

## 环境变量

| 变量 | 物理/工程意义 |
|------|---------------|
| `ECAL_TRANS_ROOT_DIR` | 默认训练样本 ROOT 文件目录 |
| `ECAL_TRANS_GEOPATH` | 默认 ECAL 几何 ROOT 文件路径 |

---

## 训练配置变量说明

以下默认值来自 `src/config/schema.py` 与 `src/config/constants.py`。

### 数据与样本

| 参数 | 默认值 | 物理意义 |
|------|--------|----------|
| `root_dir` | 环境变量或内置路径 | 存放训练/验证 ROOT 样本的目录 |
| `tree` | `"clusters_matched"` | ROOT 文件中 matched cluster 的 TTree 名称 |
| `spacal_pb_presel` | `True` | 是否施加 Spacal Pb 预筛选；用于与 GNN 基线对齐 |
| `geopath` | 环境变量或内置路径 | ECAL 几何文件；预筛选时查询模块类型 |
| `num_workers` | `2` | DataLoader 并行读取 worker 数 |

### 训练调度

| 参数 | 默认值 | 物理意义 |
|------|--------|----------|
| `epochs` | `None` | 完整遍历训练集次数；`None` 启用 auto-stop |
| `max_epochs` | `200` | auto-stop 最大 epoch 上限 |
| `batch_size` | `16` | 每次前向传播的 cluster 数 |
| `grad_accum_steps` | `128` | 梯度累积步数；有效 batch = `batch_size × grad_accum_steps` |
| `plateau_patience` | `48` | 无有效改善的 optimizer step 容忍数 |
| `plateau_min_delta` | `1e-4` | 判定 loss 改善的最小下降量 |
| `lr` | `3e-4` | AdamW 学习率 |
| `weight_decay` | `1e-3` | L2 正则强度 |
| `max_grad_norm` | `1.0` | 梯度裁剪阈值 |
| `warmup_steps` | `0` | 学习率 warmup 步数 |
| `lr_scheduler` | `"none"` | LR 调度器类型：`"none"`、`"cosine"`、`"plateau"` |
| `lr_scheduler_min_lr` | `1e-6` | cosine 退火的最低学习率 |
| `use_amp` | `False` | 是否启用 FP16 混合精度 |
| `eval_per_step` | `False` | 是否每 step 计算验证 loss |
| `seed` | `0` | 随机种子 |

### 损失函数

所有 loss 比较 **预测能量 `pred`（GeV）** 与 **真值 `sig_flux_eTot`（GeV）** 的偏差。

| 参数 | 默认值 | 物理意义 |
|------|--------|----------|
| `loss` | `"smooth_l1"` | 损失函数类型 |
| `loss_scale` | `100.0` | scaled/relative loss 缩放因子 |
| `huber_beta` | `5.0` | Smooth L1 转折尺度（GeV） |
| `piecewise_e_threshold` | `10.0` | piecewise loss 分界能量（GeV） |
| `hybrid_e_threshold` | `10.0` | hybrid loss 分界能量（GeV） |
| `hybrid_alpha` | `0.5` | hybrid loss 平滑过渡参数 |

| `loss` | 物理含义 |
|--------|----------|
| `smooth_l1` | 小偏差二次、大偏差线性；对离群点鲁棒 |
| `mse` | 均方误差，强调大偏差 |
| `mse_scaled` | 带缩放的 MSE |
| `mse_rel` | 相对误差 MSE |
| `mse_log_rel` | 对数相对误差 |
| `piecewise` | 低能用绝对误差，高能用相对误差 |
| `hybrid` | 绝对与相对误差的平滑混合 |

### 模型结构

| 参数 | 默认值 | 物理意义 |
|------|--------|----------|
| `d_model` | `128` | Transformer 隐层维度 |
| `nhead` | `8` | 注意力头数 |
| `num_layers` | `4` | Encoder 层数 |
| `dropout` | `0.1` | Dropout 比例 |
| `pool` | `"cls"` | 池化方式：`cls` 或 `mean` |
| `max_cells_cap` | `512` | 单簇最大 cell 数 |
| `output_activation` | `"identity"` | 输出激活函数 |
| `coord_scale` | `1.0` | 位置编码坐标缩放 |

### 输出

| 参数 | 默认值 | 物理意义 |
|------|--------|----------|
| `out_dir` | `output/run` | 训练产物根目录（自动追加 `run_XXXX`） |

---

## Spacal Pb 预筛选阈值（数据集相关）

> **重要说明**
>
> 下列 cut **不是普适物理常数**，而是为 **当前训练样本** 设置的工程筛选条件。**换数据集时应重新检查并酌情修改**，而不是直接沿用默认值。

| 常量 | 默认值 | 物理意义 | 修改建议 |
|------|--------|----------|----------|
| `VERTEX_Z_THRESHOLD` | `200.0` | 信号产生顶点 z 上界 | 按新样本 vertex 分布调整 |
| `MIN_CELL_ENERGY_GEV` | `5.0` | cell 总沉积能量下限（GeV） | 按噪声水平和能量区间调整 |
| `PITCH_MULTIPLIER` | `1.5` | 邻域半径 = pitch × 该系数 | shower 展宽变化时重估 |
| `KNN_NEIGHBOR_COUNT` | `15` | 最大能量 cell 近邻范围 | 信息丢失过多时可增大 |
| `REQUIRED_MODULE_TYPE` | `4` | Spacal Pb 模块类型编号 | 换几何文件时必须同步修改 |

更完整的 cut 逻辑见 [training.md](training.md)。

## 快速测试

默认 `src/config/config.py` 已包含小规模 smoke test 设置（`epochs=2`、小模型）。
