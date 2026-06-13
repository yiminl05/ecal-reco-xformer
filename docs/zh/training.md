# 训练

## 数据划分

- 按 ROOT 文件列表切分：前 80% 训练，后 20% 验证
- 划分单位是 **文件**，不是单个 cluster event
- 若不同文件对应不同能量点，可能引入文件级相关性

## 前向与损失

- 模型输出 `pred`（GeV），与 `sig_flux_eTot`（GeV）计算 loss
- 物理目标：从 cell 级沉积 + 簇级全局信息回归信号真值能量

## 梯度累积

1. 每个 micro-batch 回传梯度（除以 `grad_accum_steps`）
2. 累积满 `grad_accum_steps` 后执行一次参数更新（含梯度裁剪）
3. epoch 末尾不足窗口时按比例缩放后更新

有效统计样本量 ≈ `batch_size × grad_accum_steps` 个 cluster。

## Auto-stop

当 `epochs=None` 时：

- 上限：`max_epochs`（默认 200）
- 监控：optimizer step 粒度的 `mean_microbatch_loss`
- 连续 `plateau_patience` 步无有效改善（> `plateau_min_delta`）则停止

## 优化器与损失

- 优化器：`AdamW`（`lr`、`weight_decay`）
- 损失：见 [configuration.md](configuration.md)
- 梯度裁剪：`max_grad_norm`（0 禁用）

## Spacal Pb 预筛选

### 适用范围

> **这些 cut 仅针对当前训练数据而设，不是固定物理定律。**
>
> 现有阈值用于匹配当前 baseline matched cluster 样本，并与 GNN 基线对齐。**换数据集时必须重新评估**，根据 vertex 分布、能量范围、噪声水平和模块类型酌情增删或修改 cut。
>
> 若不需要 Spacal Pb 约束，可设 `spacal_pb_presel = False` 完全跳过预筛选。

### 筛选流程（`spacal_pb_presel=True`）

需要配置 `geopath` 读取模块几何。

| 步骤 | 条件 | 物理意义 |
|------|------|----------|
| 1. Vertex cut | `sig_flux_prod_vertex_z < 200` | 剔除产生顶点过远的事件 |
| 2. Cell 能量 cut | `etot > 5 GeV` | 去掉低沉积/噪声 cell |
| 3. Pitch 邻域 | 半径 = `1.5 × pitch` | 聚焦 shower 核心 |
| 4. 最大能量 cell 近邻 | 第 15 近邻范围内 | 限制 shower 横向范围 |
| 5. 模块类型 | `moduletype == 4` | 只保留 Spacal Pb 模块 cell |

任一步骤无有效 cell，则丢弃整个 event。

### 如何修改 cut

阈值在 `src/config/constants.py` 中定义。换能量区间、vertex 样本或几何时应重新评估。与 GNN 对比时两边应使用相同 cut。

```python
config.spacal_pb_presel = True   # 启用（默认）
config.spacal_pb_presel = False  # 关闭
```

## 设备策略

> **当前版本仅支持单卡训练与单卡评估。**

- 训练入口 `train.py` 与评估入口 `eval.py` 均为**单进程**，自动选择一块 CUDA 设备（`device=auto` 时优先 GPU）
- **不支持**分布式训练（DDP）、`torchrun` 启动，以及 `nn.DataParallel` 等多卡并行
- 若机器有多块 GPU，只会使用其中一块；扩大有效 batch 请通过 `batch_size` 与 `grad_accum_steps` 调整，而非增加 GPU 数量

多卡支持尚未实现。

## 运行示例

```bash
conda activate ecalxformer
cd src
python train.py
```

默认加载 `src/config/config.py`。环境安装见上文；训练参数见 [configuration.md](configuration.md)。

## 相关代码

- `src/train.py`, `src/training/setup.py`, `src/training/loop.py`
- `src/data/presel.py`, `src/config/constants.py`
