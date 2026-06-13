# 调参与对比

## 容量相关参数

| 参数 | 说明 | 调参建议 |
|------|------|----------|
| `d_model` | Transformer 隐层维度 | 增大提升表达能力，增加计算量 |
| `num_layers` | Encoder 深度 | 过浅欠拟合，过深难优化 |
| `nhead` | 注意力头数 | 需整除 `d_model` |
| `max_cells_cap` | 单簇 cell 上限 | 影响信息保留与显存 |

## 稳定性与收敛

| 参数 | 说明 | 调参建议 |
|------|------|----------|
| `lr` | 学习率 | 过大震荡，过小收敛慢 |
| `weight_decay` | L2 正则 | 过大可能欠拟合 |
| `dropout` | 正则化 | 提升泛化，降低拟合速度 |
| `grad_accum_steps` | 有效 batch | 增大有效 batch，更新频率下降 |
| `warmup_steps` | LR warmup | 训练初期更平稳 |
| `max_grad_norm` | 梯度裁剪 | 抑制异常梯度 |

## Auto-stop 参数

| 参数 | 说明 | 调参建议 |
|------|------|----------|
| `plateau_patience` | 早停容忍步数 | 越大越“耐心” |
| `plateau_min_delta` | 最小改善量 | 越大越严格 |
| `max_epochs` | 安全上限 | 防止无限训练 |

## 与 GNN 公平对比

建议固定：

- 同一数据源与预筛选 cut（`spacal_pb_presel` + `constants.py` 阈值）
- 同一训练时间预算（wall time）
- 同一评估分箱（E/Et）与指标定义

同时记录 MAE/RMSE、分辨率/效率曲线、峰值显存、吞吐。

## 模型放大实验

1. 固定总训练时长或 optimizer step 数
2. 统一预筛选 cut 与评估分箱
3. 同时比较分辨率、效率、显存与 wall time
4. 保留每次 `output/run_XXXX/` 便于横向对比
