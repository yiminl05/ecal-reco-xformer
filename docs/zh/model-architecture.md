# 模型结构

## ECALTransformer 主体结构

- `cell_embed: Linear(8 -> d_model)`
- `cls_embed: Linear(3 -> d_model)`
- 2D 连续位置编码（Sin/Cos）作用在 `(rel_x, rel_y)` 上
- `TransformerEncoderLayer` 堆叠 `num_layers` 层（`gelu`，`batch_first=True`，`norm_first=True`）
- 池化：`pool="cls"` 取 CLS token；`pool="mean"` 对有效 cell 做 masked mean
- 回归头：两层 MLP（`d_model -> hidden -> 1`）
- 输出激活：`identity`（默认）、`relu`、`softplus`、`square`

## 位置编码

- 采用 `SinusoidalPositionalEncoding2D`
- 将 `x` 与 `y` 分别映射后拼接
- 要求 `d_model % 4 == 0`
- `coord_scale` 控制坐标缩放，影响位置编码频率范围

## 掩码机制

- 序列输入为 `[CLS] + cells`
- CLS 位不 mask；无效 cell 位被 mask
- 可在同一 batch 内处理不同长度簇

## Python API 示例

```python
from models.model import ECALTransformer

model = ECALTransformer(
    cell_feature_dim=8,
    cls_feature_dim=3,
    d_model=128,
    nhead=8,
    num_layers=4,
    dropout=0.1,
    pool="cls",
)
```

## 相关代码

- `src/models/model.py`
