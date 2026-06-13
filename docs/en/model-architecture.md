# Model Architecture

## ECALTransformer

- `cell_embed: Linear(8 -> d_model)`
- `cls_embed: Linear(3 -> d_model)`
- 2D sinusoidal positional encoding on `(rel_x, rel_y)`
- `TransformerEncoderLayer` × `num_layers` (`gelu`, `batch_first=True`, `norm_first=True`)
- Pooling: `pool="cls"` uses CLS token; `pool="mean"` uses masked mean over valid cells
- Regression head: 2-layer MLP (`d_model -> hidden -> 1`)
- Output activation: `identity` (default), `relu`, `softplus`, `square`

## Positional Encoding

- Uses `SinusoidalPositionalEncoding2D`
- Encodes x and y separately, then concatenates
- Requires `d_model % 4 == 0`
- `coord_scale` scales coordinates before encoding

## Masking

- Input sequence: `[CLS] + cells`
- CLS is never masked; invalid cells are masked
- Enables batched variable-length clusters

## Python API Example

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

## Related Code

- `src/models/model.py`
