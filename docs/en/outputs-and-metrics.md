# Outputs and Metrics

## Auto-numbered Output

Each run creates `output/run_0001/`, `run_0002/`, … to preserve past experiments.

## Artifacts

| File | Description |
|------|-------------|
| `model.pt` | Model weights + training config snapshot |
| `training_history.csv` | Epoch-level history |
| `loss_per_optimizer_step.csv` | Step-level loss |
| `run_summary.log` | Run summary |
| `test_predictions.csv` | Test-set predictions |
| `extreme_energy_mismatch_events.csv` | Large mismatch events |
| `plots/metrics/` | Training curves (loss, memory, resolution) |
| `plots/test/` | Test-set summary plots |
| `plots/splits/{train,val,test}/` | Per-split diagnostics |
| `outputs.root` | GNN-aligned diagnostic ROOT file |

## Logging & GPU Memory

Each step logs `optimizer_step`, `epoch`, `mean_microbatch_loss`, `lr`, and optional `val_loss`. Memory fields reflect the current PyTorch process.

## Evaluation Metrics

| Metric | Description |
|--------|-------------|
| MAE | Mean absolute error (GeV) |
| RMSE | Root mean square error |
| `deltaEoE` | Relative resolution `(pred-true)/true` |
| Resolution curves | `sigma(deltaEoE)` vs E or Et |
| Efficiency curves | `N(pred>0)/N(total)` binned in Et |

## Eval Command

```bash
cd src
python eval.py --ckpt ../output/run_0001/model.pt
```
