# Tuning and Comparison

## Capacity Parameters

| Parameter | Role | Tuning Tip |
|-----------|------|------------|
| `d_model` | Transformer hidden size | Increase for capacity; costs compute |
| `num_layers` | Encoder depth | Too shallow → underfit; too deep → harder to optimize |
| `nhead` | Attention heads | Must divide `d_model` |
| `max_cells_cap` | Max cells per cluster | Trade info vs memory |

## Stability & Convergence

| Parameter | Role | Tuning Tip |
|-----------|------|------------|
| `lr` | Learning rate | Too high → oscillation; too low → slow |
| `weight_decay` | L2 regularization | Too high → underfit |
| `dropout` | Regularization | Better generalization, slower fitting |
| `grad_accum_steps` | Effective batch | Larger batch, fewer updates |
| `warmup_steps` | LR warmup | Smoother early training |
| `max_grad_norm` | Gradient clipping | Stabilizes training |

## Auto-stop Parameters

| Parameter | Role | Tuning Tip |
|-----------|------|------------|
| `plateau_patience` | Steps without improvement | Larger → more patient |
| `plateau_min_delta` | Min loss decrease | Larger → stricter |
| `max_epochs` | Safety cap | Prevents infinite training |

## Fair GNN Comparison

Fix the following:

- Same data source and presel cuts (`spacal_pb_presel` + `constants.py` thresholds)
- Same training time budget (wall time)
- Same evaluation bins (E/Et) and metric definitions

Also record MAE/RMSE, resolution/efficiency curves, peak GPU memory, throughput.

## Scaling Experiments

1. Fix total training time or optimizer steps
2. Unify presel cuts and evaluation bins
3. Compare resolution, efficiency, memory, wall time together
4. Keep each `output/run_XXXX/` for cross-run comparison
