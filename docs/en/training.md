# Training

## Data Split

- Split by ROOT file list: first 80% → training, last 20% → validation
- Split unit is the **file**, not individual cluster events
- File-level correlations may exist if files map to different energy points

## Forward Pass & Loss

- Model outputs `pred` (GeV); loss compares to `sig_flux_eTot` (GeV)
- Physical goal: regress truth signal energy from cell deposits + cluster context

## Gradient Accumulation

1. Each micro-batch: backward (scaled by `1/grad_accum_steps`)
2. After `grad_accum_steps` micro-batches: clip → step → zero_grad
3. Partial accumulation at epoch end is scaled before update

Effective sample size ≈ `batch_size × grad_accum_steps` clusters.

## Auto-stop

When `epochs=None`:

- Upper bound: `max_epochs` (default 200)
- Monitor: `mean_microbatch_loss` per optimizer step
- Stop after `plateau_patience` steps without improvement (> `plateau_min_delta`)

## Optimizer & Loss

- Optimizer: AdamW (`lr`, `weight_decay`)
- Loss options: see [configuration.md](configuration.md)
- Gradient clipping: `max_grad_norm` (0 to disable)

## Spacal Pb Preselection

### Scope

> **These cuts are dataset-specific, not universal physical laws.**
>
> Current thresholds match the baseline matched-cluster sample and align with the GNN baseline. **Re-evaluate and adjust** when changing vertex distribution, energy range, noise level, or module type.
>
> Set `spacal_pb_presel = False` to disable all cuts.

### Cut Flow (`spacal_pb_presel=True`)

Requires `geopath` for module geometry.

| Step | Condition | Physical Meaning |
|------|-----------|------------------|
| 1. Vertex cut | `sig_flux_prod_vertex_z < 200` | Reject far-upstream events |
| 2. Cell energy cut | `etot > 5 GeV` | Remove low-deposit/noise cells |
| 3. Pitch neighborhood | radius = `1.5 × pitch` | Focus on shower core |
| 4. Max-energy neighbor | within 15th neighbor | Limit lateral extent |
| 5. Module type | `moduletype == 4` | Keep Spacal Pb module cells only |

If any step leaves zero valid cells, the event is rejected.

### How to Modify Cuts

Thresholds are in `src/config/constants.py`. Re-evaluate when changing energy range, vertex sample, or geometry. Use identical cuts for GNN comparison.

```python
config.spacal_pb_presel = True   # enable (default)
config.spacal_pb_presel = False  # disable all cuts
```

## Device Strategy

> **The current release supports single-GPU training and evaluation only.**

- `train.py` and `eval.py` run as **single processes** and use one CUDA device (`device=auto` prefers GPU when available)
- **Not supported:** distributed training (DDP), `torchrun`, or multi-GPU `nn.DataParallel`
- On multi-GPU hosts, only one GPU is used; increase effective batch size via `batch_size` and `grad_accum_steps`, not by adding GPUs

Multi-GPU support is not implemented.

## Example

```bash
conda activate ecalxformer
cd src
python train.py
```

Loads `src/config/config.py` by default. See [setup.md](setup.md) and [configuration.md](configuration.md).

## Related Code

- `src/train.py`, `src/training/setup.py`, `src/training/loop.py`
- `src/data/presel.py`, `src/config/constants.py`
