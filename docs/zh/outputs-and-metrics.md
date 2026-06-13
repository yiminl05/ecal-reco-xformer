# 输出与指标

## 自动编号输出

每次运行创建 `output/run_0001/`、`run_0002/` …，避免覆盖历史实验。

## 主要产物

| 文件 | 说明 |
|------|------|
| `model.pt` | 模型权重与训练参数快照 |
| `training_history.csv` | epoch 级训练历史 |
| `loss_per_optimizer_step.csv` | step 级 loss |
| `run_summary.log` | 运行摘要 |
| `test_predictions.csv` | 测试集预测 |
| `extreme_energy_mismatch_events.csv` | 极端偏差事件 |
| `plots/metrics/` | 训练曲线（loss、显存、分辨率等） |
| `plots/test/` | 测试集汇总图 |
| `plots/splits/{train,val,test}/` | 各划分诊断图 |
| `outputs.root` | 对齐 GNN 的 ROOT 诊断文件 |

## 日志与显存

每步记录 `optimizer_step`、`epoch`、`mean_microbatch_loss`、`lr` 及可选 `val_loss`。显存字段反映当前 PyTorch 进程视角。

## 评估指标

| 指标 | 说明 |
|------|------|
| MAE | 平均绝对误差（GeV） |
| RMSE | 均方根误差 |
| `deltaEoE` | 相对分辨率 `(pred-true)/true` |
| 分辨率曲线 | `sigma(deltaEoE)` vs E 或 Et |
| 效率曲线 | `N(pred>0)/N(total)` 按 Et 分箱 |

## 评估命令

```bash
cd src
python eval.py --ckpt ../output/run_0001/model.pt
```
