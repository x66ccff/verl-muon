# Paper Metric Aggregation

The paper reports two curve-level summaries for ALFWorld and WebShop:

- Late-window metric: arithmetic mean over validation evaluations at updates
  175, 180, 185, 190, 195, and 200.
- Normalized AUC: trapezoidal area under the validation curve over updates
  0--200, divided by 200.

For WebShop, the same aggregation is applied separately to the continuous task
score and the exact success metric.

## Recomputing From Exported Scalars

Export validation scalar history to CSV with at least one step column and one
metric column. The script accepts experiment-tracker CSV exports, TensorBoard
scalar CSVs, or a simple two-column CSV:

```bash
python3 analysis/aggregate_metrics.py \
  --input runs/*.csv \
  --metric success_rate \
  --output muonrl_metric_summary.csv
```

Useful options:

```bash
python3 analysis/aggregate_metrics.py \
  --input runs/*.csv \
  --step-column global_step \
  --metric val/alfworld_success_rate \
  --late-start 175 \
  --late-end 200 \
  --auc-start 0 \
  --auc-end 200 \
  --first-threshold 0.75
```

If `--metric` is a substring rather than an exact column name, the first column
containing that substring is used. Missing curve endpoints are linearly
interpolated from the neighboring evaluations when possible.
