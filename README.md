# OPD Rollout Comparison

Utilities for comparing pure-student vLLM generation with OPD
student-teacher threshold generation on a dataset.

Example:

```bash
cd /root/shenyz/opd_eval
ASCEND_RT_VISIBLE_DEVICES=12,13 python compare_dataset.py \
  --dataset /root/shenyz/opd_verl/data/math/valid_no_think.parquet \
  --student /root/models/Qwen3-0.6B \
  --teacher /root/models/Qwen3-8B \
  --limit 32 \
  --output-dir runs/valid_qwen3_0.6b_vs_8b
```

The output directory contains:

- `index.html`: side-by-side student and OPD outputs.
- `summary.json`: aggregate token replacement statistics.
- `samples/sample_*.md`: per-sample markdown reports.

OPD teacher replacements are highlighted in the OPD output.

Threshold search:

```bash
cd /root/shenyz/opd_eval
bash run_search.sh
```

This loads the model once, sweeps OPD threshold candidates, scores each
generation with `opd_verl`'s math verifier, and writes `results.csv`,
`results.json`, and `index.html` under the configured output directory.

CUDA + Ray data-parallel search:

```bash
cd /root/shenyz/opd_eval
bash run_search_cuda.sh
```

`search_thresholds.py --runner ray` shards the dataset across Ray workers.
Each worker owns one student+teacher engine and reports partial correctness
and teacher-replacement counts; the driver aggregates full-dataset accuracy,
teacher token ratio, Pareto front, and single-parameter effect tables.
