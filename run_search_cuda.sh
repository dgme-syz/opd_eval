CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3}
OPD_EVAL_DP=${OPD_EVAL_DP:-2}
OPD_EVAL_TP=${OPD_EVAL_TP:-2}
export CUDA_VISIBLE_DEVICES

python search_thresholds.py \
  --device cuda \
  --runner ray \
  --data-parallel-size "${OPD_EVAL_DP}" \
  --tensor-parallel-size "${OPD_EVAL_TP}" \
  --dataset /root/shenyz/opd_verl/data/math/openr1/openr1_no_think_10.parquet \
  --student /root/models/Qwen3-0.6B \
  --teacher /root/models/Qwen3-8B \
  --limit 32 \
  --budget 48 \
  --batch-size 4 \
  --math-grid 0,0.1,0.2,0.3,0.5,0.7,1.0 \
  --high-conf-grid 0,0.01,0.05,0.1,0.15,0.25,0.4 \
  --ordinary-grid 0,1e-6,1e-5,1e-4,1e-3 \
  --margin-grid 0,0.2,0.4,0.6,0.8 \
  --output-dir runs/threshold_search_cuda_qwen3_0.6b_vs_8b
