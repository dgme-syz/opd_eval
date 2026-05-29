ASCEND_RT_VISIBLE_DEVICES=12,13 python compare_dataset.py \
  --device npu \
  --dataset /root/shenyz/opd_verl/data/math/openr1/openr1_no_think_10.parquet \
  --student /root/models/Qwen3-0.6B \
  --teacher /root/models/Qwen3-8B \
  --limit 32 \
  --output-dir runs/valid_qwen3_0.6b_vs_8b
