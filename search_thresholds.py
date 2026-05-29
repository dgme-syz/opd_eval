#!/usr/bin/env python3
"""Search OPD teacher-threshold hyperparameters on a math dataset."""

from __future__ import annotations

import argparse
import csv
import html
import itertools
import json
import random
from pathlib import Path
from typing import Any

from common import (DEFAULT_SYSTEM_PROMPT, configure_runtime, load_rows,
                    pick_ground_truth, pick_question, prompt_token_ids,
                    teacher_mask)


def _parse_float_grid(value: str) -> list[float]:
    return [float(item) for item in value.split(",") if item.strip()]


def _set_thresholds(llm: Any, params: dict[str, float]) -> None:
    llm.collective_rpc(
        "opd_debug_set_teacher_thresholds",
        kwargs={
            "math": params["math"],
            "high_conf": params["high_conf"],
            "ordinary": params["ordinary"],
            "confidence_margin": params["margin"],
            "logits_mode": "threshold",
        },
    )


def _format_float(value: float) -> str:
    if value == 0:
        return "0"
    if abs(value) < 1e-3:
        return f"{value:.1e}"
    return f"{value:.4g}"


def _candidate_params(args: argparse.Namespace) -> list[dict[str, float]]:
    grids = {
        "math": _parse_float_grid(args.math_grid),
        "high_conf": _parse_float_grid(args.high_conf_grid),
        "ordinary": _parse_float_grid(args.ordinary_grid),
        "margin": _parse_float_grid(args.margin_grid),
    }
    all_params = [
        {
            "math": math,
            "high_conf": high_conf,
            "ordinary": ordinary,
            "margin": margin,
        }
        for math, high_conf, ordinary, margin in itertools.product(
            grids["math"], grids["high_conf"], grids["ordinary"],
            grids["margin"])
    ]
    anchors = [
        {
            "math": args.default_math,
            "high_conf": args.default_high_conf,
            "ordinary": args.default_ordinary,
            "margin": args.default_margin,
        },
        {
            "math": 0.0,
            "high_conf": 0.0,
            "ordinary": 0.0,
            "margin": args.default_margin,
        },
    ]
    seen: set[tuple[float, float, float, float]] = set()
    deduped = []
    for item in anchors + all_params:
        key = (item["math"], item["high_conf"], item["ordinary"],
               item["margin"])
        if key not in seen:
            deduped.append(item)
            seen.add(key)
    if args.search_mode == "grid" or args.budget <= 0:
        return deduped
    rng = random.Random(args.seed)
    fixed = deduped[:len(anchors)]
    rest = deduped[len(anchors):]
    rng.shuffle(rest)
    return (fixed + rest)[:args.budget]


def _score_outputs(rows: list[dict[str, Any]], outputs: list[Any],
                   ground_truths: list[str]) -> tuple[list[dict[str, Any]],
                                                     dict[str, float]]:
    from verl.utils.reward_score.math_score import compute_score

    sample_rows = []
    correct = 0
    total_teacher = 0
    total_tokens = 0
    touched = 0
    for i, (row, output, gt) in enumerate(zip(rows, outputs, ground_truths)):
        sample = output.outputs[0]
        token_ids = list(sample.token_ids)
        mask = teacher_mask(sample, token_ids)
        teacher_tokens = sum(1 for value in mask if value)
        token_count = len(token_ids)
        data_source = str(row.get("data_source", "unknown"))
        text = sample.text or ""
        result = compute_score(data_source=data_source,
                               solution_str=text,
                               ground_truth=gt,
                               extra_info=row.get("extra_info"))
        acc = int(result.get("acc", 0))
        correct += acc
        total_teacher += teacher_tokens
        total_tokens += token_count
        touched += int(teacher_tokens > 0)
        sample_rows.append({
            "index": i,
            "acc": acc,
            "score": float(result.get("score", acc)),
            "pred": str(result.get("pred", "")),
            "teacher_tokens": teacher_tokens,
            "total_tokens": token_count,
            "teacher_ratio": teacher_tokens / token_count
            if token_count else 0.0,
            "text": text,
        })
    n = len(outputs)
    metrics = {
        "accuracy": correct / n if n else 0.0,
        "correct": float(correct),
        "num_samples": float(n),
        "teacher_tokens": float(total_teacher),
        "total_tokens": float(total_tokens),
        "teacher_ratio": total_teacher / total_tokens if total_tokens else 0.0,
        "teacher_touched_samples": float(touched),
        "teacher_touched_ratio": touched / n if n else 0.0,
    }
    return sample_rows, metrics


def _pareto_front(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    front = []
    for item in records:
        dominated = False
        for other in records:
            if other is item:
                continue
            better_or_equal = (
                other["accuracy"] >= item["accuracy"]
                and other["teacher_ratio"] <= item["teacher_ratio"])
            strictly_better = (
                other["accuracy"] > item["accuracy"]
                or other["teacher_ratio"] < item["teacher_ratio"])
            if better_or_equal and strictly_better:
                dominated = True
                break
        if not dominated:
            front.append(item)
    return sorted(front,
                  key=lambda row: (-row["accuracy"], row["teacher_ratio"]))


def _svg_scatter(records: list[dict[str, Any]]) -> str:
    if not records:
        return ""
    width, height, pad = 720, 360, 44
    max_ratio = max(max(row["teacher_ratio"] for row in records), 1e-6)

    def x(ratio: float) -> float:
        return pad + (width - 2 * pad) * ratio / max_ratio

    def y(acc: float) -> float:
        return height - pad - (height - 2 * pad) * acc

    points = []
    for row in records:
        title = (
            f"acc={row['accuracy']:.3f}, teacher={row['teacher_ratio']:.3f}, "
            f"m={row['math']}, h={row['high_conf']}, "
            f"o={row['ordinary']}, margin={row['margin']}")
        points.append(
            f'<circle cx="{x(row["teacher_ratio"]):.1f}" '
            f'cy="{y(row["accuracy"]):.1f}" r="4">'
            f"<title>{html.escape(title)}</title></circle>")
    return f"""
<svg viewBox="0 0 {width} {height}" class="chart">
  <line x1="{pad}" y1="{height-pad}" x2="{width-pad}" y2="{height-pad}" />
  <line x1="{pad}" y1="{pad}" x2="{pad}" y2="{height-pad}" />
  <text x="{width/2}" y="{height-8}" text-anchor="middle">teacher token ratio</text>
  <text x="12" y="{height/2}" transform="rotate(-90 12 {height/2})" text-anchor="middle">accuracy</text>
  {''.join(points)}
</svg>
"""


def _group_effect(records: list[dict[str, Any]], key: str) -> list[dict[str, Any]]:
    grouped: dict[float, list[dict[str, Any]]] = {}
    for row in records:
        grouped.setdefault(float(row[key]), []).append(row)
    out = []
    for value, rows in sorted(grouped.items()):
        out.append({
            "value": value,
            "accuracy": sum(r["accuracy"] for r in rows) / len(rows),
            "teacher_ratio": sum(r["teacher_ratio"] for r in rows) / len(rows),
            "n": len(rows),
        })
    return out


def _effect_table(records: list[dict[str, Any]], key: str) -> str:
    rows = []
    for item in _group_effect(records, key):
        rows.append(
            "<tr>"
            f"<td>{_format_float(item['value'])}</td>"
            f"<td>{item['accuracy']:.3f}</td>"
            f"<td>{item['teacher_ratio']:.3f}</td>"
            f"<td>{item['n']}</td>"
            "</tr>")
    return (
        f"<h3>{html.escape(key)}</h3>"
        "<table><thead><tr><th>value</th><th>mean acc</th>"
        "<th>mean teacher ratio</th><th>trials</th></tr></thead>"
        f"<tbody>{''.join(rows)}</tbody></table>")


def _write_html(path: Path, records: list[dict[str, Any]],
                pareto: list[dict[str, Any]], baseline: dict[str, Any],
                args: argparse.Namespace) -> None:
    best_rows = []
    for row in records[:20]:
        best_rows.append(
            "<tr>"
            f"<td>{row['rank']}</td>"
            f"<td>{row['accuracy']:.3f}</td>"
            f"<td>{row['teacher_ratio']:.3f}</td>"
            f"<td>{_format_float(row['math'])}</td>"
            f"<td>{_format_float(row['high_conf'])}</td>"
            f"<td>{_format_float(row['ordinary'])}</td>"
            f"<td>{_format_float(row['margin'])}</td>"
            f"<td>{row['correct']:.0f}/{row['num_samples']:.0f}</td>"
            "</tr>")
    pareto_rows = []
    for row in pareto:
        pareto_rows.append(
            "<tr>"
            f"<td>{row['accuracy']:.3f}</td>"
            f"<td>{row['teacher_ratio']:.3f}</td>"
            f"<td>{_format_float(row['math'])}</td>"
            f"<td>{_format_float(row['high_conf'])}</td>"
            f"<td>{_format_float(row['ordinary'])}</td>"
            f"<td>{_format_float(row['margin'])}</td>"
            "</tr>")
    effects = "".join(
        _effect_table(records, key)
        for key in ("math", "high_conf", "ordinary", "margin"))
    path.write_text(f"""<!doctype html>
<html>
<head>
<meta charset="utf-8">
<title>OPD Threshold Search</title>
<style>
body {{ font-family: sans-serif; margin: 24px; line-height: 1.45; }}
table {{ border-collapse: collapse; margin: 12px 0 24px; width: 100%; }}
th, td {{ border: 1px solid #ddd; padding: 6px 8px; text-align: right; }}
th:first-child, td:first-child {{ text-align: left; }}
.chart {{ width: 100%; max-width: 900px; height: auto; }}
.chart line {{ stroke: #888; }}
.chart circle {{ fill: #2f6fed; fill-opacity: .72; }}
.top {{ border: 1px solid #ddd; padding: 14px; margin-bottom: 18px; }}
</style>
</head>
<body>
<div class="top">
<h1>OPD Threshold Search</h1>
<p>Dataset: {html.escape(args.dataset)}; samples={args.limit};
trials={len(records)}. Baseline student accuracy:
{baseline['accuracy']:.3f} ({baseline['correct']:.0f}/{baseline['num_samples']:.0f}).</p>
</div>
<h2>Accuracy vs Teacher Replacement</h2>
{_svg_scatter(records)}
<h2>Best Configs</h2>
<table><thead><tr><th>rank</th><th>acc</th><th>teacher ratio</th>
<th>math</th><th>high</th><th>ordinary</th><th>margin</th>
<th>correct</th></tr></thead><tbody>{''.join(best_rows)}</tbody></table>
<h2>Pareto Front</h2>
<table><thead><tr><th>acc</th><th>teacher ratio</th><th>math</th>
<th>high</th><th>ordinary</th><th>margin</th></tr></thead>
<tbody>{''.join(pareto_rows)}</tbody></table>
<h2>Single-Parameter Effects</h2>
{effects}
</body>
</html>
""",
                    encoding="utf-8")


def _counts_from_metrics(metrics: dict[str, float]) -> dict[str, float]:
    return {
        "correct": float(metrics["correct"]),
        "num_samples": float(metrics["num_samples"]),
        "teacher_tokens": float(metrics["teacher_tokens"]),
        "total_tokens": float(metrics["total_tokens"]),
        "teacher_touched_samples": float(metrics["teacher_touched_samples"]),
    }


def _metrics_from_counts(counts: dict[str, float]) -> dict[str, float]:
    n = counts.get("num_samples", 0.0)
    total_tokens = counts.get("total_tokens", 0.0)
    teacher_tokens = counts.get("teacher_tokens", 0.0)
    touched = counts.get("teacher_touched_samples", 0.0)
    correct = counts.get("correct", 0.0)
    return {
        "accuracy": correct / n if n else 0.0,
        "correct": correct,
        "num_samples": n,
        "teacher_tokens": teacher_tokens,
        "total_tokens": total_tokens,
        "teacher_ratio": teacher_tokens / total_tokens if total_tokens else 0.0,
        "teacher_touched_samples": touched,
        "teacher_touched_ratio": touched / n if n else 0.0,
    }


def _add_counts(dst: dict[str, float], src: dict[str, float]) -> None:
    for key, value in src.items():
        dst[key] = dst.get(key, 0.0) + float(value)


def _write_search_outputs(out_dir: Path, records: list[dict[str, Any]],
                          baseline: dict[str, Any],
                          sample_details: dict[str, list[dict[str, Any]]],
                          args: argparse.Namespace) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    records.sort(key=lambda row: (-row["accuracy"], row["teacher_ratio"],
                                  -row["objective"]))
    for rank, row in enumerate(records, start=1):
        row["rank"] = rank
    pareto = _pareto_front(records)

    fieldnames = [
        "rank", "trial", "objective", "accuracy", "correct", "num_samples",
        "teacher_ratio", "teacher_tokens", "total_tokens",
        "teacher_touched_ratio", "teacher_touched_samples", "math",
        "high_conf", "ordinary", "margin",
    ]
    with (out_dir / "results.csv").open("w", encoding="utf-8",
                                         newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in records:
            writer.writerow({key: row.get(key) for key in fieldnames})
    (out_dir / "results.json").write_text(
        json.dumps({
            "baseline": baseline,
            "best": records[0] if records else None,
            "pareto": pareto,
            "records": records,
            "samples": sample_details,
        },
                   ensure_ascii=False,
                   indent=2),
        encoding="utf-8",
    )
    _write_html(out_dir / "index.html", records, pareto, baseline, args)


class ThresholdSearchWorker:

    def __init__(self, args_dict: dict[str, Any],
                 rows: list[dict[str, Any]], questions: list[str],
                 ground_truths: list[str],
                 candidates: list[dict[str, float]]) -> None:
        self.args = argparse.Namespace(**args_dict)
        self.rows = rows
        self.questions = questions
        self.ground_truths = ground_truths
        self.candidates = candidates

    def run(self) -> dict[str, Any]:
        configure_runtime(self.args.device)
        from vllm import LLM, SamplingParams

        teacher_cfg = {
            "model": self.args.teacher,
            "logits_mode": "threshold",
            "math_token_prob_threshold": self.args.default_math,
            "high_confidence_token_prob_threshold":
                self.args.default_high_conf,
            "ordinary_token_prob_threshold": self.args.default_ordinary,
            "confidence_margin": self.args.default_margin,
            "default_enabled": False,
            "load_config_overrides": {"load_format": "auto"},
            "sampling_params_overrides": {
                "temperature": self.args.teacher_temperature,
                "top_p": self.args.teacher_top_p,
                "top_k": self.args.teacher_top_k,
            },
        }
        llm = LLM(
            model=self.args.student,
            load_format="auto",
            enable_sleep_mode=False,
            tensor_parallel_size=self.args.tensor_parallel_size,
            gpu_memory_utilization=self.args.gpu_mem_util,
            dtype="bfloat16",
            enforce_eager=True,
            max_model_len=self.args.max_model_len,
            max_num_seqs=max(self.args.batch_size, 1),
            disable_log_stats=True,
            trust_remote_code=True,
            enable_prefix_caching=False,
            teacher_config=teacher_cfg,
        )
        tokenizer = llm.get_tokenizer()
        prompts = [{
            "prompt_token_ids": prompt_token_ids(tokenizer, question,
                                                 self.args.system_prompt)
        } for question in self.questions]
        student_params = SamplingParams(
            temperature=self.args.temperature,
            max_tokens=self.args.max_tokens,
            extra_args={"teacher_enabled": False},
        )
        opd_params = SamplingParams(
            temperature=self.args.temperature,
            max_tokens=self.args.max_tokens,
            extra_args={"teacher_enabled": True},
        )
        baseline_outputs = llm.generate(prompts,
                                        sampling_params=student_params,
                                        use_tqdm=False)
        _, baseline_metrics = _score_outputs(self.rows, baseline_outputs,
                                             self.ground_truths)
        records = []
        for trial_id, params in enumerate(self.candidates):
            _set_thresholds(llm, params)
            outputs = llm.generate(prompts,
                                   sampling_params=opd_params,
                                   use_tqdm=False)
            _, metrics = _score_outputs(self.rows, outputs, self.ground_truths)
            records.append({
                "trial": trial_id,
                "params": params,
                "counts": _counts_from_metrics(metrics),
            })
        return {
            "baseline": _counts_from_metrics(baseline_metrics),
            "records": records,
        }


def _run_ray(args: argparse.Namespace, rows: list[dict[str, Any]],
             questions: list[str], ground_truths: list[str],
             candidates: list[dict[str, float]]) -> None:
    import ray

    if not ray.is_initialized():
        ray.init(address=args.ray_address)
    worker_count = max(int(args.data_parallel_size), 1)
    shards = []
    for rank in range(worker_count):
        indices = list(range(rank, len(rows), worker_count))
        shards.append((
            [rows[i] for i in indices],
            [questions[i] for i in indices],
            [ground_truths[i] for i in indices],
        ))
    remote_cls = ray.remote(num_gpus=args.gpus_per_worker)(
        ThresholdSearchWorker)
    workers = [
        remote_cls.remote(vars(args), shard_rows, shard_questions,
                          shard_ground_truths, candidates)
        for shard_rows, shard_questions, shard_ground_truths in shards
        if shard_rows
    ]
    print(
        f"Running {len(candidates)} trials with DP={len(workers)} "
        f"and TP={args.tensor_parallel_size} "
        f"({args.gpus_per_worker:g} GPU(s)/worker, "
        f"{len(workers) * args.gpus_per_worker:g} GPU(s) reserved) "
        f"on device={args.device}...")
    partials = ray.get([worker.run.remote() for worker in workers])

    baseline_counts: dict[str, float] = {}
    trial_counts: dict[int, dict[str, float]] = {}
    trial_params: dict[int, dict[str, float]] = {}
    for partial in partials:
        _add_counts(baseline_counts, partial["baseline"])
        for item in partial["records"]:
            trial = int(item["trial"])
            trial_params[trial] = item["params"]
            trial_counts.setdefault(trial, {})
            _add_counts(trial_counts[trial], item["counts"])

    baseline = _metrics_from_counts(baseline_counts)
    baseline["config"] = "student_only"
    records = []
    for trial in sorted(trial_counts):
        metrics = _metrics_from_counts(trial_counts[trial])
        params = trial_params[trial]
        objective = (
            metrics["accuracy"]
            - args.objective_teacher_penalty * metrics["teacher_ratio"])
        records.append({
            "trial": trial,
            **params,
            **metrics,
            "objective": objective,
        })
        print(
            f"[{trial:03d}] acc={metrics['accuracy']:.3f} "
            f"teacher={metrics['teacher_ratio']:.3f} "
            f"m={params['math']} h={params['high_conf']} "
            f"o={params['ordinary']} margin={params['margin']}")

    out_dir = Path(args.output_dir)
    _write_search_outputs(out_dir, records, baseline, {}, args)
    print("\nBest:")
    print(json.dumps(records[0] if records else {}, ensure_ascii=False,
                     indent=2))
    print(f"Wrote {out_dir / 'index.html'}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--question-field", default=None)
    parser.add_argument("--ground-truth-field", default=None)
    parser.add_argument("--device", choices=("auto", "cuda", "npu"),
                        default="auto")
    parser.add_argument("--runner", choices=("local", "ray"),
                        default="local")
    parser.add_argument("--ray-address", default=None)
    parser.add_argument("--data-parallel-size", "--dp", dest="data_parallel_size",
                        type=int, default=1,
                        help="Ray data-parallel worker count. Each worker "
                             "runs one vLLM engine over a dataset shard.")
    parser.add_argument("--num-workers", dest="data_parallel_size", type=int,
                        help=argparse.SUPPRESS)
    parser.add_argument("--gpus-per-worker", type=float, default=None,
                        help="GPU resources reserved for each Ray worker. "
                             "Defaults to tensor_parallel_size on CUDA.")
    parser.add_argument("--student", default="/root/models/Qwen3-0.6B")
    parser.add_argument("--teacher", default="/root/models/Qwen3-8B")
    parser.add_argument("--output-dir", default="runs/threshold_search")
    parser.add_argument("--limit", type=int, default=32)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-model-len", type=int, default=16384)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--tensor-parallel-size", type=int, default=2)
    parser.add_argument("--gpu-mem-util", type=float, default=0.90)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--teacher-temperature", type=float, default=0.0)
    parser.add_argument("--teacher-top-p", type=float, default=1.0)
    parser.add_argument("--teacher-top-k", type=int, default=-1)
    parser.add_argument("--system-prompt", default=DEFAULT_SYSTEM_PROMPT)
    parser.add_argument("--search-mode", choices=("random", "grid"),
                        default="random")
    parser.add_argument("--budget", type=int, default=48)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--objective-teacher-penalty", type=float,
                        default=0.02)
    parser.add_argument("--math-grid",
                        default="0,0.1,0.2,0.3,0.5,0.7,1.0")
    parser.add_argument("--high-conf-grid",
                        default="0,0.01,0.05,0.1,0.15,0.25,0.4")
    parser.add_argument("--ordinary-grid",
                        default="0,1e-6,1e-5,1e-4,1e-3")
    parser.add_argument("--margin-grid",
                        default="0,0.2,0.4,0.6,0.8")
    parser.add_argument("--default-math", type=float, default=0.50)
    parser.add_argument("--default-high-conf", type=float, default=0.15)
    parser.add_argument("--default-ordinary", type=float, default=0.0001)
    parser.add_argument("--default-margin", type=float, default=0.40)
    args = parser.parse_args()

    args.device = configure_runtime(args.device)
    if args.gpus_per_worker is None:
        args.gpus_per_worker = (
            float(args.tensor_parallel_size)
            if args.runner == "ray" and args.device == "cuda" else 0.0)
    if (args.runner == "ray" and args.device == "cuda"
            and args.gpus_per_worker < args.tensor_parallel_size):
        raise ValueError("--gpus-per-worker must be >= --tensor-parallel-size "
                         "so each Ray DP worker can create a native vLLM "
                         "TP engine.")

    rows = load_rows(Path(args.dataset))
    rows = rows[args.offset:args.offset + args.limit]
    questions = [pick_question(row, args.question_field) for row in rows]
    ground_truths = [
        pick_ground_truth(row, args.ground_truth_field) for row in rows
    ]
    candidates = _candidate_params(args)

    if args.runner == "ray":
        _run_ray(args, rows, questions, ground_truths, candidates)
        return

    from vllm import LLM, SamplingParams

    teacher_cfg = {
        "model": args.teacher,
        "logits_mode": "threshold",
        "math_token_prob_threshold": args.default_math,
        "high_confidence_token_prob_threshold": args.default_high_conf,
        "ordinary_token_prob_threshold": args.default_ordinary,
        "confidence_margin": args.default_margin,
        "default_enabled": False,
        "load_config_overrides": {"load_format": "auto"},
        "sampling_params_overrides": {
            "temperature": args.teacher_temperature,
            "top_p": args.teacher_top_p,
            "top_k": args.teacher_top_k,
        },
    }
    llm = LLM(
        model=args.student,
        load_format="auto",
        enable_sleep_mode=False,
        tensor_parallel_size=args.tensor_parallel_size,
        gpu_memory_utilization=args.gpu_mem_util,
        dtype="bfloat16",
        enforce_eager=True,
        max_model_len=args.max_model_len,
        max_num_seqs=max(args.batch_size, 1),
        disable_log_stats=True,
        trust_remote_code=True,
        enable_prefix_caching=False,
        teacher_config=teacher_cfg,
    )
    tokenizer = llm.get_tokenizer()
    prompts = [{
        "prompt_token_ids": prompt_token_ids(tokenizer, question,
                                             args.system_prompt)
    } for question in questions]

    student_params = SamplingParams(
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        extra_args={"teacher_enabled": False},
    )
    opd_params = SamplingParams(
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        extra_args={"teacher_enabled": True},
    )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    baseline_outputs = llm.generate(prompts,
                                    sampling_params=student_params,
                                    use_tqdm=False)
    baseline_samples, baseline = _score_outputs(rows, baseline_outputs,
                                                ground_truths)
    baseline["config"] = "student_only"

    records = []
    sample_details: dict[str, list[dict[str, Any]]] = {
        "student_only": baseline_samples
    }
    print(f"Running {len(candidates)} threshold trials...")
    for trial_id, params in enumerate(candidates):
        _set_thresholds(llm, params)
        outputs = llm.generate(prompts,
                               sampling_params=opd_params,
                               use_tqdm=False)
        samples, metrics = _score_outputs(rows, outputs, ground_truths)
        objective = (
            metrics["accuracy"]
            - args.objective_teacher_penalty * metrics["teacher_ratio"])
        record = {
            "trial": trial_id,
            **params,
            **metrics,
            "objective": objective,
        }
        records.append(record)
        sample_details[str(trial_id)] = samples
        print(
            f"[{trial_id:03d}] acc={metrics['accuracy']:.3f} "
            f"teacher={metrics['teacher_ratio']:.3f} "
            f"m={params['math']} h={params['high_conf']} "
            f"o={params['ordinary']} margin={params['margin']}")

    records.sort(key=lambda row: (-row["accuracy"], row["teacher_ratio"],
                                  -row["objective"]))
    for rank, row in enumerate(records, start=1):
        row["rank"] = rank
    pareto = _pareto_front(records)

    fieldnames = [
        "rank", "trial", "objective", "accuracy", "correct", "num_samples",
        "teacher_ratio", "teacher_tokens", "total_tokens",
        "teacher_touched_ratio", "teacher_touched_samples", "math",
        "high_conf", "ordinary", "margin",
    ]
    with (out_dir / "results.csv").open("w", encoding="utf-8",
                                         newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in records:
            writer.writerow({key: row.get(key) for key in fieldnames})
    (out_dir / "results.json").write_text(
        json.dumps({
            "baseline": baseline,
            "best": records[0] if records else None,
            "pareto": pareto,
            "records": records,
            "samples": sample_details,
        },
                   ensure_ascii=False,
                   indent=2),
        encoding="utf-8",
    )
    _write_html(out_dir / "index.html", records, pareto, baseline, args)
    print("\nBest:")
    print(json.dumps(records[0] if records else {}, ensure_ascii=False,
                     indent=2))
    print(f"Wrote {out_dir / 'index.html'}")


if __name__ == "__main__":
    main()
