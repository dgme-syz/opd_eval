#!/usr/bin/env python3
"""Compare student-only and OPD threshold generation on a dataset.

The script intentionally mirrors the vllm-ascend single-question comparison
defaults so offline inspection and verl training use the same teacher routing
thresholds.
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import os
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Iterable

from common import configure_runtime

_pre_parser = argparse.ArgumentParser(add_help=False)
_pre_parser.add_argument("--device", choices=("auto", "cuda", "npu"),
                         default=os.environ.get("OPD_EVAL_DEVICE", "auto"))
_pre_args, _ = _pre_parser.parse_known_args()
configure_runtime(_pre_args.device)

from vllm import LLM, SamplingParams


DEFAULT_SYSTEM_PROMPT = (
    "You are a careful math assistant. Show the key steps and give the "
    "final answer clearly.")


def _load_rows(path: Path) -> list[dict[str, Any]]:
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        rows = []
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        return rows
    if suffix == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, list):
            return [dict(row) for row in data]
        if isinstance(data, dict):
            for value in data.values():
                if isinstance(value, list):
                    return [dict(row) for row in value]
        raise ValueError(f"Cannot find a list of rows in {path}")
    if suffix == ".csv":
        with path.open("r", encoding="utf-8", newline="") as f:
            return [dict(row) for row in csv.DictReader(f)]
    if suffix in {".parquet", ".pq"}:
        import pandas as pd

        return pd.read_parquet(path).to_dict(orient="records")
    raise ValueError(f"Unsupported dataset suffix: {path.suffix}")


def _question_text(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        text = value.strip()
        return text or None
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, dict):
        role = str(value.get("role", "")).lower()
        if role in {"user", "human"} and value.get("content") is not None:
            return _question_text(value.get("content"))
        for key in ("question", "problem", "prompt", "query", "input",
                    "instruction", "content", "text"):
            if key in value:
                text = _question_text(value.get(key))
                if text:
                    return text
        return None
    if isinstance(value, (list, tuple)):
        user_texts = []
        other_texts = []
        for item in value:
            if isinstance(item, dict):
                role = str(item.get("role", "")).lower()
                text = _question_text(item)
                if text and role in {"user", "human"}:
                    user_texts.append(text)
                elif text:
                    other_texts.append(text)
            else:
                text = _question_text(item)
                if text:
                    other_texts.append(text)
        texts = user_texts or other_texts
        return "\n".join(texts) if texts else None
    return None


def _pick_question(row: dict[str, Any], field: str | None) -> str:
    if field:
        value = row.get(field)
        if value is None:
            raise KeyError(f"Question field {field!r} missing from row.")
        text = _question_text(value)
        if text is None:
            raise ValueError(f"Question field {field!r} is empty.")
        return text
    candidates = (
        "question", "problem", "prompt", "query", "input", "instruction",
        "text")
    for key in candidates:
        text = _question_text(row.get(key))
        if text:
            return text
    for value in row.values():
        text = _question_text(value)
        if text:
            return text
    raise ValueError("Could not infer question field for row.")


def _messages(question: str, system_prompt: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": question},
    ]


def _prompt_token_ids(tokenizer: Any, question: str,
                      system_prompt: str) -> list[int]:
    return list(
        tokenizer.apply_chat_template(
            _messages(question, system_prompt),
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
        ))


def _decode_pieces(tokenizer: Any, token_ids: Iterable[int]) -> list[str]:
    pieces = []
    for token_id in token_ids:
        pieces.append(tokenizer.decode([int(token_id)],
                                       skip_special_tokens=False))
    return pieces


def _highlight_teacher_html(tokenizer: Any, token_ids: list[int],
                            mask: list[bool]) -> str:
    pieces = _decode_pieces(tokenizer, token_ids)
    out = []
    in_teacher = False
    for piece, used_teacher in zip(pieces, mask):
        if used_teacher and not in_teacher:
            out.append('<span class="teacher">')
            in_teacher = True
        elif not used_teacher and in_teacher:
            out.append("</span>")
            in_teacher = False
        out.append(html.escape(piece))
    if in_teacher:
        out.append("</span>")
    return "".join(out)


def _highlight_teacher_md(tokenizer: Any, token_ids: list[int],
                          mask: list[bool]) -> str:
    pieces = _decode_pieces(tokenizer, token_ids)
    out = []
    in_teacher = False
    for piece, used_teacher in zip(pieces, mask):
        if used_teacher and not in_teacher:
            out.append("【T:")
            in_teacher = True
        elif not used_teacher and in_teacher:
            out.append("】")
            in_teacher = False
        out.append(piece)
    if in_teacher:
        out.append("】")
    return "".join(out)


def _word_diff_html(left: str, right: str) -> str:
    left_words = left.split()
    right_words = right.split()
    matcher = SequenceMatcher(a=left_words, b=right_words)
    out = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        words = right_words[j1:j2]
        escaped = html.escape(" ".join(words))
        if not escaped:
            continue
        if tag == "equal":
            out.append(escaped)
        elif tag == "insert":
            out.append(f'<span class="ins">{escaped}</span>')
        elif tag == "replace":
            out.append(f'<span class="rep">{escaped}</span>')
        elif tag == "delete":
            continue
    return " ".join(out)


def _teacher_mask(sample: Any, token_ids: list[int]) -> list[bool]:
    mask = list(getattr(sample, "teacher_used_token_mask", None)
                or [False] * len(token_ids))
    if len(mask) < len(token_ids):
        mask.extend([False] * (len(token_ids) - len(mask)))
    return mask[:len(token_ids)]


def _write_sample_markdown(path: Path, question: str, student_text: str,
                           opd_md: str, stats: dict[str, Any]) -> None:
    path.write_text(
        "\n".join([
            f"# Sample {stats['index']}",
            "",
            "## Question",
            "",
            question,
            "",
            "## Student Only",
            "",
            student_text.strip(),
            "",
            "## Student + Teacher OPD",
            "",
            opd_md.strip(),
            "",
            "## Replacement Summary",
            "",
            f"- teacher_tokens: {stats['teacher_tokens']}",
            f"- total_tokens: {stats['total_tokens']}",
            f"- teacher_ratio: {stats['teacher_ratio']:.4f}",
        ]),
        encoding="utf-8",
    )


def _write_index(path: Path, rows: list[dict[str, Any]],
                 summary: dict[str, Any]) -> None:
    cards = []
    for row in rows:
        cards.append(f"""
<section class="sample">
  <h2>Sample {row['index']}</h2>
  <p class="summary">teacher {row['teacher_tokens']}/{row['total_tokens']}
  tokens ({row['teacher_ratio']:.1%})</p>
  <details><summary>Question</summary><pre>{html.escape(row['question'])}</pre></details>
  <div class="grid">
    <div><h3>Student Only</h3><pre>{html.escape(row['student_text'])}</pre></div>
    <div><h3>OPD Threshold</h3><pre>{row['opd_highlighted_html']}</pre></div>
  </div>
  <h3>OPD Diff Against Student</h3>
  <p class="diff">{row['diff_html']}</p>
</section>
""")
    path.write_text(f"""<!doctype html>
<html>
<head>
<meta charset="utf-8">
<title>OPD Rollout Comparison</title>
<style>
body {{ font-family: sans-serif; margin: 24px; line-height: 1.45; }}
.top {{ padding: 16px; border: 1px solid #ddd; margin-bottom: 20px; }}
.sample {{ border-top: 1px solid #ddd; padding: 18px 0; }}
.grid {{ display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 16px; }}
pre {{ white-space: pre-wrap; word-break: break-word; background: #fafafa; padding: 12px; }}
.teacher {{ background: #ffe08a; border-bottom: 2px solid #d49700; }}
.ins {{ background: #d8f5d1; }}
.rep {{ background: #ffe1e1; }}
.summary {{ color: #555; }}
@media (max-width: 900px) {{ .grid {{ grid-template-columns: 1fr; }} }}
</style>
</head>
<body>
<div class="top">
<h1>OPD Rollout Comparison</h1>
<p>Total teacher replacement: {summary['teacher_tokens']}/{summary['total_tokens']}
tokens ({summary['teacher_ratio']:.2%}); touched samples:
{summary['teacher_touched_samples']}/{summary['num_samples']}.</p>
</div>
{''.join(cards)}
</body>
</html>
""",
                    encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--question-field", default=None)
    parser.add_argument("--device", choices=("auto", "cuda", "npu"),
                        default=_pre_args.device)
    parser.add_argument("--student", default="/root/models/Qwen3-0.6B")
    parser.add_argument("--teacher", default="/root/models/Qwen3-8B")
    parser.add_argument("--output-dir", default="runs/opd_compare")
    parser.add_argument("--limit", type=int, default=64)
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
    parser.add_argument("--math-threshold", type=float, default=0.50)
    parser.add_argument("--high-conf-threshold", type=float, default=0.15)
    parser.add_argument("--ordinary-threshold", type=float, default=0.0001)
    parser.add_argument("--confidence-margin", type=float, default=0.40)
    parser.add_argument("--system-prompt", default=DEFAULT_SYSTEM_PROMPT)
    args = parser.parse_args()

    os.environ.setdefault("VLLM_USE_V1", "1")
    os.environ.setdefault("VLLM_ASCEND_ENABLE_NZ", "0")

    rows = _load_rows(Path(args.dataset))
    rows = rows[args.offset:args.offset + args.limit]
    questions = [_pick_question(row, args.question_field) for row in rows]

    teacher_cfg = {
        "model": args.teacher,
        "logits_mode": "threshold",
        "math_token_prob_threshold": args.math_threshold,
        "high_confidence_token_prob_threshold": args.high_conf_threshold,
        "ordinary_token_prob_threshold": args.ordinary_threshold,
        "confidence_margin": args.confidence_margin,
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
        "prompt_token_ids": _prompt_token_ids(tokenizer, q, args.system_prompt)
    } for q in questions]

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
    samples_dir = out_dir / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)

    records = []
    total_teacher = 0
    total_tokens = 0
    touched = 0
    for start in range(0, len(prompts), args.batch_size):
        batch_prompts = prompts[start:start + args.batch_size]
        batch_questions = questions[start:start + args.batch_size]
        student_outs = llm.generate(batch_prompts, sampling_params=student_params,
                                    use_tqdm=False)
        opd_outs = llm.generate(batch_prompts, sampling_params=opd_params,
                                use_tqdm=False)
        for local_idx, (question, student_req, opd_req) in enumerate(
                zip(batch_questions, student_outs, opd_outs)):
            index = args.offset + start + local_idx
            student_sample = student_req.outputs[0]
            opd_sample = opd_req.outputs[0]
            opd_token_ids = list(opd_sample.token_ids)
            mask = _teacher_mask(opd_sample, opd_token_ids)
            teacher_count = sum(1 for value in mask if value)
            token_count = len(opd_token_ids)
            total_teacher += teacher_count
            total_tokens += token_count
            touched += int(teacher_count > 0)
            ratio = teacher_count / token_count if token_count else 0.0
            opd_html = _highlight_teacher_html(tokenizer, opd_token_ids, mask)
            opd_md = _highlight_teacher_md(tokenizer, opd_token_ids, mask)
            student_text = student_sample.text or ""
            opd_text = opd_sample.text or ""
            record = {
                "index": index,
                "question": question,
                "student_text": student_text,
                "opd_text": opd_text,
                "opd_highlighted_html": opd_html,
                "diff_html": _word_diff_html(student_text, opd_text),
                "teacher_tokens": teacher_count,
                "total_tokens": token_count,
                "teacher_ratio": ratio,
            }
            records.append(record)
            _write_sample_markdown(
                samples_dir / f"sample_{index:05d}.md",
                question,
                student_text,
                opd_md,
                record,
            )

    summary = {
        "num_samples": len(records),
        "teacher_touched_samples": touched,
        "teacher_tokens": total_teacher,
        "total_tokens": total_tokens,
        "teacher_ratio": total_teacher / total_tokens if total_tokens else 0.0,
        "thresholds": {
            "math": args.math_threshold,
            "high_confidence": args.high_conf_threshold,
            "ordinary": args.ordinary_threshold,
            "confidence_margin": args.confidence_margin,
        },
    }
    (out_dir / "summary.json").write_text(
        json.dumps({"summary": summary, "samples": records},
                   ensure_ascii=False,
                   indent=2),
        encoding="utf-8",
    )
    _write_index(out_dir / "index.html", records, summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Wrote {out_dir / 'index.html'}")


if __name__ == "__main__":
    main()
