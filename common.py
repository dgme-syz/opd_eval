from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]

DEFAULT_SYSTEM_PROMPT = (
    "You are a careful math assistant. Show the key steps and give the "
    "final answer clearly.")


def resolve_device(device: str) -> str:
    if device != "auto":
        return device
    return "npu" if os.environ.get("ASCEND_RT_VISIBLE_DEVICES") else "cuda"


def configure_runtime(device: str) -> str:
    device = resolve_device(device)
    for repo in ("opd_verl", "vllm"):
        path = ROOT / repo
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    os.environ.setdefault("VLLM_USE_V1", "1")
    if device == "npu":
        path = ROOT / "vllm-ascend"
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
        os.environ.setdefault("VLLM_ASCEND_ENABLE_NZ", "0")
    else:
        # Prevent a pip-installed or locally visible Ascend plugin from
        # registering itself in CUDA-only runs.
        os.environ.setdefault("VLLM_PLUGINS", "")
    return device


def load_rows(path: Path) -> list[dict[str, Any]]:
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


def question_text(value: Any) -> str | None:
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
            return question_text(value.get("content"))
        for key in ("question", "problem", "prompt", "query", "input",
                    "instruction", "content", "text"):
            if key in value:
                text = question_text(value.get(key))
                if text:
                    return text
        return None
    if isinstance(value, (list, tuple)):
        user_texts = []
        other_texts = []
        for item in value:
            if isinstance(item, dict):
                role = str(item.get("role", "")).lower()
                text = question_text(item)
                if text and role in {"user", "human"}:
                    user_texts.append(text)
                elif text:
                    other_texts.append(text)
            else:
                text = question_text(item)
                if text:
                    other_texts.append(text)
        texts = user_texts or other_texts
        return "\n".join(texts) if texts else None
    return None


def pick_question(row: dict[str, Any], field: str | None) -> str:
    if field:
        value = row.get(field)
        if value is None:
            raise KeyError(f"Question field {field!r} missing from row.")
        text = question_text(value)
        if text is None:
            raise ValueError(f"Question field {field!r} is empty.")
        return text
    for key in ("question", "problem", "prompt", "query", "input",
                "instruction", "text"):
        text = question_text(row.get(key))
        if text:
            return text
    for value in row.values():
        text = question_text(value)
        if text:
            return text
    raise ValueError("Could not infer question field for row.")


def answer_text(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        text = value.strip()
        return text or None
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, dict):
        for key in ("ground_truth", "answer", "target", "solution",
                    "content", "text"):
            if value.get(key) is not None:
                text = answer_text(value.get(key))
                if text:
                    return text
        return None
    if isinstance(value, (list, tuple)):
        texts = [answer_text(item) for item in value]
        texts = [text for text in texts if text]
        if len(texts) == 1:
            return texts[0]
        return "\n".join(texts) if texts else None
    return str(value)


def pick_ground_truth(row: dict[str, Any], field: str | None) -> str:
    if field:
        text = answer_text(row.get(field))
        if text:
            return text
        raise KeyError(f"Ground-truth field {field!r} is missing or empty.")
    reward_model = row.get("reward_model")
    if isinstance(reward_model, dict):
        text = answer_text(reward_model.get("ground_truth"))
        if text:
            return text
    for key in ("ground_truth", "target", "answer", "solution"):
        text = answer_text(row.get(key))
        if text:
            return text
    raise ValueError("Could not infer ground-truth field for row.")


def prompt_token_ids(tokenizer: Any, question: str,
                     system_prompt: str) -> list[int]:
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": question},
    ]
    return list(
        tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
        ))


def teacher_mask(sample: Any, token_ids: list[int]) -> list[bool]:
    mask = list(getattr(sample, "teacher_used_token_mask", None)
                or [False] * len(token_ids))
    if len(mask) < len(token_ids):
        mask.extend([False] * (len(token_ids) - len(mask)))
    return mask[:len(token_ids)]
