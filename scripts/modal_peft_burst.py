#!/usr/bin/env python3
import importlib.util
import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import modal


ROOT = Path("/Users/rajeshk/.openclaw/projects/slm")
DEFAULT_BASE_MODEL = "Qwen/Qwen2.5-3B-Instruct"
DEFAULT_APP_NAME = "slm-peft-burst"
DEFAULT_VOLUME = "slm-peft-adapters"

adapter_volume = modal.Volume.from_name(DEFAULT_VOLUME, create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch==2.3.1",
        "transformers==4.46.3",
        "accelerate==0.34.2",
        "peft==0.13.2",
        "datasets==2.21.0",
        "sentencepiece==0.2.0",
    )
)

app = modal.App(DEFAULT_APP_NAME)


def load_module(path: Path, module_name: str):
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load module: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def parse_json_no_duplicate_keys(raw: str):
    def hook(pairs):
        out = {}
        for k, v in pairs:
            if k in out:
                raise ValueError(f"duplicate key: {k}")
            out[k] = v
        return out

    return json.loads(raw, object_pairs_hook=hook)


class StrictParseError(ValueError):
    def __init__(self, code: str, detail: str):
        super().__init__(detail)
        self.code = code
        self.detail = detail


def parse_strict_json_object(raw: str, reject_trailing_text: bool = True) -> Dict[str, Any]:
    text = (raw or "").strip()
    if not text:
        raise StrictParseError("parse_empty_output", "model output is empty")
    if "```" in text:
        raise StrictParseError("parse_markdown_fence", "markdown fences are not allowed")

    try:
        obj = parse_json_no_duplicate_keys(text)
    except json.JSONDecodeError as exc:
        msg = str(exc.msg).lower()
        if "extra data" in msg:
            if reject_trailing_text:
                raise StrictParseError(
                    "parse_trailing_text",
                    f"output has trailing text after JSON object (line {exc.lineno}, col {exc.colno})",
                )
            prefix = text[: exc.pos].strip()
            if not prefix:
                raise StrictParseError(
                    "parse_invalid_json",
                    f"{exc.msg} (line {exc.lineno}, col {exc.colno})",
                )
            try:
                obj = parse_json_no_duplicate_keys(prefix)
            except ValueError as inner_exc:
                detail = str(inner_exc)
                if detail.startswith("duplicate key:"):
                    raise StrictParseError("parse_duplicate_key", detail)
                raise StrictParseError("parse_invalid_json", detail)
            except Exception:
                raise StrictParseError(
                    "parse_invalid_json",
                    f"{exc.msg} (line {exc.lineno}, col {exc.colno})",
                )
            if not isinstance(obj, dict):
                raise StrictParseError("parse_non_object", "top-level JSON must be an object")
            return obj
        raise StrictParseError(
            "parse_invalid_json",
            f"{exc.msg} (line {exc.lineno}, col {exc.colno})",
        )
    except ValueError as exc:
        detail = str(exc)
        if detail.startswith("duplicate key:"):
            raise StrictParseError("parse_duplicate_key", detail)
        raise StrictParseError("parse_invalid_json", detail)

    if not isinstance(obj, dict):
        raise StrictParseError("parse_non_object", "top-level JSON must be an object")
    return obj


def extract_first_balanced_object(raw: str) -> Optional[str]:
    text = raw or ""
    start = text.find("{")
    if start < 0:
        return None

    in_string = False
    escape = False
    depth = 0
    for idx in range(start, len(text)):
        ch = text[idx]
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue

        if ch == '"':
            in_string = True
            continue
        if ch == "{":
            depth += 1
            continue
        if ch == "}":
            depth -= 1
            if depth == 0:
                return text[start : idx + 1]
    return None


def decision_signature(obj: Dict[str, Any]) -> Tuple[Any, ...]:
    actions = obj.get("actions")
    if not isinstance(actions, list):
        return tuple()
    sig: List[Tuple[Any, Any, Any]] = []
    for action in actions:
        if not isinstance(action, dict):
            continue
        sig.append((action.get("day"), action.get("channel"), action.get("tone")))
    return tuple(sig)


def try_format_only_repair(raw: str, reject_trailing_text: bool = True) -> Dict[str, Any]:
    stripped = (raw or "").strip()
    if not stripped:
        return {
            "ok": False,
            "repaired_text": "",
            "output_json": None,
            "error_code": "repair_no_content",
            "error_detail": "output empty; nothing to repair",
        }

    without_fences = "\n".join(
        line for line in stripped.splitlines() if not line.strip().startswith("```")
    ).strip()
    candidate = extract_first_balanced_object(without_fences)
    if candidate is None:
        return {
            "ok": False,
            "repaired_text": "",
            "output_json": None,
            "error_code": "repair_no_json_object",
            "error_detail": "no decodable JSON object found",
        }

    repaired_text = candidate.strip()

    try:
        repaired_obj = parse_strict_json_object(repaired_text, reject_trailing_text=reject_trailing_text)
    except StrictParseError as exc:
        return {
            "ok": False,
            "repaired_text": repaired_text,
            "output_json": None,
            "error_code": exc.code,
            "error_detail": exc.detail,
        }

    # Invariant: repair must not alter strategy decision fields.
    try:
        candidate_obj = parse_json_no_duplicate_keys(candidate)
        if isinstance(candidate_obj, dict):
            if decision_signature(candidate_obj) != decision_signature(repaired_obj):
                return {
                    "ok": False,
                    "repaired_text": repaired_text,
                    "output_json": None,
                    "error_code": "repair_changed_decision_fields",
                    "error_detail": "format repair changed decision fields",
                }
    except Exception:
        # If the candidate cannot be parsed before normalization, keep repaired parse result.
        pass

    return {
        "ok": True,
        "repaired_text": repaired_text,
        "output_json": repaired_obj,
        "error_code": "",
        "error_detail": "",
    }


def has_complete_json_object(raw: str) -> bool:
    text = raw or ""
    start = text.find("{")
    if start < 0:
        return False

    in_string = False
    escape = False
    depth = 0
    for idx in range(start, len(text)):
        ch = text[idx]
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue

        if ch == '"':
            in_string = True
            continue
        if ch == "{":
            depth += 1
            continue
        if ch == "}":
            depth -= 1
            if depth == 0:
                # Stop at first complete object to discourage trailing chatter.
                return True
    return False


def adaptive_token_cap(campaign_period_days: int) -> int:
    if campaign_period_days <= 5:
        return 450
    if campaign_period_days <= 10:
        return 550
    if campaign_period_days <= 15:
        return 650
    return 850


def next_retry_token_cap(current_cap: int, initial_cap: int, last_error_code: str) -> int:
    parse_like_errors = {
        "parse_empty_output",
        "parse_markdown_fence",
        "parse_invalid_json",
        "parse_trailing_text",
        "repair_no_json_object",
        "repair_no_content",
    }
    if last_error_code in parse_like_errors:
        return max(current_cap, initial_cap)
    return current_cap


def normalize_input_case(row: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
    if "input" in row and isinstance(row["input"], dict):
        case_id = str(row.get("case_id", "UNKNOWN"))
        inp = row["input"]
    else:
        case_id = str(row.get("case_id", "UNKNOWN"))
        inp = {
            "dpd_min": row.get("dpd_min"),
            "dpd_max": row.get("dpd_max"),
            "campaign_period_days": row.get("campaign_period_days"),
            "more_information": row.get("more_information", ""),
        }
    return case_id, inp


def load_cases(dataset_file: Path, case_ids: Optional[List[str]]) -> List[Dict[str, Any]]:
    data = json.loads(dataset_file.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError("Dataset JSON must be an array")

    rows: List[Dict[str, Any]] = []
    wanted = set(case_ids) if case_ids else None
    for row in data:
        if not isinstance(row, dict):
            continue
        case_id, inp = normalize_input_case(row)
        if wanted is not None and case_id not in wanted:
            continue
        rows.append({"case_id": case_id, "input": inp})

    if wanted is not None:
        missing = [cid for cid in case_ids if cid not in {r["case_id"] for r in rows}]
        if missing:
            raise ValueError(f"Missing case IDs: {', '.join(missing)}")
        rows = sorted(rows, key=lambda r: case_ids.index(r["case_id"]))
    return rows


def load_prompt_completion_rows(path: Path) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            prompt = str(row.get("prompt", "")).strip()
            completion = str(row.get("completion", "")).strip()
            if prompt and completion:
                rows.append({"prompt": prompt, "completion": completion})
    if not rows:
        raise ValueError(f"No prompt/completion rows found in {path}")
    return rows


def build_concise_prompt(input_payload: Dict[str, Any]) -> str:
    return (
        "You are a digital communication strategist for debt collection campaigns.\n"
        "Return exactly one JSON object only. No markdown. No prose. No leading or trailing text.\n"
        "Segment classification rule: pre-due applies only when dpd_min=0 and dpd_max=0.\n"
        "If dpd_min>0 or dpd_max>0, do not describe the segment as pre-due anywhere in the output.\n"
        "Top-level keys must be exactly: strategy_reasoning, actions.\n"
        "strategy_reasoning must be an array with 3 to 5 short strings.\n"
        "actions must be an array of objects with exactly keys: day, channel, tone, reasoning.\n"
        "Allowed channel enum (exact casing): Email | SMS | WhatsApp | AI Call.\n"
        "Allowed tone enum (exact casing): Soft | Moderate | Persuasive | Firm | Urgent | Legal.\n"
        "reasoning must be an object with exactly keys: dpd_basis, tone_basis, channel_basis, timing_basis.\n"
        "All reasoning fields must be non-empty short sentences.\n"
        "Keep message days staggered across campaign duration and respect policy constraints.\n\n"
        "Input JSON:\n"
        f"{json.dumps(input_payload, ensure_ascii=True)}\n\n"
        "Output JSON:"
    )


def has_past_defaulter_signal(more_information: str) -> bool:
    text = (more_information or "").lower()
    markers = [
        "past delinquency",
        "past defaulter",
        "past default",
        "defaulted in the past",
        "history of default",
        "prior default",
        "default history",
    ]
    return any(m in text for m in markers)


def extract_actions(output_json: Optional[Dict[str, Any]]) -> List[Dict[str, Any]]:
    if not isinstance(output_json, dict):
        return []
    actions = output_json.get("actions")
    if not isinstance(actions, list):
        return []
    return [a for a in actions if isinstance(a, dict)]


@app.function(
    image=image,
    gpu="L4",
    timeout=7200,
    volumes={"/root/adapters": adapter_volume},
)
def train_and_generate_remote(
    train_rows: List[Dict[str, str]],
    eval_requests: List[Dict[str, Any]],
    base_model: str,
    run_label: str,
    max_steps: int,
    learning_rate: float,
    lora_r: int,
    lora_alpha: int,
    lora_dropout: float,
    eval_max_new_tokens: int,
    train_max_len: int,
    candidate_count_k: int,
    sampling_profile: str,
) -> Dict[str, Any]:
    import hashlib
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        StoppingCriteria,
        StoppingCriteriaList,
        Trainer,
        TrainingArguments,
    )

    tokenizer = AutoTokenizer.from_pretrained(base_model, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        torch_dtype=torch.float16,
        device_map="auto",
    )

    lora_cfg = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)

    max_len = train_max_len

    class PromptCompletionDataset(torch.utils.data.Dataset):
        def __init__(self, rows):
            self.items = []
            for row in rows:
                prompt = row["prompt"]
                completion = row["completion"]
                full_text = f"{prompt}\n{completion}"
                full_tokens = tokenizer(full_text, truncation=True, max_length=max_len, add_special_tokens=True)
                prompt_tokens = tokenizer(prompt + "\n", truncation=True, max_length=max_len, add_special_tokens=False)

                input_ids = full_tokens["input_ids"]
                attention_mask = full_tokens["attention_mask"]
                labels = input_ids.copy()
                prompt_len = min(len(prompt_tokens["input_ids"]), len(labels))
                for i in range(prompt_len):
                    labels[i] = -100

                self.items.append(
                    {
                        "input_ids": input_ids,
                        "attention_mask": attention_mask,
                        "labels": labels,
                    }
                )

        def __len__(self):
            return len(self.items)

        def __getitem__(self, idx):
            return self.items[idx]

    def collate(batch):
        max_batch_len = max(len(x["input_ids"]) for x in batch)
        input_ids, attention_mask, labels = [], [], []
        for x in batch:
            pad_len = max_batch_len - len(x["input_ids"])
            input_ids.append(x["input_ids"] + [tokenizer.pad_token_id] * pad_len)
            attention_mask.append(x["attention_mask"] + [0] * pad_len)
            labels.append(x["labels"] + [-100] * pad_len)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }

    train_ds = PromptCompletionDataset(train_rows)

    out_dir = Path(f"/tmp/{run_label}_trainer")
    out_dir.mkdir(parents=True, exist_ok=True)

    args = TrainingArguments(
        output_dir=str(out_dir),
        max_steps=max_steps,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,
        learning_rate=learning_rate,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        logging_steps=10,
        save_steps=max_steps,
        save_total_limit=1,
        bf16=False,
        fp16=True,
        report_to=[],
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        data_collator=collate,
    )

    started_train = time.time()
    trainer.train()
    train_elapsed_ms = int((time.time() - started_train) * 1000)

    adapter_dir = Path(f"/root/adapters/{run_label}")
    adapter_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))
    adapter_volume.commit()

    class JsonStopCriteria(StoppingCriteria):
        def __init__(self, tokenizer_obj, prompt_len: int):
            self.tokenizer_obj = tokenizer_obj
            self.prompt_len = prompt_len

        def __call__(self, input_ids, _scores, **_kwargs):
            generated_ids = input_ids[0][self.prompt_len :]
            text = self.tokenizer_obj.decode(generated_ids, skip_special_tokens=True)
            return has_complete_json_object(text)

    generations = []
    for item in eval_requests:
        case_id = str(item["case_id"])
        full_prompt = str(item["full_prompt"])
        per_case_cap = int(item.get("max_new_tokens") or eval_max_new_tokens or 0)
        if per_case_cap <= 0:
            per_case_cap = eval_max_new_tokens if eval_max_new_tokens > 0 else 500
        per_case_k = int(item.get("candidate_count_k") or candidate_count_k or 1)
        if per_case_k < 1:
            per_case_k = 1
        per_case_profile = str(item.get("sampling_profile") or sampling_profile or "deterministic").strip().lower()
        if per_case_profile not in {"deterministic", "explore"}:
            per_case_profile = "deterministic"
        attempt_no = int(item.get("attempt_no") or 1)
        seed_base = int(item.get("seed_base") or 20260331)

        candidates: List[Dict[str, Any]] = []
        for candidate_index in range(per_case_k):
            started = time.time()
            inputs = tokenizer(full_prompt, return_tensors="pt").to(model.device)
            stop_criteria = StoppingCriteriaList(
                [JsonStopCriteria(tokenizer, int(inputs["input_ids"].shape[1]))]
            )
            generate_kwargs: Dict[str, Any] = {
                "max_new_tokens": per_case_cap,
                "eos_token_id": tokenizer.eos_token_id,
                "pad_token_id": tokenizer.eos_token_id,
                "stopping_criteria": stop_criteria,
            }
            if per_case_profile == "explore":
                seed_material = f"{case_id}|{attempt_no}|{candidate_index}|{seed_base}"
                seed_value = int(hashlib.sha256(seed_material.encode("utf-8")).hexdigest()[:8], 16)
                torch.manual_seed(seed_value)
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(seed_value)
                generate_kwargs.update(
                    {
                        "do_sample": True,
                        "temperature": 0.7,
                        "top_p": 0.9,
                        "top_k": 40,
                    }
                )
            else:
                generate_kwargs["do_sample"] = False

            out = model.generate(**inputs, **generate_kwargs)
            new_tokens = out[0][inputs["input_ids"].shape[1] :]
            out_text = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
            elapsed_ms = int((time.time() - started) * 1000)
            candidates.append(
                {
                    "candidate_index": candidate_index,
                    "raw_output": out_text,
                    "elapsed_ms": elapsed_ms,
                    "tokens_out": int(new_tokens.shape[0]),
                    "max_new_tokens_used": per_case_cap,
                    "sampling_profile": per_case_profile,
                }
            )

        generations.append(
            {
                "case_id": case_id,
                "raw_output": candidates[0]["raw_output"] if candidates else "",
                "elapsed_ms": sum(c["elapsed_ms"] for c in candidates),
                "tokens_out": sum(c["tokens_out"] for c in candidates),
                "max_new_tokens_used": per_case_cap,
                "candidates": candidates,
            }
        )

    return {
        "train": {
            "train_rows": len(train_rows),
            "train_elapsed_ms": train_elapsed_ms,
            "base_model": base_model,
            "adapter_volume": DEFAULT_VOLUME,
            "adapter_volume_path": str(adapter_dir),
            "max_steps": max_steps,
            "learning_rate": learning_rate,
            "train_max_len": train_max_len,
        },
        "generations": generations,
    }


@app.function(
    image=image,
    gpu="L4",
    timeout=3600,
    volumes={"/root/adapters": adapter_volume},
)
def eval_only_remote(
    eval_requests: List[Dict[str, Any]],
    base_model: str,
    adapter_volume_path: str,
    eval_max_new_tokens: int,
    candidate_count_k: int,
    sampling_profile: str,
) -> Dict[str, Any]:
    import hashlib
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, StoppingCriteria, StoppingCriteriaList

    tokenizer = AutoTokenizer.from_pretrained(base_model, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base = AutoModelForCausalLM.from_pretrained(
        base_model,
        torch_dtype=torch.float16,
        device_map="auto",
    )
    model = PeftModel.from_pretrained(base, adapter_volume_path)

    class JsonStopCriteria(StoppingCriteria):
        def __init__(self, tokenizer_obj, prompt_len: int):
            self.tokenizer_obj = tokenizer_obj
            self.prompt_len = prompt_len

        def __call__(self, input_ids, _scores, **_kwargs):
            generated_ids = input_ids[0][self.prompt_len :]
            text = self.tokenizer_obj.decode(generated_ids, skip_special_tokens=True)
            return has_complete_json_object(text)

    generations = []
    for item in eval_requests:
        case_id = str(item["case_id"])
        full_prompt = str(item["full_prompt"])
        per_case_cap = int(item.get("max_new_tokens") or eval_max_new_tokens or 0)
        if per_case_cap <= 0:
            per_case_cap = eval_max_new_tokens if eval_max_new_tokens > 0 else 500
        per_case_k = int(item.get("candidate_count_k") or candidate_count_k or 1)
        if per_case_k < 1:
            per_case_k = 1
        per_case_profile = str(item.get("sampling_profile") or sampling_profile or "deterministic").strip().lower()
        if per_case_profile not in {"deterministic", "explore"}:
            per_case_profile = "deterministic"
        attempt_no = int(item.get("attempt_no") or 1)
        seed_base = int(item.get("seed_base") or 20260331)

        candidates: List[Dict[str, Any]] = []
        for candidate_index in range(per_case_k):
            started = time.time()
            inputs = tokenizer(full_prompt, return_tensors="pt").to(model.device)
            stop_criteria = StoppingCriteriaList(
                [JsonStopCriteria(tokenizer, int(inputs["input_ids"].shape[1]))]
            )
            generate_kwargs: Dict[str, Any] = {
                "max_new_tokens": per_case_cap,
                "eos_token_id": tokenizer.eos_token_id,
                "pad_token_id": tokenizer.eos_token_id,
                "stopping_criteria": stop_criteria,
            }
            if per_case_profile == "explore":
                seed_material = f"{case_id}|{attempt_no}|{candidate_index}|{seed_base}"
                seed_value = int(hashlib.sha256(seed_material.encode("utf-8")).hexdigest()[:8], 16)
                torch.manual_seed(seed_value)
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(seed_value)
                generate_kwargs.update(
                    {
                        "do_sample": True,
                        "temperature": 0.7,
                        "top_p": 0.9,
                        "top_k": 40,
                    }
                )
            else:
                generate_kwargs["do_sample"] = False

            out = model.generate(**inputs, **generate_kwargs)
            new_tokens = out[0][inputs["input_ids"].shape[1] :]
            out_text = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
            elapsed_ms = int((time.time() - started) * 1000)
            candidates.append(
                {
                    "candidate_index": candidate_index,
                    "raw_output": out_text,
                    "elapsed_ms": elapsed_ms,
                    "tokens_out": int(new_tokens.shape[0]),
                    "max_new_tokens_used": per_case_cap,
                    "sampling_profile": per_case_profile,
                }
            )

        generations.append(
            {
                "case_id": case_id,
                "raw_output": candidates[0]["raw_output"] if candidates else "",
                "elapsed_ms": sum(c["elapsed_ms"] for c in candidates),
                "tokens_out": sum(c["tokens_out"] for c in candidates),
                "max_new_tokens_used": per_case_cap,
                "candidates": candidates,
            }
        )

    return {
        "train": {
            "train_rows": 0,
            "train_elapsed_ms": 0,
            "base_model": base_model,
            "adapter_volume": DEFAULT_VOLUME,
            "adapter_volume_path": adapter_volume_path,
            "max_steps": 0,
            "learning_rate": 0.0,
        },
        "generations": generations,
    }


@app.local_entrypoint()
def main(
    mode: str = "train_eval",
    run_label: str = "modal_peft_predue_le5",
    train_jsonl: str = str(ROOT / "datasets" / "predue_le5_targeted" / "mlx_sft" / "train.jsonl"),
    freeze_eval_file: str = str(ROOT / "harness" / "frozen_phase1a_predue_max5_eval.json"),
    prompt_file: str = str(ROOT / "harness" / "locked_prompt_v1_fix2.txt"),
    prompt_mode: str = "long",
    output_root: str = str(ROOT / "outputs"),
    base_model: str = DEFAULT_BASE_MODEL,
    max_steps: int = 80,
    learning_rate: float = 1.0e-4,
    lora_r: int = 8,
    lora_alpha: int = 16,
    lora_dropout: float = 0.05,
    eval_max_new_tokens: int = 0,
    train_max_len: int = 2048,
    adapter_volume_path: str = "",
    max_attempts: int = 3,
    enable_repair: bool = True,
    strict_json_only: bool = True,
    reject_trailing_text: bool = True,
    candidate_count_k: int = 1,
    sampling_profile: str = "deterministic",
):
    started = time.time()

    dashboard = load_module(ROOT / "scripts" / "dashboard_server.py", "slm_dashboard")
    validator = load_module(ROOT / "scripts" / "validate_campaign_output.py", "slm_validator")

    prompt_mode = prompt_mode.strip().lower()
    if prompt_mode not in {"long", "concise"}:
        raise ValueError("prompt_mode must be one of: long, concise")
    mode = mode.strip().lower()
    if mode not in {"train_eval", "eval_only"}:
        raise ValueError("mode must be one of: train_eval, eval_only")
    if max_attempts < 1:
        max_attempts = 1
    if candidate_count_k < 1:
        candidate_count_k = 1
    sampling_profile = str(sampling_profile or "deterministic").strip().lower()
    if sampling_profile not in {"deterministic", "explore"}:
        sampling_profile = "deterministic"

    prompt_template = ""
    if prompt_mode == "long":
        prompt_template = Path(prompt_file).resolve().read_text(encoding="utf-8")

    train_rows: List[Dict[str, str]] = []
    if mode == "train_eval":
        train_rows = load_prompt_completion_rows(Path(train_jsonl).resolve())

    freeze_cfg = json.loads(Path(freeze_eval_file).resolve().read_text(encoding="utf-8"))
    eval_cases = load_cases(Path(freeze_cfg["dataset_file"]), freeze_cfg.get("case_ids"))

    manual_cap = int(eval_max_new_tokens) if int(eval_max_new_tokens) > 0 else 0
    eval_requests = []
    eval_inputs_by_id = {}
    case_state: Dict[str, Dict[str, Any]] = {}
    for item in eval_cases:
        case_id = item["case_id"]
        inp = item["input"]
        if prompt_mode == "concise":
            full_prompt = build_concise_prompt(inp)
        else:
            constraints = dashboard.derive_constraints(inp)
            full_prompt = dashboard.build_full_prompt(prompt_template, inp, constraints)
        campaign_days = int(inp.get("campaign_period_days", 0) or 0)
        token_cap = manual_cap if manual_cap > 0 else adaptive_token_cap(campaign_days)
        eval_requests.append(
            {
                "case_id": case_id,
                "full_prompt": full_prompt,
                "max_new_tokens": token_cap,
                "candidate_count_k": candidate_count_k,
                "sampling_profile": sampling_profile,
                "attempt_no": 1,
            }
        )
        eval_inputs_by_id[case_id] = inp
        case_state[case_id] = {
            "case_id": case_id,
            "input": inp,
            "base_prompt": full_prompt,
            "initial_max_new_tokens": token_cap,
            "current_prompt": full_prompt,
            "current_max_new_tokens": token_cap,
            "attempts_detail": [],
            "final_output_json": None,
            "raw_output": "",
            "errors": [],
            "contract_pass": False,
            "validator_pass": False,
            "status": "FAILURE",
            "failure_stage": "not_started",
            "attempts_used": 0,
            "last_error_code": "not_started",
            "last_error_detail": "generation not started",
            "repair_applied": False,
            "tokens_generated_total": 0,
            "elapsed_ms_total": 0,
            "candidate_metadata": None,
        }

    def build_stricter_prompt(base_prompt_text: str, last_error_code: str) -> str:
        return (
            f"{base_prompt_text}\n\n"
            "RETRY MODE (STRICTER)\n"
            "- Return exactly one JSON object only.\n"
            "- No markdown, no prose, no trailing text.\n"
            "- Start output with '{' and end with '}'.\n"
            "- Do not use placeholder tokens.\n"
            "- Do not emit duplicate keys.\n"
            "- Use only the exact enum casing required.\n"
            "- Do not output retry notes, diagnostics, or bullet points.\n"
            f"- Previous error code: {last_error_code}\n"
        )

    def evaluate_output(input_payload: Dict[str, Any], raw_output: str) -> Dict[str, Any]:
        if strict_json_only:
            try:
                parsed = parse_strict_json_object(
                    raw_output,
                    reject_trailing_text=reject_trailing_text,
                )
            except StrictParseError as exc:
                return {
                    "parse_ok": False,
                    "validate_ok": False,
                    "output_json": None,
                    "validator_errors": [],
                    "error_code": exc.code,
                    "error_detail": exc.detail,
                }
        else:
            try:
                parsed = parse_json_no_duplicate_keys((raw_output or "").strip())
                if not isinstance(parsed, dict):
                    raise ValueError("top-level JSON must be object")
            except Exception as exc:
                return {
                    "parse_ok": False,
                    "validate_ok": False,
                    "output_json": None,
                    "validator_errors": [],
                    "error_code": "parse_invalid_json",
                    "error_detail": str(exc),
                }

        validation_errors = validator.validate(input_payload, parsed)
        if validation_errors:
            return {
                "parse_ok": True,
                "validate_ok": False,
                "output_json": parsed,
                "validator_errors": validation_errors,
                "error_code": "validator_failed",
                "error_detail": validation_errors[0],
            }

        return {
            "parse_ok": True,
            "validate_ok": True,
            "output_json": parsed,
            "validator_errors": [],
            "error_code": "",
            "error_detail": "",
        }

    channel_cost = {"Email": 0.0, "SMS": 0.12, "WhatsApp": 0.18, "AI Call": 4.0}

    def candidate_features(input_payload: Dict[str, Any], output_json: Dict[str, Any]) -> Dict[str, Any]:
        actions = extract_actions(output_json)
        days = sorted(
            {int(a.get("day")) for a in actions if isinstance(a.get("day"), int)}
        )
        period = max(1, int(input_payload.get("campaign_period_days", 1) or 1))

        if len(days) >= 2:
            span = (days[-1] - days[0]) / max(1, period - 1)
            gaps = [days[i + 1] - days[i] for i in range(len(days) - 1)]
            consecutive_ratio = (
                sum(1 for g in gaps if g == 1) / len(gaps) if gaps else 0.0
            )
            cadence_quality = max(0.0, min(1.0, 0.65 * span + 0.35 * (1.0 - consecutive_ratio)))
        elif len(days) == 1:
            cadence_quality = 0.35
        else:
            cadence_quality = 0.0

        avg_cost = (
            sum(channel_cost.get(str(a.get("channel")), 4.0) for a in actions) / max(1, len(actions))
            if actions
            else 4.0
        )
        channel_cost_efficiency = max(0.0, min(1.0, 1.0 - (avg_cost / 4.0)))

        signature = {
            (a.get("day"), a.get("channel"), a.get("tone"))
            for a in actions
            if isinstance(a, dict)
        }
        return {
            "cadence_quality": cadence_quality,
            "channel_cost_efficiency": channel_cost_efficiency,
            "signature": signature,
        }

    def jaccard_distance(a: set, b: set) -> float:
        if not a and not b:
            return 0.0
        union = len(a | b)
        if union == 0:
            return 0.0
        return 1.0 - (len(a & b) / union)

    def rank_valid_candidates(
        input_payload: Dict[str, Any], valid_candidates: List[Dict[str, Any]]
    ) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
        if len(valid_candidates) == 1:
            c = valid_candidates[0]
            feats = candidate_features(input_payload, c["eval"]["output_json"])
            ranked = [
                {
                    "candidate_index": c["candidate_index"],
                    "total_score": 1.0,
                    "cadence_quality": feats["cadence_quality"],
                    "channel_cost_efficiency": feats["channel_cost_efficiency"],
                    "diversity_bonus": 0.5,
                }
            ]
            return c, ranked

        scored = []
        feat_map = {}
        for c in valid_candidates:
            feat_map[c["candidate_index"]] = candidate_features(input_payload, c["eval"]["output_json"])

        for c in valid_candidates:
            idx = c["candidate_index"]
            feats = feat_map[idx]
            other_idxs = [o["candidate_index"] for o in valid_candidates if o["candidate_index"] != idx]
            if other_idxs:
                diversity_bonus = sum(
                    jaccard_distance(feats["signature"], feat_map[oi]["signature"]) for oi in other_idxs
                ) / len(other_idxs)
            else:
                diversity_bonus = 0.5

            total_score = (
                0.333 * feats["cadence_quality"]
                + 0.333 * feats["channel_cost_efficiency"]
                + 0.334 * diversity_bonus
            )
            scored.append(
                {
                    "candidate_index": idx,
                    "total_score": total_score,
                    "cadence_quality": feats["cadence_quality"],
                    "channel_cost_efficiency": feats["channel_cost_efficiency"],
                    "diversity_bonus": diversity_bonus,
                }
            )

        scored.sort(
            key=lambda x: (
                -x["total_score"],
                -x["cadence_quality"],
                -x["channel_cost_efficiency"],
                -x["diversity_bonus"],
                x["candidate_index"],
            )
        )
        winner_idx = scored[0]["candidate_index"]
        winner = next(c for c in valid_candidates if c["candidate_index"] == winner_idx)

        ranked = [
            {
                "candidate_index": r["candidate_index"],
                "total_score": round(r["total_score"], 6),
                "cadence_quality": round(r["cadence_quality"], 6),
                "channel_cost_efficiency": round(r["channel_cost_efficiency"], 6),
                "diversity_bonus": round(r["diversity_bonus"], 6),
            }
            for r in scored
        ]
        return winner, ranked

    if mode == "eval_only":
        if not adapter_volume_path.strip():
            raise ValueError("adapter_volume_path is required for mode=eval_only")
        first_remote = eval_only_remote.remote(
            eval_requests=eval_requests,
            base_model=base_model,
            adapter_volume_path=adapter_volume_path.strip(),
            eval_max_new_tokens=manual_cap,
            candidate_count_k=candidate_count_k,
            sampling_profile=sampling_profile,
        )
        active_adapter_path = adapter_volume_path.strip()
    else:
        first_remote = train_and_generate_remote.remote(
            train_rows=train_rows,
            eval_requests=eval_requests,
            base_model=base_model,
            run_label=run_label,
            max_steps=max_steps,
            learning_rate=learning_rate,
            lora_r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            eval_max_new_tokens=manual_cap,
            train_max_len=train_max_len,
            candidate_count_k=candidate_count_k,
            sampling_profile=sampling_profile,
        )
        active_adapter_path = str(first_remote["train"]["adapter_volume_path"])

    pending_case_ids = [row["case_id"] for row in eval_cases]
    repair_attempt_count = 0
    repair_success_count = 0
    trailing_text_case_ids: set[str] = set()
    generation_latencies: List[int] = []
    generation_tokens: List[int] = []

    first_gen_by_id = {row["case_id"]: row for row in first_remote["generations"]}
    attempt_index = 1

    while pending_case_ids and attempt_index <= max_attempts:
        if attempt_index == 1:
            current_gen_by_id = first_gen_by_id
        else:
            regen_requests = [
                {
                    "case_id": case_id,
                    "full_prompt": case_state[case_id]["current_prompt"],
                    "max_new_tokens": case_state[case_id]["current_max_new_tokens"],
                    "candidate_count_k": candidate_count_k,
                    "sampling_profile": sampling_profile,
                    "attempt_no": attempt_index,
                }
                for case_id in pending_case_ids
            ]
            regen_remote = eval_only_remote.remote(
                eval_requests=regen_requests,
                base_model=base_model,
                adapter_volume_path=active_adapter_path,
                eval_max_new_tokens=manual_cap,
                candidate_count_k=candidate_count_k,
                sampling_profile=sampling_profile,
            )
            current_gen_by_id = {row["case_id"]: row for row in regen_remote["generations"]}

        next_pending: List[str] = []
        for case_id in pending_case_ids:
            state = case_state[case_id]
            inp = state["input"]
            gen = current_gen_by_id.get(case_id)
            if gen is None:
                state["attempts_detail"].append(
                    {
                        "attempt_no": attempt_index,
                        "attempt_type": "generate",
                        "parse_ok": False,
                        "validate_ok": False,
                        "error_code": "missing_generation",
                        "error_detail": "generation result missing for case",
                        "elapsed_ms": 0,
                        "tokens_out": 0,
                        "max_new_tokens_used": state["current_max_new_tokens"],
                    }
                )
                state["failure_stage"] = "generate"
                state["last_error_code"] = "missing_generation"
                state["last_error_detail"] = "generation result missing for case"
                state["attempts_used"] = attempt_index
                if attempt_index < max_attempts:
                    state["current_prompt"] = build_stricter_prompt(
                        state["base_prompt"], state["last_error_code"]
                    )
                    state["current_max_new_tokens"] = next_retry_token_cap(
                        int(state["current_max_new_tokens"]),
                        int(state["initial_max_new_tokens"]),
                        str(state["last_error_code"]),
                    )
                    next_pending.append(case_id)
                continue

            raw_output = str(gen.get("raw_output", ""))
            elapsed_ms = int(gen.get("elapsed_ms", 0) or 0)
            tokens_out = int(gen.get("tokens_out", 0) or 0)
            used_cap = int(gen.get("max_new_tokens_used", state["current_max_new_tokens"]) or 0)
            raw_candidates = gen.get("candidates")
            if not isinstance(raw_candidates, list) or not raw_candidates:
                raw_candidates = [
                    {
                        "candidate_index": 0,
                        "raw_output": raw_output,
                        "elapsed_ms": elapsed_ms,
                        "tokens_out": tokens_out,
                        "max_new_tokens_used": used_cap,
                        "sampling_profile": sampling_profile,
                    }
                ]

            state["raw_output"] = raw_output
            state["elapsed_ms_total"] += elapsed_ms
            state["tokens_generated_total"] += tokens_out
            for c in raw_candidates:
                generation_latencies.append(int(c.get("elapsed_ms", 0) or 0))
                generation_tokens.append(int(c.get("tokens_out", 0) or 0))

            evaluated_candidates: List[Dict[str, Any]] = []
            valid_candidates: List[Dict[str, Any]] = []
            for c in raw_candidates:
                c_eval = evaluate_output(inp, str(c.get("raw_output", "")))
                record = {
                    "candidate_index": int(c.get("candidate_index", 0) or 0),
                    "elapsed_ms": int(c.get("elapsed_ms", 0) or 0),
                    "tokens_out": int(c.get("tokens_out", 0) or 0),
                    "max_new_tokens_used": int(c.get("max_new_tokens_used", used_cap) or used_cap),
                    "raw_output": str(c.get("raw_output", "")),
                    "eval": c_eval,
                }
                if c_eval["error_code"] == "parse_trailing_text":
                    trailing_text_case_ids.add(case_id)
                evaluated_candidates.append(record)
                if c_eval["parse_ok"] and c_eval["validate_ok"]:
                    valid_candidates.append(record)

            if valid_candidates:
                selected_candidate, ranked_candidates = rank_valid_candidates(inp, valid_candidates)
                selected_eval = selected_candidate["eval"]
                state["raw_output"] = selected_candidate["raw_output"]
                state["contract_pass"] = True
                state["validator_pass"] = True
                state["status"] = "PASS"
                state["failure_stage"] = ""
                state["last_error_code"] = ""
                state["last_error_detail"] = ""
                state["errors"] = []
                state["final_output_json"] = selected_eval["output_json"]
                state["candidate_metadata"] = {
                    "candidate_count_k": len(raw_candidates),
                    "valid_candidate_count": len(valid_candidates),
                    "selected_candidate_index": selected_candidate["candidate_index"],
                    "sampling_profile": sampling_profile,
                    "ranked_candidates": ranked_candidates,
                }

                state["attempts_detail"].append(
                    {
                        "attempt_no": attempt_index,
                        "attempt_type": "generate",
                        "parse_ok": True,
                        "validate_ok": True,
                        "error_code": "",
                        "error_detail": "",
                        "elapsed_ms": elapsed_ms,
                        "tokens_out": tokens_out,
                        "max_new_tokens_used": used_cap,
                        "candidate_count": len(raw_candidates),
                        "valid_candidate_count": len(valid_candidates),
                        "selected_candidate_index": selected_candidate["candidate_index"],
                    }
                )
                state["attempts_used"] = attempt_index
                continue

            representative = None
            parse_ok_candidates = [c for c in evaluated_candidates if c["eval"]["parse_ok"]]
            if parse_ok_candidates:
                representative = parse_ok_candidates[0]
            elif evaluated_candidates:
                representative = evaluated_candidates[0]

            if representative is None:
                eval_res = {
                    "parse_ok": False,
                    "validate_ok": False,
                    "output_json": None,
                    "validator_errors": [],
                    "error_code": "missing_generation",
                    "error_detail": "no candidates generated",
                }
                state["failure_stage"] = "generate"
            else:
                eval_res = representative["eval"]
                state["raw_output"] = representative["raw_output"]

            state["attempts_detail"].append(
                {
                    "attempt_no": attempt_index,
                    "attempt_type": "generate",
                    "parse_ok": eval_res["parse_ok"],
                    "validate_ok": eval_res["validate_ok"],
                    "error_code": eval_res["error_code"],
                    "error_detail": eval_res["error_detail"],
                    "elapsed_ms": elapsed_ms,
                    "tokens_out": tokens_out,
                    "max_new_tokens_used": used_cap,
                    "candidate_count": len(raw_candidates),
                    "valid_candidate_count": 0,
                    "selected_candidate_index": None,
                }
            )
            state["attempts_used"] = attempt_index

            state["errors"] = eval_res["validator_errors"] if eval_res["parse_ok"] else [eval_res["error_detail"]]
            state["failure_stage"] = "validate" if eval_res["parse_ok"] else "parse"
            state["last_error_code"] = eval_res["error_code"]
            state["last_error_detail"] = eval_res["error_detail"]

            # If parse fails, allow one format-only repair attempt.
            repaired_pass = False
            if (not eval_res["parse_ok"]) and enable_repair:
                repair_attempt_count += 1
                repair_start = time.time()
                repair_res = try_format_only_repair(raw_output, reject_trailing_text=reject_trailing_text)
                repair_elapsed_ms = int((time.time() - repair_start) * 1000)

                if repair_res["ok"]:
                    repaired_eval = {
                        "parse_ok": True,
                        "validate_ok": False,
                        "output_json": repair_res["output_json"],
                        "validator_errors": [],
                        "error_code": "",
                        "error_detail": "",
                    }
                    repaired_validation_errors = validator.validate(inp, repair_res["output_json"])
                    if repaired_validation_errors:
                        repaired_eval["validate_ok"] = False
                        repaired_eval["validator_errors"] = repaired_validation_errors
                        repaired_eval["error_code"] = "validator_failed"
                        repaired_eval["error_detail"] = repaired_validation_errors[0]
                    else:
                        repaired_eval["validate_ok"] = True

                    state["attempts_detail"].append(
                        {
                            "attempt_no": attempt_index,
                            "attempt_type": "repair",
                            "parse_ok": True,
                            "validate_ok": repaired_eval["validate_ok"],
                            "error_code": repaired_eval["error_code"],
                            "error_detail": repaired_eval["error_detail"],
                            "elapsed_ms": repair_elapsed_ms,
                            "tokens_out": 0,
                            "max_new_tokens_used": used_cap,
                        }
                    )
                    state["repair_applied"] = True

                    if repaired_eval["validate_ok"]:
                        repair_success_count += 1
                        repaired_pass = True
                        state["contract_pass"] = True
                        state["validator_pass"] = True
                        state["status"] = "PASS"
                        state["failure_stage"] = ""
                        state["last_error_code"] = ""
                        state["last_error_detail"] = ""
                        state["errors"] = []
                        state["final_output_json"] = repaired_eval["output_json"]
                    else:
                        state["errors"] = repaired_eval["validator_errors"]
                        state["failure_stage"] = "validate"
                        state["last_error_code"] = repaired_eval["error_code"]
                        state["last_error_detail"] = repaired_eval["error_detail"]
                else:
                    state["attempts_detail"].append(
                        {
                            "attempt_no": attempt_index,
                            "attempt_type": "repair",
                            "parse_ok": False,
                            "validate_ok": False,
                            "error_code": repair_res["error_code"],
                            "error_detail": repair_res["error_detail"],
                            "elapsed_ms": repair_elapsed_ms,
                            "tokens_out": 0,
                            "max_new_tokens_used": used_cap,
                        }
                    )
                    state["failure_stage"] = "repair"
                    state["last_error_code"] = repair_res["error_code"]
                    state["last_error_detail"] = repair_res["error_detail"]

            if repaired_pass:
                continue

            if attempt_index < max_attempts:
                state["current_prompt"] = build_stricter_prompt(
                    state["base_prompt"], state["last_error_code"]
                )
                state["current_max_new_tokens"] = next_retry_token_cap(
                    int(state["current_max_new_tokens"]),
                    int(state["initial_max_new_tokens"]),
                    str(state["last_error_code"]),
                )
                next_pending.append(case_id)

        pending_case_ids = next_pending
        attempt_index += 1

    for case_id in pending_case_ids:
        state = case_state[case_id]
        state["status"] = "FAILURE"
        if state["failure_stage"] == "not_started":
            state["failure_stage"] = "max_attempts"
            state["last_error_code"] = "max_attempts_exhausted"
            state["last_error_detail"] = "max attempts exhausted without valid output"
        if not state["errors"]:
            state["errors"] = [state["last_error_detail"] or "unknown failure"]

    per_case: List[Dict[str, Any]] = []
    for row in eval_cases:
        case_id = row["case_id"]
        state = case_state[case_id]
        per_case.append(
            {
                "case_id": case_id,
                "contract_pass": state["contract_pass"],
                "validator_pass": state["validator_pass"],
                "status": state["status"],
                "failure_stage": state["failure_stage"],
                "attempts_used": state["attempts_used"],
                "last_error_code": state["last_error_code"],
                "last_error_detail": state["last_error_detail"],
                "repair_applied": state["repair_applied"],
                "errors": state["errors"],
                "elapsed_ms": state["elapsed_ms_total"],
                "tokens_generated_total": state["tokens_generated_total"],
                "raw_output": state["raw_output"],
                "output_json": state["final_output_json"],
                "attempts_detail": state["attempts_detail"],
                "initial_max_new_tokens": state["initial_max_new_tokens"],
                "effective_max_new_tokens": state["current_max_new_tokens"],
                "candidate_metadata": state["candidate_metadata"],
            }
        )

    failures = [r for r in per_case if not r["contract_pass"]]
    n = len(per_case)
    passed = sum(1 for r in per_case if r["contract_pass"])
    validator_passed = sum(1 for r in per_case if r["validator_pass"])

    def percentile(values: List[int], p: float) -> Optional[int]:
        if not values:
            return None
        sorted_vals = sorted(values)
        if len(sorted_vals) == 1:
            return sorted_vals[0]
        pos = (len(sorted_vals) - 1) * p
        lo = int(pos)
        hi = min(lo + 1, len(sorted_vals) - 1)
        frac = pos - lo
        return int(round(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac))

    mer_eligible = 0
    mer_hits = 0
    mnr_noneligible = 0
    mnr_hits = 0
    for item in eval_cases:
        case_id = item["case_id"]
        inp = eval_inputs_by_id[case_id]
        state = case_state[case_id]
        output_json = state.get("final_output_json")

        actions = extract_actions(output_json)
        campaign_days = int(inp.get("campaign_period_days", 0) or 0)
        second_half_threshold = campaign_days // 2
        has_any_moderate = any(a.get("tone") == "Moderate" for a in actions)
        has_second_half_moderate = any(
            a.get("tone") == "Moderate"
            and isinstance(a.get("day"), int)
            and a["day"] > second_half_threshold
            for a in actions
        )

        dpd_min_val = inp.get("dpd_min", -1)
        dpd_max_val = inp.get("dpd_max", -1)
        is_predue = int(dpd_min_val) == 0 and int(dpd_max_val) == 0
        is_past_defaulter = has_past_defaulter_signal(str(inp.get("more_information", "")))
        is_eligible = is_predue and is_past_defaulter

        if is_eligible:
            mer_eligible += 1
            if has_second_half_moderate:
                mer_hits += 1
        elif is_predue:
            mnr_noneligible += 1
            if has_any_moderate:
                mnr_hits += 1

    summary = {
        "cases": n,
        "contract_pass": passed,
        "contract_pass_rate": round((passed / n) * 100, 1) if n else 0.0,
        "strict_contract_pass_rate": round((passed / n) * 100, 1) if n else 0.0,
        "validator_pass_rate": round((validator_passed / n) * 100, 1) if n else 0.0,
        "trailing_text_failure_rate": round((len(trailing_text_case_ids) / n) * 100, 1) if n else 0.0,
        "mean_attempts_to_valid": round(
            (sum(r["attempts_used"] for r in per_case if r["contract_pass"]) / passed), 2
        )
        if passed
        else None,
        "repair_success_rate": round((repair_success_count / repair_attempt_count) * 100, 1)
        if repair_attempt_count
        else None,
        "p50_generation_latency_ms": percentile(generation_latencies, 0.50),
        "p95_generation_latency_ms": percentile(generation_latencies, 0.95),
        "tokens_generated_per_case": round(sum(generation_tokens) / n, 1) if n else 0.0,
        "moderate_emergence": {
            "eligible_cases": mer_eligible,
            "eligible_with_second_half_moderate": mer_hits,
            "rate_pct": round((mer_hits / mer_eligible) * 100, 1) if mer_eligible else None,
        },
        "moderate_noise": {
            "noneligible_cases": mnr_noneligible,
            "noneligible_with_any_moderate": mnr_hits,
            "rate_pct": round((mnr_hits / mnr_noneligible) * 100, 1) if mnr_noneligible else None,
        },
        "engine": "modal_hf_peft_qwen2.5_3b",
        "base_model": base_model,
        "adapter_volume": first_remote["train"]["adapter_volume"],
        "adapter_volume_path": first_remote["train"]["adapter_volume_path"],
        "train_rows": first_remote["train"]["train_rows"],
        "train_elapsed_ms": first_remote["train"]["train_elapsed_ms"],
        "eval_max_new_tokens_override": manual_cap if manual_cap > 0 else None,
        "eval_max_new_tokens_mode": "manual_override" if manual_cap > 0 else "adaptive_by_campaign_days",
        "train_max_len": train_max_len,
        "max_steps": max_steps,
        "learning_rate": learning_rate,
        "max_attempts": max_attempts,
        "enable_repair": bool(enable_repair),
        "strict_json_only": bool(strict_json_only),
        "reject_trailing_text": bool(reject_trailing_text),
        "candidate_count_k": candidate_count_k,
        "sampling_profile": sampling_profile,
        "repair_attempt_count": repair_attempt_count,
        "repair_success_count": repair_success_count,
    }

    run_dir = Path(output_root).resolve() / run_label
    run_dir.mkdir(parents=True, exist_ok=True)

    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (run_dir / "per_case.json").write_text(json.dumps(per_case, indent=2), encoding="utf-8")
    (run_dir / "failures.json").write_text(json.dumps(failures, indent=2), encoding="utf-8")

    config = {
        "mode": mode,
        "run_label": run_label,
        "train_jsonl": str(Path(train_jsonl).resolve()),
        "freeze_eval_file": str(Path(freeze_eval_file).resolve()),
        "prompt_file": str(Path(prompt_file).resolve()),
        "prompt_mode": prompt_mode,
        "output_root": str(Path(output_root).resolve()),
        "base_model": base_model,
        "max_steps": max_steps,
        "learning_rate": learning_rate,
        "lora_r": lora_r,
        "lora_alpha": lora_alpha,
        "lora_dropout": lora_dropout,
        "eval_max_new_tokens_override": manual_cap if manual_cap > 0 else None,
        "eval_max_new_tokens_mode": "manual_override" if manual_cap > 0 else "adaptive_by_campaign_days",
        "train_max_len": train_max_len,
        "adapter_volume_path": active_adapter_path,
        "max_attempts": max_attempts,
        "enable_repair": bool(enable_repair),
        "strict_json_only": bool(strict_json_only),
        "reject_trailing_text": bool(reject_trailing_text),
        "candidate_count_k": candidate_count_k,
        "sampling_profile": sampling_profile,
        "effective_caps_by_case": {
            row["case_id"]: {
                "initial_max_new_tokens": case_state[row["case_id"]]["initial_max_new_tokens"],
                "final_max_new_tokens": case_state[row["case_id"]]["current_max_new_tokens"],
            }
            for row in eval_cases
        },
        "started_at": datetime.now().isoformat(timespec="seconds"),
        "wall_elapsed_sec": round(time.time() - started, 2),
    }
    (run_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    print("SUMMARY")
    print(json.dumps(summary, indent=2))
    print(f"Saved artifacts in: {run_dir}")
