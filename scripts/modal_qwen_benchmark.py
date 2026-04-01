#!/usr/bin/env python3
import argparse
import importlib.util
import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import modal


ROOT = Path("/Users/rajeshk/.openclaw/projects/slm")
DEFAULT_MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"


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


def parse_first_json_object(raw: str) -> Dict[str, Any]:
    # First try strict full-text parse.
    try:
        obj = parse_json_no_duplicate_keys(raw)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass

    # Fallback: scan for first decodable JSON object in wrapped text.
    def hook(pairs):
        out = {}
        for k, v in pairs:
            if k in out:
                raise ValueError(f"duplicate key: {k}")
            out[k] = v
        return out

    decoder = json.JSONDecoder(object_pairs_hook=hook)
    for i, ch in enumerate(raw):
        if ch != "{":
            continue
        try:
            obj, _end = decoder.raw_decode(raw[i:])
            if isinstance(obj, dict):
                return obj
        except Exception:
            continue

    raise ValueError("no decodable JSON object found in model output")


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
        raise ValueError("Dataset JSON must be an array of cases")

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
            raise ValueError(f"Missing case IDs in dataset: {', '.join(missing)}")
        rows = sorted(rows, key=lambda r: case_ids.index(r["case_id"]))
    return rows


def apply_formula_profile(validator, input_payload: Dict[str, Any], output_json: Optional[Dict[str, Any]], parse_error: str) -> List[str]:
    if output_json is None:
        return [parse_error or "invalid json"]

    errs = validator.validate(input_payload, output_json)
    filtered = [
        e
        for e in errs
        if not (
            e.startswith("message days below min:")
            or e.startswith("message days exceed max:")
        )
    ]
    return filtered


image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch==2.3.1",
        "transformers==4.46.3",
        "accelerate==0.34.2",
        "sentencepiece==0.2.0",
    )
)

app = modal.App("slm-modal-benchmark")


@app.cls(image=image, gpu="L4", timeout=1800, scaledown_window=300)
class QwenRunner:
    @modal.enter()
    def load(self):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(DEFAULT_MODEL_ID)
        self.model = AutoModelForCausalLM.from_pretrained(
            DEFAULT_MODEL_ID,
            torch_dtype=torch.float16,
            device_map="auto",
        )

    @modal.method()
    def generate(self, prompt: str, max_new_tokens: int = 900) -> str:
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        out = self.model.generate(
            **inputs,
            do_sample=False,
            temperature=0.0,
            max_new_tokens=max_new_tokens,
            eos_token_id=self.tokenizer.eos_token_id,
            pad_token_id=self.tokenizer.eos_token_id,
        )
        new_tokens = out[0][inputs["input_ids"].shape[1] :]
        text = self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        return text


def run_benchmark(
    freeze_file: Path,
    run_label: str,
    max_new_tokens: int,
    retries: int,
) -> Path:
    cfg = json.loads(freeze_file.read_text(encoding="utf-8"))
    project_root = Path(cfg["project_root"])
    dataset_file = Path(cfg["dataset_file"])
    prompt_file = Path(cfg["prompt_file"])
    case_ids = cfg.get("case_ids")
    output_root = Path(cfg["output_root"])

    validator = load_module(project_root / "scripts" / "validate_campaign_output.py", "slm_validator")
    dashboard = load_module(project_root / "scripts" / "dashboard_server.py", "slm_dashboard")

    prompt_template = prompt_file.read_text(encoding="utf-8")
    cases = load_cases(dataset_file, case_ids)

    run_dir = output_root / run_label
    run_dir.mkdir(parents=True, exist_ok=True)

    runner = QwenRunner()
    per_case = []
    for item in cases:
        case_id = item["case_id"]
        inp = item["input"]
        constraints = dashboard.derive_constraints(inp)
        full_prompt = dashboard.build_full_prompt(prompt_template, inp, constraints)

        parse_error = ""
        output_json = None
        attempts = 0
        started = time.time()
        prompt_text = full_prompt
        while attempts <= retries:
            attempts += 1
            try:
                out_text = runner.generate.remote(prompt_text, max_new_tokens=max_new_tokens)
            except Exception as e:
                parse_error = f"modal_inference_error: {e}"
                break

            try:
                output_json = parse_first_json_object(out_text)
                parse_error = ""
                break
            except Exception as e:
                parse_error = f"Model output is invalid JSON: {e}"
                if attempts <= retries:
                    prompt_text = (
                        f"{full_prompt}\n\n"
                        "IMPORTANT:\n"
                        "- Your previous output was invalid JSON.\n"
                        "- Return strict JSON only.\n"
                        "- Do not repeat any key in any object.\n"
                        "- No markdown, no commentary, no notes."
                    )

        elapsed_ms = int((time.time() - started) * 1000)
        errors = apply_formula_profile(validator, inp, output_json, parse_error)
        row = {
            "case_id": case_id,
            "contract_pass": len(errors) == 0,
            "errors": errors,
            "attempts": attempts,
            "elapsed_ms": elapsed_ms,
        }
        per_case.append(row)
        print(f"{case_id}: {'PASS' if row['contract_pass'] else 'FAIL'} | errors={len(errors)}")

    failures = [r for r in per_case if not r["contract_pass"]]
    n = len(per_case)
    passed = sum(1 for r in per_case if r["contract_pass"])
    summary = {
        "cases": n,
        "contract_pass": passed,
        "contract_pass_rate": round((passed / n) * 100, 1) if n else 0,
        "engine": "modal_qwen2.5_3b_instruct",
        "validator_profile": "formula_action_cap_max_only",
        "prompt_file": str(prompt_file),
        "dataset_file": str(dataset_file),
        "run_dir": str(run_dir),
        "max_new_tokens": max_new_tokens,
        "retries": retries,
    }

    (run_dir / "config.json").write_text(
        json.dumps(
            {
                "freeze_file": str(freeze_file),
                "run_label": run_label,
                "started_at": datetime.now().isoformat(timespec="seconds"),
                "max_new_tokens": max_new_tokens,
                "retries": retries,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (run_dir / "per_case.json").write_text(json.dumps(per_case, indent=2), encoding="utf-8")
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (run_dir / "failures.json").write_text(json.dumps(failures, indent=2), encoding="utf-8")
    print("\nSUMMARY")
    print(json.dumps(summary, indent=2))
    return run_dir


@app.local_entrypoint()
def main(
    freeze_file: str,
    run_label: str = "",
    max_new_tokens: int = 900,
    retries: int = 1,
):
    freeze = Path(freeze_file).resolve()
    label = run_label.strip() or f"modal_run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    run_benchmark(
        freeze_file=freeze,
        run_label=label,
        max_new_tokens=max_new_tokens,
        retries=retries,
    )
