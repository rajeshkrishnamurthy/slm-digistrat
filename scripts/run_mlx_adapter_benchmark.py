#!/usr/bin/env python3
import argparse
import importlib.util
import json
import subprocess
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


def load_module(path: Path, module_name: str):
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load module: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def normalize_input_case(row: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
    if "input" in row and isinstance(row["input"], dict):
        return str(row.get("case_id", "UNKNOWN")), row["input"]
    return str(row.get("case_id", "UNKNOWN")), {
        "dpd_min": row.get("dpd_min"),
        "dpd_max": row.get("dpd_max"),
        "campaign_period_days": row.get("campaign_period_days"),
        "more_information": row.get("more_information", ""),
    }


def load_cases(dataset_file: Path, case_ids: Optional[List[str]]) -> List[Dict[str, Any]]:
    data = json.loads(dataset_file.read_text(encoding="utf-8"))
    rows: List[Dict[str, Any]] = []
    wanted = set(case_ids) if case_ids else None
    for row in data:
        if not isinstance(row, dict):
            continue
        cid, inp = normalize_input_case(row)
        if wanted is not None and cid not in wanted:
            continue
        rows.append({"case_id": cid, "input": inp})
    if case_ids:
        rows = sorted(rows, key=lambda r: case_ids.index(r["case_id"]))
    return rows


def apply_profile(validator, profile: str, input_payload: Dict[str, Any], output_json: Optional[Dict[str, Any]], parse_error: str) -> List[str]:
    if output_json is None:
        return [parse_error or "invalid json"]
    errs = validator.validate(input_payload, output_json)
    if profile == "current":
        return errs
    if profile == "formula_action_cap_max_only":
        return [
            e
            for e in errs
            if not (
                e.startswith("message days below min:")
                or e.startswith("message days exceed max:")
            )
        ]
    raise ValueError(f"Unknown profile: {profile}")


def generate_with_adapter(
    model: str,
    adapter_path: Path,
    prompt: str,
    max_tokens: int,
    seed: int,
) -> str:
    cmd = [
        "python",
        "-m",
        "mlx_lm",
        "generate",
        "--model",
        model,
        "--adapter-path",
        str(adapter_path),
        "--prompt",
        prompt,
        "--max-tokens",
        str(max_tokens),
        "--temp",
        "0.0",
        "--seed",
        str(seed),
        "--verbose",
        "False",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return res.stdout.strip()


def main() -> int:
    parser = argparse.ArgumentParser(description="Run 9-case benchmark with MLX adapter")
    parser.add_argument("--freeze-file", type=Path, required=True)
    parser.add_argument("--adapter-path", type=Path, required=True)
    parser.add_argument("--model", type=str, default="mlx-community/Qwen2.5-3B-Instruct-4bit")
    parser.add_argument("--max-tokens", type=int, default=900)
    parser.add_argument("--run-label", type=str, default="")
    args = parser.parse_args()

    cfg = json.loads(args.freeze_file.read_text(encoding="utf-8"))
    project_root = Path(cfg["project_root"])
    dataset_file = Path(cfg["dataset_file"])
    prompt_file = Path(cfg["prompt_file"])
    case_ids = cfg.get("case_ids")
    output_root = Path(cfg["output_root"])
    validator_profile = cfg.get("validator_profile", "formula_action_cap_max_only")
    seed = int(cfg.get("seed", 42))

    run_label = args.run_label or f"mlx_adapter_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    run_dir = output_root / run_label
    run_dir.mkdir(parents=True, exist_ok=True)

    validator = load_module(project_root / "scripts" / "validate_campaign_output.py", "slm_validator")
    dashboard = load_module(project_root / "scripts" / "dashboard_server.py", "slm_dashboard")
    prompt_template = prompt_file.read_text(encoding="utf-8")
    cases = load_cases(dataset_file, case_ids)

    per_case = []
    for row in cases:
        cid = row["case_id"]
        inp = row["input"]
        constraints = dashboard.derive_constraints(inp)
        full_prompt = dashboard.build_full_prompt(prompt_template, inp, constraints)

        started = time.time()
        parse_error = ""
        model_output_text = ""
        model_output_json = None
        try:
            model_output_text = generate_with_adapter(
                model=args.model,
                adapter_path=args.adapter_path,
                prompt=full_prompt,
                max_tokens=args.max_tokens,
                seed=seed,
            )
            try:
                model_output_json = dashboard.parse_json_no_duplicate_keys(model_output_text)
            except Exception as e:
                parse_error = f"Model output is invalid JSON: {e}"
        except subprocess.CalledProcessError as e:
            parse_error = f"mlx_generate_error: {e.stderr.strip()}"

        errors = apply_profile(
            validator,
            validator_profile,
            inp,
            model_output_json,
            parse_error,
        )
        elapsed_ms = int((time.time() - started) * 1000)
        row_out = {
            "case_id": cid,
            "contract_pass": len(errors) == 0,
            "errors": errors,
            "attempts": 1,
            "elapsed_ms": elapsed_ms,
        }
        per_case.append(row_out)
        print(f"{cid}: {'PASS' if row_out['contract_pass'] else 'FAIL'} | errors={len(errors)}")

    failures = [r for r in per_case if not r["contract_pass"]]
    n = len(per_case)
    passed = sum(1 for r in per_case if r["contract_pass"])
    summary = {
        "cases": n,
        "contract_pass": passed,
        "contract_pass_rate": round((passed / n) * 100, 1) if n else 0,
        "model": args.model,
        "adapter_path": str(args.adapter_path),
        "validator_profile": validator_profile,
        "prompt_file": str(prompt_file),
        "dataset_file": str(dataset_file),
        "run_dir": str(run_dir),
    }

    (run_dir / "config.json").write_text(
        json.dumps(
            {
                "freeze_file": str(args.freeze_file),
                "run_label": run_label,
                "started_at": datetime.now().isoformat(timespec="seconds"),
                "model": args.model,
                "adapter_path": str(args.adapter_path),
                "max_tokens": args.max_tokens,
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
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
