#!/usr/bin/env python3
import argparse
import importlib.util
import json
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
UI_DIR = ROOT / "ui"
EXAMPLES_DIR = ROOT / "examples"
PROMPT_FILE = ROOT / "prompts" / "slm_campaign_strategy_v1.txt"
VALIDATOR_FILE = ROOT / "scripts" / "validate_campaign_output.py"
POLICY_ENGINE_FILE = ROOT / "scripts" / "policy_engine.py"
OLLAMA_API = "http://127.0.0.1:11434/api/generate"
DEFAULT_MODEL = "qwen2.5:3b"
DEFAULT_RETRIES = 1
DEFAULT_RUNTIME = "local"
DEFAULT_MODAL_ADAPTER_PATH = "/root/adapters/modal_peft_predue_le5_r1_concise_raw2"
DEFAULT_MODAL_EVAL_MAX_NEW_TOKENS = 0
DEFAULT_MODAL_PROMPT_MODE = "concise"
DEFAULT_MAX_ATTEMPTS = 3
DEFAULT_ENABLE_REPAIR = True
DEFAULT_STRICT_JSON_ONLY = True
DEFAULT_REJECT_TRAILING_TEXT = True
DEFAULT_CANDIDATE_COUNT_K = 1
DEFAULT_SAMPLING_PROFILE = "deterministic"


def load_validator_module():
    spec = importlib.util.spec_from_file_location("slm_validator", VALIDATOR_FILE)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load validator module from {VALIDATOR_FILE}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


VALIDATOR = load_validator_module()


def load_policy_engine_module():
    spec = importlib.util.spec_from_file_location("slm_policy_engine", POLICY_ENGINE_FILE)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load policy engine module from {POLICY_ENGINE_FILE}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


POLICY_ENGINE = load_policy_engine_module()


class DuplicateKeyError(ValueError):
    pass


def parse_json_no_duplicate_keys(raw: str) -> Any:
    def hook(pairs):
        obj = {}
        for key, value in pairs:
            if key in obj:
                raise DuplicateKeyError(f"duplicate key: {key}")
            obj[key] = value
        return obj

    return json.loads(raw, object_pairs_hook=hook)


def parse_strict_json_object(raw: str, reject_trailing_text: bool = True) -> Dict[str, Any]:
    text = (raw or "").strip()
    if not text:
        raise ValueError("model output is empty")
    if "```" in text:
        raise ValueError("markdown fences are not allowed")
    try:
        obj = parse_json_no_duplicate_keys(text)
    except json.JSONDecodeError as exc:
        msg = str(exc.msg).lower()
        if "extra data" in msg and not reject_trailing_text:
            prefix = text[: exc.pos].strip()
            if not prefix:
                raise
            obj = parse_json_no_duplicate_keys(prefix)
        else:
            raise
    if not isinstance(obj, dict):
        raise ValueError("top-level JSON must be an object")
    return obj


def adaptive_token_cap(campaign_days: int) -> int:
    if campaign_days <= 5:
        return 450
    if campaign_days <= 10:
        return 550
    if campaign_days <= 15:
        return 650
    return 850


def to_bool(value: Any, default: bool) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return default
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"1", "true", "yes", "on"}:
            return True
        if normalized in {"0", "false", "no", "off"}:
            return False
    return default


def read_prompt_template() -> str:
    return PROMPT_FILE.read_text(encoding="utf-8")


def derive_constraints(input_payload: Dict[str, Any]) -> Dict[str, Any]:
    return POLICY_ENGINE.compute_constraints(input_payload)


def build_full_prompt(
    prompt_template: str, input_payload: Dict[str, Any], constraints: Dict[str, Any]
) -> str:
    return (
        f"{prompt_template}\n\n"
        "DERIVED CONSTRAINTS (SYSTEM-COMPUTED; MUST FOLLOW)\n"
        f"{json.dumps(constraints, ensure_ascii=True)}\n\n"
        "MANDATORY OUTPUT SAFETY\n"
        "- Never emit placeholder tokens such as [dpd_min] or [dpd_max].\n"
        "- Use concrete numeric values from the input only.\n"
        "- Respect day_tone_allowlist for each day exactly.\n\n"
        "Now generate output for this input JSON:\n"
        f"{json.dumps(input_payload, ensure_ascii=True)}"
    )


def build_concise_modal_prompt(input_payload: Dict[str, Any]) -> str:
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


def run_ollama_with_retry(full_prompt: str, model: str, retries: int) -> Dict[str, Any]:
    prompt_text = full_prompt
    last_response_text = ""
    last_parse_error = ""
    attempts = 0

    while attempts <= retries:
        attempts += 1
        payload = {
            "model": model,
            "stream": False,
            "prompt": prompt_text,
        }
        request = urllib.request.Request(
            OLLAMA_API,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                body = response.read().decode("utf-8")
        except urllib.error.URLError as err:
            return {
                "attempts": attempts,
                "model_output_text": "",
                "model_output_json": None,
                "json_parse_error": f"Ollama request failed: {err}",
            }

        try:
            decoded = json.loads(body)
            last_response_text = decoded.get("response", "")
        except json.JSONDecodeError as err:
            return {
                "attempts": attempts,
                "model_output_text": body,
                "model_output_json": None,
                "json_parse_error": f"Invalid Ollama API response: {err}",
            }

        try:
            parsed = parse_json_no_duplicate_keys(last_response_text)
            return {
                "attempts": attempts,
                "model_output_text": last_response_text,
                "model_output_json": parsed,
                "json_parse_error": "",
            }
        except Exception as err:
            last_parse_error = str(err)
            if attempts <= retries:
                prompt_text = (
                    f"{full_prompt}\n\n"
                    "IMPORTANT:\n"
                    "- Your previous output was invalid JSON.\n"
                    "- Return strict JSON only.\n"
                    "- Do not repeat any key in any object.\n"
                    "- No markdown, no commentary, no notes."
                )

    return {
        "attempts": attempts,
        "model_output_text": last_response_text,
        "model_output_json": None,
        "json_parse_error": f"Model output is invalid JSON: {last_parse_error}",
    }


def run_modal_eval_only(
    input_payload: Dict[str, Any],
    adapter_path: str,
    eval_max_new_tokens: int,
    prompt_mode: str,
    max_attempts: int,
    enable_repair: bool,
    strict_json_only: bool,
    reject_trailing_text: bool,
    candidate_count_k: int,
    sampling_profile: str,
) -> Dict[str, Any]:
    def list_running_slm_apps() -> Tuple[bool, list]:
        try:
            list_cmd = ["modal", "app", "list", "--json"]
            list_res = subprocess.run(
                list_cmd, capture_output=True, text=True, timeout=30, check=False
            )
        except Exception:
            return False, []

        if list_res.returncode != 0:
            return False, []

        try:
            rows = json.loads(list_res.stdout or "[]")
        except Exception:
            return False, []

        running = []
        for row in rows if isinstance(rows, list) else []:
            if not isinstance(row, dict):
                continue
            desc = str(row.get("Description", "")).strip().lower()
            state = str(row.get("State", "")).strip().lower()
            if desc == DEFAULT_APP_NAME and state == "running":
                running.append(
                    {
                        "app_id": str(row.get("App ID", "")),
                        "description": str(row.get("Description", "")),
                        "state": str(row.get("State", "")),
                        "created_at": str(row.get("Created at", "")),
                    }
                )
        return True, running

    listed_ok, running_apps = list_running_slm_apps()
    if running_apps:
        running_ids = ", ".join(r["app_id"] for r in running_apps if r.get("app_id"))
        return {
            "attempts": 0,
            "model_output_text": "",
            "model_output_json": None,
            "json_parse_error": (
                "modal run blocked: another slm-peft-burst run is already active"
                + (f" ({running_ids})" if running_ids else "")
            ),
            "modal_stdout": "",
            "modal_stderr": "",
            "run_label": "",
            "modal_summary": {},
            "per_case_row": {},
            "modal_running_apps": running_apps,
        }
    if not listed_ok:
        return {
            "attempts": 0,
            "model_output_text": "",
            "model_output_json": None,
            "json_parse_error": (
                "modal run blocked: unable to verify active Modal apps via `modal app list --json`"
            ),
            "modal_stdout": "",
            "modal_stderr": "",
            "run_label": "",
            "modal_summary": {},
            "per_case_row": {},
            "modal_running_apps": [],
        }

    run_id = str(int(time.time() * 1000))
    case_id = f"DASH_{run_id}"
    output_root = ROOT / "outputs"
    run_label = f"dashboard_modal_{run_id}"
    run_dir = output_root / run_label
    temp_dir = output_root / "_dashboard_modal_tmp"
    temp_dir.mkdir(parents=True, exist_ok=True)

    dataset_file = temp_dir / f"{case_id}_cases.json"
    freeze_file = temp_dir / f"{case_id}_freeze.json"
    prompt_file = ROOT / "harness" / "locked_prompt_v1_fix2.txt"
    dataset_file.write_text(
        json.dumps(
            [
                {
                    "case_id": case_id,
                    "input": input_payload,
                }
            ],
            ensure_ascii=True,
            indent=2,
        ),
        encoding="utf-8",
    )
    freeze_cfg = {
        "project_root": str(ROOT),
        "dataset_file": str(dataset_file),
        "case_ids": [case_id],
        "prompt_file": str(prompt_file),
        "validator_profile": "formula_action_cap_max_only",
        "prompt_mode": "derived_constraints",
        "output_root": str(output_root),
    }
    freeze_file.write_text(json.dumps(freeze_cfg, ensure_ascii=True, indent=2), encoding="utf-8")

    cmd = [
        "modal",
        "run",
        str(ROOT / "scripts" / "modal_peft_burst.py"),
        "--mode",
        "eval_only",
        "--run-label",
        run_label,
        "--freeze-eval-file",
        str(freeze_file),
        "--prompt-mode",
        prompt_mode,
        "--eval-max-new-tokens",
        str(eval_max_new_tokens),
        "--max-attempts",
        str(max_attempts),
        "--adapter-volume-path",
        adapter_path,
        "--candidate-count-k",
        str(candidate_count_k),
        "--sampling-profile",
        sampling_profile,
    ]
    cmd.append("--enable-repair" if enable_repair else "--no-enable-repair")
    cmd.append("--strict-json-only" if strict_json_only else "--no-strict-json-only")
    cmd.append("--reject-trailing-text" if reject_trailing_text else "--no-reject-trailing-text")

    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=1800, check=False)
    except Exception as exc:
        return {
            "attempts": 1,
            "model_output_text": "",
            "model_output_json": None,
            "json_parse_error": f"modal run failed: {exc}",
            "modal_stdout": "",
            "modal_stderr": "",
            "run_label": run_label,
            "modal_running_apps": [],
        }

    if res.returncode != 0:
        return {
            "attempts": 1,
            "model_output_text": "",
            "model_output_json": None,
            "json_parse_error": (
                "modal run returned non-zero exit code: "
                f"{res.returncode}. stderr={res.stderr.strip()[:500]}"
            ),
            "modal_stdout": res.stdout,
            "modal_stderr": res.stderr,
            "run_label": run_label,
            "modal_running_apps": [],
        }

    try:
        per_case = json.loads((run_dir / "per_case.json").read_text(encoding="utf-8"))
        row = per_case[0] if per_case else {}
        raw_text = row.get("raw_output", "")
        parsed = row.get("output_json")
        if not isinstance(parsed, dict):
            parsed = parse_strict_json_object(raw_text)
        summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
        parse_err = ""
    except Exception as exc:
        raw_text = ""
        parsed = None
        summary = {}
        parse_err = f"modal parse failed: {exc}"

    return {
        "attempts": int(row.get("attempts_used", 1) or 1) if "row" in locals() else 1,
        "model_output_text": raw_text,
        "model_output_json": parsed,
        "json_parse_error": parse_err,
        "modal_stdout": res.stdout,
        "modal_stderr": res.stderr,
        "run_label": run_label,
        "modal_summary": summary,
        "per_case_row": row if "row" in locals() else {},
        "modal_running_apps": [],
    }


def validate_pipeline_output(
    input_payload: Dict[str, Any], model_output_json: Optional[Dict[str, Any]], json_parse_error: str
) -> Tuple[str, list]:
    if model_output_json is None:
        return "FAIL", [json_parse_error or "Model output missing or invalid JSON"]

    errors = VALIDATOR.validate(input_payload, model_output_json)
    if errors:
        return "FAIL", errors
    return "PASS", []


def load_examples() -> list:
    examples = []
    for path in sorted(EXAMPLES_DIR.glob("campaign_input*.json")):
        try:
            data = parse_json_no_duplicate_keys(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        examples.append({
            "name": path.name,
            "path": str(path),
            "input": data,
        })
    return examples


class DashboardHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(UI_DIR), **kwargs)

    def _send_json(self, payload: Dict[str, Any], status: int = HTTPStatus.OK):
        body = json.dumps(payload, ensure_ascii=True).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_request_json(self) -> Dict[str, Any]:
        content_len = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(content_len).decode("utf-8")
        return json.loads(raw)

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)

        if parsed.path == "/api/prompt":
            self._send_json({"prompt_template": read_prompt_template()})
            return

        if parsed.path == "/api/examples":
            self._send_json({"examples": load_examples()})
            return

        if parsed.path == "/api/health":
            self._send_json({"status": "ok"})
            return

        super().do_GET()

    def do_POST(self):
        parsed = urllib.parse.urlparse(self.path)

        if parsed.path != "/api/run":
            self._send_json({"error": "Not Found"}, status=HTTPStatus.NOT_FOUND)
            return

        try:
            payload = self._read_request_json()
        except json.JSONDecodeError:
            self._send_json({"error": "Invalid JSON body"}, status=HTTPStatus.BAD_REQUEST)
            return

        input_payload = payload.get("input", {})
        model = payload.get("model", DEFAULT_MODEL)
        runtime = str(payload.get("runtime", DEFAULT_RUNTIME)).strip().lower()
        retries = payload.get("retries", DEFAULT_RETRIES)

        required_fields = ["dpd_min", "dpd_max", "campaign_period_days", "more_information"]
        missing = [f for f in required_fields if f not in input_payload]
        if missing:
            self._send_json(
                {"error": f"Missing input fields: {', '.join(missing)}"},
                status=HTTPStatus.BAD_REQUEST,
            )
            return

        try:
            normalized_input = POLICY_ENGINE.normalize_input(input_payload)
            retries = int(retries)
            if retries < 0:
                retries = 0
            if runtime not in {"local", "modal"}:
                raise ValueError("runtime must be one of: local, modal")
        except POLICY_ENGINE.PolicyEngineError as exc:
            self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
            return
        except Exception:
            self._send_json(
                {"error": "dpd_min, dpd_max, campaign_period_days, retries must be numeric"},
                status=HTTPStatus.BAD_REQUEST,
            )
            return

        prompt_template = read_prompt_template()
        constraints = derive_constraints(normalized_input)
        modal_prompt_mode = str(payload.get("modal_prompt_mode", DEFAULT_MODAL_PROMPT_MODE)).strip().lower()
        if modal_prompt_mode not in {"concise", "long"}:
            modal_prompt_mode = DEFAULT_MODAL_PROMPT_MODE
        if runtime == "modal" and modal_prompt_mode == "concise":
            full_prompt = build_concise_modal_prompt(normalized_input)
        else:
            full_prompt = build_full_prompt(prompt_template, normalized_input, constraints)

        started = time.time()
        if runtime == "modal":
            adapter_path = str(payload.get("modal_adapter_path", DEFAULT_MODAL_ADAPTER_PATH)).strip()
            if not adapter_path:
                self._send_json(
                    {"error": "modal_adapter_path is required when runtime=modal"},
                    status=HTTPStatus.BAD_REQUEST,
                )
                return
            prompt_mode = modal_prompt_mode
            manual_cap_payload = payload.get("modal_eval_max_new_tokens", DEFAULT_MODAL_EVAL_MAX_NEW_TOKENS)
            try:
                manual_cap = int(manual_cap_payload)
            except Exception:
                manual_cap = 0
            if manual_cap < 0:
                manual_cap = 0
            eval_cap = manual_cap
            if eval_cap == 0:
                eval_cap = adaptive_token_cap(int(normalized_input["campaign_period_days"]))
            max_attempts = int(payload.get("max_attempts", DEFAULT_MAX_ATTEMPTS) or DEFAULT_MAX_ATTEMPTS)
            if max_attempts < 1:
                max_attempts = DEFAULT_MAX_ATTEMPTS
            enable_repair = to_bool(payload.get("enable_repair"), DEFAULT_ENABLE_REPAIR)
            strict_json_only = to_bool(payload.get("strict_json_only"), DEFAULT_STRICT_JSON_ONLY)
            reject_trailing_text = to_bool(
                payload.get("reject_trailing_text"), DEFAULT_REJECT_TRAILING_TEXT
            )
            candidate_count_k = int(
                payload.get("candidate_count_k", DEFAULT_CANDIDATE_COUNT_K) or DEFAULT_CANDIDATE_COUNT_K
            )
            if candidate_count_k < 1:
                candidate_count_k = DEFAULT_CANDIDATE_COUNT_K
            sampling_profile = str(
                payload.get("sampling_profile", DEFAULT_SAMPLING_PROFILE) or DEFAULT_SAMPLING_PROFILE
            ).strip().lower()
            if sampling_profile not in {"deterministic", "explore"}:
                sampling_profile = DEFAULT_SAMPLING_PROFILE
            run_result = run_modal_eval_only(
                normalized_input,
                adapter_path=adapter_path,
                eval_max_new_tokens=eval_cap,
                prompt_mode=prompt_mode,
                max_attempts=max_attempts,
                enable_repair=enable_repair,
                strict_json_only=strict_json_only,
                reject_trailing_text=reject_trailing_text,
                candidate_count_k=candidate_count_k,
                sampling_profile=sampling_profile,
            )
            model = f"modal-eval-only::{adapter_path}"
        else:
            run_result = run_ollama_with_retry(full_prompt, model=model, retries=retries)
        status, errors = validate_pipeline_output(
            normalized_input,
            run_result.get("model_output_json"),
            run_result.get("json_parse_error", ""),
        )
        scorecard = VALIDATOR.score_output(
            normalized_input,
            run_result.get("model_output_json"),
            run_result.get("json_parse_error", ""),
        )
        elapsed_ms = int((time.time() - started) * 1000)

        response = {
            "input": normalized_input,
            "runtime": runtime,
            "model": model,
            "retries": retries,
            "modal_prompt_mode": modal_prompt_mode,
            "modal_eval_max_new_tokens": (
                eval_cap if runtime == "modal" else None
            ),
            "strict_json_only": strict_json_only if runtime == "modal" else None,
            "reject_trailing_text": reject_trailing_text if runtime == "modal" else None,
            "max_attempts": max_attempts if runtime == "modal" else None,
            "enable_repair": enable_repair if runtime == "modal" else None,
            "candidate_count_k": candidate_count_k if runtime == "modal" else None,
            "sampling_profile": sampling_profile if runtime == "modal" else None,
            "attempts": run_result.get("attempts", 0),
            "prompt_template": prompt_template,
            "derived_constraints": constraints,
            "full_prompt": full_prompt,
            "model_output_text": run_result.get("model_output_text", ""),
            "model_output_json": run_result.get("model_output_json"),
            "json_parse_error": run_result.get("json_parse_error", ""),
            "modal_run_label": run_result.get("run_label", ""),
            "modal_summary": run_result.get("modal_summary", {}),
            "modal_running_apps": run_result.get("modal_running_apps", []),
            "modal_invoked": runtime == "modal",
            "validation": {
                "status": status,
                "errors": errors,
            },
            "scorecard": scorecard,
            "elapsed_ms": elapsed_ms,
        }
        self._send_json(response)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run local SLM dashboard")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    if not UI_DIR.exists():
        raise RuntimeError(f"UI directory not found: {UI_DIR}")

    server = ThreadingHTTPServer((args.host, args.port), DashboardHandler)
    print(f"Dashboard running at http://{args.host}:{args.port}")
    print("Press Ctrl+C to stop")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
