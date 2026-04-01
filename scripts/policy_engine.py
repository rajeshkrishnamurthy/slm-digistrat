#!/usr/bin/env python3
import importlib.util
from pathlib import Path
from typing import Any, Dict


def _load_validator_module():
    validator_file = Path(__file__).resolve().parent / "validate_campaign_output.py"
    spec = importlib.util.spec_from_file_location("slm_validator", validator_file)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load validator module from {validator_file}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


validator = _load_validator_module()


class PolicyEngineError(ValueError):
    pass


REQUIRED_INPUT_FIELDS = ["dpd_min", "dpd_max", "campaign_period_days", "more_information"]


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def normalize_input(input_payload: Dict[str, Any]) -> Dict[str, Any]:
    missing = [f for f in REQUIRED_INPUT_FIELDS if f not in input_payload]
    if missing:
        raise PolicyEngineError(f"Missing input fields: {', '.join(missing)}")

    try:
        normalized = {
            "dpd_min": int(input_payload["dpd_min"]),
            "dpd_max": int(input_payload["dpd_max"]),
            "campaign_period_days": int(input_payload["campaign_period_days"]),
            "more_information": str(input_payload["more_information"]),
        }
    except Exception as exc:
        raise PolicyEngineError(
            "dpd_min, dpd_max, campaign_period_days must be numeric and more_information must be text"
        ) from exc

    if not _is_int(normalized["dpd_min"]) or not _is_int(normalized["dpd_max"]):
        raise PolicyEngineError("dpd_min and dpd_max must be integers")
    if not _is_int(normalized["campaign_period_days"]):
        raise PolicyEngineError("campaign_period_days must be an integer")
    if normalized["campaign_period_days"] <= 0:
        raise PolicyEngineError("campaign_period_days must be > 0")
    if normalized["dpd_min"] > normalized["dpd_max"]:
        raise PolicyEngineError("dpd_min cannot be greater than dpd_max")

    return normalized


def compute_constraints(input_payload: Dict[str, Any]) -> Dict[str, Any]:
    normalized = normalize_input(input_payload)
    dpd_min = normalized["dpd_min"]
    dpd_max = normalized["dpd_max"]
    period = normalized["campaign_period_days"]
    more_information = str(normalized.get("more_information", "")).strip().lower()

    policy_band = validator.detect_policy_band(dpd_min, dpd_max, more_information)
    n, min_message_days, max_message_days = validator.message_day_bounds(period)

    day_tone_allowlist = {}
    for day in range(1, period + 1):
        tones = validator.allowed_tones_for_action(
            policy_band, day, period, dpd_min, dpd_max, more_information
        )
        day_tone_allowlist[str(day)] = sorted(tones)

    return {
        "policy_engine_version": "v1",
        "policy_band": policy_band,
        "first_half_end_day": period // 2,
        "message_day_n": n,
        "min_message_days": min_message_days,
        "max_message_days": max_message_days,
        "max_ai_calls": 1,
        "cadence_require_second_half_touch_if_days_ge_5": True,
        "cadence_require_last_touch_in_second_half_if_days_ge_5": True,
        "cadence_disallow_all_consecutive_when_days_ge_5_and_message_days_ge_3": True,
        "day_tone_allowlist": day_tone_allowlist,
        "forbidden_placeholder_tokens": [
            "[dpd_min]",
            "[dpd_max]",
            "[campaign_period_days]",
            "<int>",
            "<string>",
        ],
    }
