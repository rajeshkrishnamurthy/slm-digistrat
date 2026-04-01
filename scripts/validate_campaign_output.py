#!/usr/bin/env python3
import argparse
import json
import sys
from typing import Dict, List, Optional, Set

ALLOWED_CHANNELS = {"Email", "SMS", "WhatsApp", "AI Call"}
ALLOWED_TONES = {"Soft", "Moderate", "Persuasive", "Firm", "Urgent", "Legal"}
REQUIRED_REASONING_KEYS = [
    "dpd_basis",
    "tone_basis",
    "channel_basis",
    "timing_basis",
]
REQUIRED_ACTION_KEYS = ["day", "channel", "tone", "reasoning"]

PAST_DELINQUENCY_KEYWORDS = [
    "past delinquen",
    "previous delinquen",
    "prior delinquen",
    "history of delinquen",
    "repeat delinquen",
    "defaulted in the past",
    "past default",
    "previous default",
    "prior default",
    "history of default",
]

LEGAL_ALLOWED_KEYWORDS = [
    "legal",
    "statutory",
    "legal notice",
    "legal action",
    "acceptable to mention legal",
]

PRE_DUE_TEXT_MARKERS = [
    "pre-due",
    "pre due",
    "predue",
]

PAST_DUE_TEXT_MARKERS = [
    "past-due",
    "past due",
    "post-due",
    "post due",
    "postdue",
]

NEGATED_PRE_DUE_TEXT_MARKERS = [
    "not pre-due",
    "not pre due",
    "non pre-due",
    "non pre due",
    "no longer pre-due",
    "no longer pre due",
]

NEGATED_PAST_DUE_TEXT_MARKERS = [
    "not past-due",
    "not past due",
    "non past-due",
    "non past due",
    "no longer past-due",
    "no longer past due",
    "not post-due",
    "not post due",
    "non post-due",
    "non post due",
]

class DuplicateKeyError(ValueError):
    pass


class PolicyBand:
    PRE_DUE = "pre_due"
    LOW = "low"
    MID = "mid"
    HIGH = "high"
    VERY_HIGH = "very_high"


def _object_pairs_hook(pairs):
    data = {}
    for k, v in pairs:
        if k in data:
            raise DuplicateKeyError(f"duplicate key: {k}")
        data[k] = v
    return data


def load_json_with_duplicate_check(path: str):
    with open(path, "r", encoding="utf-8") as f:
        raw = f.read()
    return json.loads(raw, object_pairs_hook=_object_pairs_hook)


def is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def is_second_half(day: int, period: int) -> bool:
    return day >= (period // 2) + 1


def is_final_third(day: int, period: int) -> bool:
    return day >= ((2 * period) // 3) + 1


def normalized_text(value: object) -> str:
    if not isinstance(value, str):
        return ""
    return value.strip().lower()


def text_has_any(haystack: str, needles: List[str]) -> bool:
    return any(n in haystack for n in needles)


def _collect_reasoning_texts(output_json: Dict) -> List[tuple[str, str]]:
    texts: List[tuple[str, str]] = []
    strategy = output_json.get("strategy_reasoning")
    if isinstance(strategy, list):
        for i, item in enumerate(strategy):
            if isinstance(item, str):
                texts.append((f"strategy_reasoning[{i}]", item))

    actions = output_json.get("actions")
    if isinstance(actions, list):
        for i, action in enumerate(actions):
            if not isinstance(action, dict):
                continue
            reasoning = action.get("reasoning")
            if not isinstance(reasoning, dict):
                continue
            for key in REQUIRED_REASONING_KEYS:
                value = reasoning.get(key)
                if isinstance(value, str):
                    texts.append((f"actions[{i}].reasoning.{key}", value))
    return texts


def _segment_phrase_conflicts(text: str, expect_pre_due: bool) -> bool:
    norm = normalized_text(text)
    if not norm:
        return False

    if expect_pre_due:
        mentions_past_due = text_has_any(norm, PAST_DUE_TEXT_MARKERS)
        mentions_negated_past_due = text_has_any(norm, NEGATED_PAST_DUE_TEXT_MARKERS)
        return mentions_past_due and not mentions_negated_past_due

    mentions_pre_due = text_has_any(norm, PRE_DUE_TEXT_MARKERS)
    mentions_negated_pre_due = text_has_any(norm, NEGATED_PRE_DUE_TEXT_MARKERS)
    return mentions_pre_due and not mentions_negated_pre_due


def segment_classification_errors(input_json: Dict, output_json: Dict) -> List[str]:
    errors: List[str] = []
    dpd_min = input_json.get("dpd_min")
    dpd_max = input_json.get("dpd_max")
    if not is_int(dpd_min) or not is_int(dpd_max):
        return errors

    expect_pre_due = dpd_min == 0 and dpd_max == 0
    expected_label = (
        "pre-due terminology" if expect_pre_due else "past-due/low-dpd terminology (not pre-due)"
    )

    for path, text in _collect_reasoning_texts(output_json):
        if _segment_phrase_conflicts(text, expect_pre_due):
            errors.append(
                f"{path} segment mismatch: expected {expected_label} for input DPD window"
            )
    return errors


def detect_policy_band(dpd_min: int, dpd_max: int, more_information: str) -> str:
    # Exact pre-due special case.
    if dpd_min == 0 and dpd_max == 0:
        return PolicyBand.PRE_DUE

    # Primary rule: policy band is based on dpd_min.
    if dpd_min <= 14:
        return PolicyBand.LOW
    if 15 <= dpd_min <= 45:
        return PolicyBand.MID
    if 46 <= dpd_min <= 89:
        return PolicyBand.HIGH
    if dpd_min >= 90:
        return PolicyBand.VERY_HIGH

    return PolicyBand.LOW


def legal_allowed_by_more_info(more_information: str) -> bool:
    return text_has_any(more_information, LEGAL_ALLOWED_KEYWORDS)


def allowed_tones_for_action(
    band: str,
    day: int,
    period: int,
    dpd_min: int,
    dpd_max: int,
    more_information: str,
) -> Set[str]:
    if band == PolicyBand.PRE_DUE:
        tones = {"Soft"}
        # Exception: pre-due with past delinquency can move to Moderate from
        # the second touch onward (day > 1), even if strict calendar second-half
        # has not started yet.
        if text_has_any(more_information, PAST_DELINQUENCY_KEYWORDS) and day > 1:
            tones.add("Moderate")
        return tones

    if band == PolicyBand.LOW:
        return {"Soft", "Moderate"}

    if band == PolicyBand.MID:
        tones = {"Moderate", "Persuasive"}
        if is_final_third(day, period):
            tones.add("Firm")
        return tones

    if band == PolicyBand.HIGH:
        tones = {"Persuasive", "Firm"}
        if is_second_half(day, period):
            tones.add("Urgent")
            if legal_allowed_by_more_info(more_information):
                tones.add("Legal")
        return tones

    if band == PolicyBand.VERY_HIGH:
        tones = {"Persuasive", "Firm", "Urgent"}
        if is_second_half(day, period):
            tones.add("Legal")
        return tones

    return ALLOWED_TONES


def message_day_bounds(period: int) -> tuple[int, int, int]:
    # n = ceil(period / 2)
    n = (period + 1) // 2
    min_days = max(1, n - 1)
    max_days = min(period, n + 1)
    return n, min_days, max_days


def is_all_consecutive(days: List[int]) -> bool:
    if len(days) < 2:
        return False
    return all(days[i + 1] - days[i] == 1 for i in range(len(days) - 1))


def validate(input_json: Dict, output_json: Dict) -> List[str]:
    errors: List[str] = []

    for req in ["dpd_min", "dpd_max", "campaign_period_days"]:
        if req not in input_json:
            errors.append(f"input missing required field: {req}")

    if errors:
        return errors

    dpd_min = input_json["dpd_min"]
    dpd_max = input_json["dpd_max"]
    period = input_json["campaign_period_days"]
    more_information = normalized_text(input_json.get("more_information", ""))

    if not is_int(dpd_min) or not is_int(dpd_max) or not is_int(period):
        errors.append("input dpd_min/dpd_max/campaign_period_days must be integers")
        return errors

    if dpd_min > dpd_max:
        errors.append("input dpd_min cannot be greater than dpd_max")

    if period <= 0:
        errors.append("campaign_period_days must be > 0")

    if "strategy_reasoning" not in output_json:
        errors.append("missing output field: strategy_reasoning")
    elif not isinstance(output_json["strategy_reasoning"], list):
        errors.append("strategy_reasoning must be an array")
    else:
        n = len(output_json["strategy_reasoning"])
        if n < 3 or n > 5:
            errors.append(f"strategy_reasoning must have 3-5 items, got {n}")

    actions = output_json.get("actions")
    if not isinstance(actions, list):
        errors.append("actions must be an array")
        return errors

    if len(actions) == 0:
        errors.append("actions cannot be empty")
        return errors

    distinct_days = {
        a.get("day")
        for a in actions
        if isinstance(a, dict) and is_int(a.get("day"))
    }
    _, min_message_days, max_message_days = message_day_bounds(period)
    if len(distinct_days) < min_message_days:
        errors.append(
            f"message days below min: got {len(distinct_days)} distinct days, min {min_message_days}"
        )
    if len(distinct_days) > max_message_days:
        errors.append(
            f"message days exceed max: got {len(distinct_days)} distinct days, max {max_message_days}"
        )

    sorted_days = sorted(d for d in distinct_days if is_int(d))
    first_half_end = period // 2
    if period >= 5 and sorted_days:
        has_second_half_day = any(d > first_half_end for d in sorted_days)
        if not has_second_half_day:
            errors.append(
                f"cadence rule failed: campaign >=5 days requires at least one action day in second half (> {first_half_end})"
            )
        if sorted_days[-1] <= first_half_end:
            errors.append(
                f"cadence rule failed: last action day must be in second half (> {first_half_end})"
            )
        if len(sorted_days) >= 3 and is_all_consecutive(sorted_days):
            errors.append(
                "cadence rule failed: disallow tightly clustered all-consecutive action days when campaign >=5 days and message days >=3"
            )

    ai_call_count = sum(
        1 for a in actions if isinstance(a, dict) and a.get("channel") == "AI Call"
    )
    if ai_call_count > 1:
        errors.append(f"AI Call cap exceeded: got {ai_call_count}, max 1")

    band = detect_policy_band(dpd_min, dpd_max, more_information)

    prev_day = None
    legal_rows = []

    for i, action in enumerate(actions):
        prefix = f"actions[{i}]"
        if not isinstance(action, dict):
            errors.append(f"{prefix} must be an object")
            continue

        for req in REQUIRED_ACTION_KEYS:
            if req not in action:
                errors.append(f"{prefix} missing required field: {req}")
        action_keys = set(action.keys())
        expected_action_keys = set(REQUIRED_ACTION_KEYS)
        if action_keys != expected_action_keys:
            extra = action_keys - expected_action_keys
            if extra:
                errors.append(
                    f"{prefix} has unexpected keys: {', '.join(sorted(extra))}"
                )

        if "day" in action:
            day = action["day"]
            if not is_int(day):
                errors.append(f"{prefix}.day must be integer")
            else:
                if day < 1 or day > period:
                    errors.append(f"{prefix}.day {day} outside 1..{period}")
                if prev_day is not None and day < prev_day:
                    errors.append(
                        f"{prefix}.day {day} is less than previous day {prev_day}"
                    )
                prev_day = day

        channel = action.get("channel")
        if channel is not None and channel not in ALLOWED_CHANNELS:
            errors.append(f"{prefix}.channel invalid: {channel}")

        tone = action.get("tone")
        day = action.get("day")
        if tone is not None:
            if tone not in ALLOWED_TONES:
                errors.append(f"{prefix}.tone invalid: {tone}")
            elif is_int(day):
                allowed_tones = allowed_tones_for_action(
                    band, day, period, dpd_min, dpd_max, more_information
                )
                if tone not in allowed_tones:
                    allowed_text = ", ".join(sorted(allowed_tones))
                    errors.append(
                        f"{prefix}.tone {tone} not allowed on day {day} for policy band {band}; "
                        f"allowed: {allowed_text}"
                    )

        reasoning = action.get("reasoning")
        if reasoning is not None:
            if not isinstance(reasoning, dict):
                errors.append(f"{prefix}.reasoning must be an object")
            else:
                keys = set(reasoning.keys())
                required = set(REQUIRED_REASONING_KEYS)
                if keys != required:
                    missing = required - keys
                    extra = keys - required
                    if missing:
                        errors.append(
                            f"{prefix}.reasoning missing keys: {', '.join(sorted(missing))}"
                        )
                    if extra:
                        errors.append(
                            f"{prefix}.reasoning has unexpected keys: {', '.join(sorted(extra))}"
                        )

                for k in REQUIRED_REASONING_KEYS:
                    v = reasoning.get(k)
                    if not isinstance(v, str) or not v.strip():
                        errors.append(
                            f"{prefix}.reasoning.{k} must be a non-empty string"
                        )

        if tone == "Legal":
            legal_rows.append((action.get("day"), action.get("channel")))

    # Legal-action rule from the prompt.
    for day, channel in legal_rows:
        if channel != "Email":
            has_legal_email_same_day = any(
                isinstance(a, dict)
                and a.get("day") == day
                and a.get("channel") == "Email"
                and a.get("tone") == "Legal"
                for a in actions
            )
            if not has_legal_email_same_day:
                errors.append(
                    f"legal-action rule failed: day {day} has Legal via {channel} but no same-day Legal Email"
                )

    errors.extend(segment_classification_errors(input_json, output_json))

    return errors


def _make_scorecard() -> Dict:
    return {
        "checks_total": 0,
        "checks_passed": 0,
        "check_pass_rate": 0,
        "failed_checks": [],
        "categories": {},
        "contract_pass": False,
        "validator_errors": [],
        "score": 0,
    }


def _record_check(scorecard: Dict, category: str, check_id: str, ok: bool, detail: str):
    scorecard["checks_total"] += 1
    if ok:
        scorecard["checks_passed"] += 1

    cat = scorecard["categories"].setdefault(
        category, {"checks_total": 0, "checks_passed": 0, "score": 0}
    )
    cat["checks_total"] += 1
    if ok:
        cat["checks_passed"] += 1

    if not ok:
        scorecard["failed_checks"].append(
            {"category": category, "check_id": check_id, "detail": detail}
        )


def _finalize_scorecard(scorecard: Dict) -> Dict:
    total = scorecard["checks_total"]
    passed = scorecard["checks_passed"]
    scorecard["check_pass_rate"] = int(round((passed / total) * 100)) if total else 0

    for cat in scorecard["categories"].values():
        c_total = cat["checks_total"]
        c_passed = cat["checks_passed"]
        cat["score"] = int(round((c_passed / c_total) * 100)) if c_total else 0

    weights = {
        "json": 20,
        "input": 10,
        "structure": 20,
        "policy": 50,
    }
    weighted_score = 0.0
    total_weight = sum(weights.values())
    for category, weight in weights.items():
        cat_score = scorecard["categories"].get(category, {}).get("score", 0)
        weighted_score += cat_score * weight
    final_score = int(round(weighted_score / total_weight)) if total_weight else 0

    if not scorecard.get("contract_pass", False):
        final_score = min(final_score, 79)

    scorecard["score"] = final_score
    return scorecard


def score_output(
    input_json: Optional[Dict],
    output_json: Optional[Dict],
    json_parse_error: str = "",
) -> Dict:
    scorecard = _make_scorecard()

    _record_check(
        scorecard,
        "json",
        "output_json_parseable",
        bool(output_json is not None and not json_parse_error),
        json_parse_error or "Output is not valid JSON",
    )
    if output_json is None:
        scorecard["contract_pass"] = False
        scorecard["validator_errors"] = [json_parse_error or "Output is not valid JSON."]
        return _finalize_scorecard(scorecard)

    if not isinstance(input_json, dict):
        _record_check(
            scorecard,
            "input",
            "input_shape",
            False,
            "Input must be a JSON object with campaign parameters.",
        )
        return _finalize_scorecard(scorecard)

    input_errors = []
    for req in ["dpd_min", "dpd_max", "campaign_period_days"]:
        if req not in input_json:
            input_errors.append(f"missing input field: {req}")

    has_required_input = len(input_errors) == 0
    _record_check(
        scorecard,
        "input",
        "input_required_fields",
        has_required_input,
        "; ".join(input_errors) if input_errors else "Input has required fields.",
    )
    if not has_required_input:
        return _finalize_scorecard(scorecard)

    dpd_min = input_json["dpd_min"]
    dpd_max = input_json["dpd_max"]
    period = input_json["campaign_period_days"]
    more_information = normalized_text(input_json.get("more_information", ""))

    ints_ok = is_int(dpd_min) and is_int(dpd_max) and is_int(period)
    _record_check(
        scorecard,
        "input",
        "input_types",
        ints_ok,
        "dpd_min, dpd_max, and campaign_period_days must be integers.",
    )
    if not ints_ok:
        return _finalize_scorecard(scorecard)

    _record_check(
        scorecard,
        "input",
        "dpd_range_valid",
        dpd_min <= dpd_max,
        "dpd_min cannot be greater than dpd_max.",
    )
    _record_check(
        scorecard,
        "input",
        "campaign_period_positive",
        period > 0,
        "campaign_period_days must be > 0.",
    )

    strategy_reasoning = output_json.get("strategy_reasoning")
    _record_check(
        scorecard,
        "structure",
        "strategy_reasoning_is_array",
        isinstance(strategy_reasoning, list),
        "strategy_reasoning must be an array.",
    )
    if isinstance(strategy_reasoning, list):
        n = len(strategy_reasoning)
        _record_check(
            scorecard,
            "structure",
            "strategy_reasoning_3_to_5",
            3 <= n <= 5,
            f"strategy_reasoning must have 3-5 items; got {n}.",
        )
    else:
        _record_check(
            scorecard,
            "structure",
            "strategy_reasoning_3_to_5",
            False,
            "strategy_reasoning count check skipped: not an array.",
        )

    actions = output_json.get("actions")
    _record_check(
        scorecard,
        "structure",
        "actions_is_array",
        isinstance(actions, list),
        "actions must be an array.",
    )
    if not isinstance(actions, list):
        return _finalize_scorecard(scorecard)

    _record_check(
        scorecard,
        "structure",
        "actions_non_empty",
        len(actions) > 0,
        "actions cannot be empty.",
    )

    distinct_days = {
        a.get("day")
        for a in actions
        if isinstance(a, dict) and is_int(a.get("day"))
    }
    _, min_message_days, max_message_days = message_day_bounds(period)
    _record_check(
        scorecard,
        "policy",
        "message_days_min_bound",
        len(distinct_days) >= min_message_days,
        f"message days below min: got {len(distinct_days)} distinct days, min {min_message_days}",
    )
    _record_check(
        scorecard,
        "policy",
        "message_days_max_bound",
        len(distinct_days) <= max_message_days,
        f"message days exceed max: got {len(distinct_days)} distinct days, max {max_message_days}",
    )

    sorted_days = sorted(d for d in distinct_days if is_int(d))
    first_half_end = period // 2
    if period >= 5 and sorted_days:
        has_second_half_day = any(d > first_half_end for d in sorted_days)
        _record_check(
            scorecard,
            "policy",
            "cadence_has_second_half_day",
            has_second_half_day,
            f"campaign >=5 days requires at least one action day in second half (> {first_half_end})",
        )
        _record_check(
            scorecard,
            "policy",
            "cadence_last_day_in_second_half",
            sorted_days[-1] > first_half_end,
            f"last action day must be in second half (> {first_half_end})",
        )
        if len(sorted_days) >= 3:
            _record_check(
                scorecard,
                "policy",
                "cadence_not_all_consecutive",
                not is_all_consecutive(sorted_days),
                "disallow tightly clustered all-consecutive action days when campaign >=5 days and message days >=3",
            )

    ai_call_count = sum(
        1 for a in actions if isinstance(a, dict) and a.get("channel") == "AI Call"
    )
    _record_check(
        scorecard,
        "policy",
        "ai_call_cap",
        ai_call_count <= 1,
        f"AI Call cap exceeded: got {ai_call_count}, max 1",
    )

    band = detect_policy_band(dpd_min, dpd_max, more_information)
    segment_errors = segment_classification_errors(input_json, output_json)
    _record_check(
        scorecard,
        "policy",
        "segment_classification_consistency",
        len(segment_errors) == 0,
        segment_errors[0] if segment_errors else "Segment terminology is consistent with input DPD window.",
    )
    prev_day = None
    legal_rows = []

    for i, action in enumerate(actions):
        prefix = f"actions[{i}]"
        is_obj = isinstance(action, dict)
        _record_check(
            scorecard,
            "structure",
            f"{prefix}_is_object",
            is_obj,
            f"{prefix} must be an object.",
        )
        if not is_obj:
            continue

        has_required = all(
            req in action for req in REQUIRED_ACTION_KEYS
        )
        _record_check(
            scorecard,
            "structure",
            f"{prefix}_required_fields",
            has_required,
            f"{prefix} missing one or more required fields: day, channel, tone, reasoning",
        )
        action_keys = set(action.keys())
        expected_action_keys = set(REQUIRED_ACTION_KEYS)
        _record_check(
            scorecard,
            "structure",
            f"{prefix}_exact_action_keys",
            action_keys == expected_action_keys,
            (
                f"{prefix} keys mismatch. missing: "
                f"{', '.join(sorted(expected_action_keys - action_keys)) or '-'}; extra: "
                f"{', '.join(sorted(action_keys - expected_action_keys)) or '-'}"
            ),
        )

        day = action.get("day")
        day_is_int = is_int(day)
        _record_check(
            scorecard,
            "structure",
            f"{prefix}_day_is_int",
            day_is_int,
            f"{prefix}.day must be integer.",
        )
        if day_is_int:
            _record_check(
                scorecard,
                "structure",
                f"{prefix}_day_in_bounds",
                1 <= day <= period,
                f"{prefix}.day {day} outside 1..{period}",
            )
            if prev_day is not None:
                _record_check(
                    scorecard,
                    "structure",
                    f"{prefix}_day_non_decreasing",
                    day >= prev_day,
                    f"{prefix}.day {day} is less than previous day {prev_day}",
                )
            prev_day = day
        else:
            _record_check(
                scorecard,
                "structure",
                f"{prefix}_day_in_bounds",
                False,
                f"{prefix}.day bounds check skipped because day is not integer.",
            )
            if prev_day is not None:
                _record_check(
                    scorecard,
                    "structure",
                    f"{prefix}_day_non_decreasing",
                    False,
                    f"{prefix}.day order check skipped because day is not integer.",
                )

        channel = action.get("channel")
        _record_check(
            scorecard,
            "structure",
            f"{prefix}_channel_enum",
            channel in ALLOWED_CHANNELS,
            f"{prefix}.channel invalid: {channel}",
        )

        tone = action.get("tone")
        tone_enum_ok = tone in ALLOWED_TONES
        _record_check(
            scorecard,
            "structure",
            f"{prefix}_tone_enum",
            tone_enum_ok,
            f"{prefix}.tone invalid: {tone}",
        )
        if tone_enum_ok and day_is_int:
            allowed_tones = allowed_tones_for_action(
                band, day, period, dpd_min, dpd_max, more_information
            )
            _record_check(
                scorecard,
                "policy",
                f"{prefix}_tone_policy",
                tone in allowed_tones,
                (
                    f"{prefix}.tone {tone} not allowed on day {day} for policy band {band}; "
                    f"allowed: {', '.join(sorted(allowed_tones))}"
                ),
            )
        else:
            _record_check(
                scorecard,
                "policy",
                f"{prefix}_tone_policy",
                False,
                f"{prefix}.tone policy check skipped because tone/day is invalid.",
            )

        reasoning = action.get("reasoning")
        reasoning_obj_ok = isinstance(reasoning, dict)
        _record_check(
            scorecard,
            "structure",
            f"{prefix}_reasoning_is_object",
            reasoning_obj_ok,
            f"{prefix}.reasoning must be an object.",
        )
        if reasoning_obj_ok:
            keys = set(reasoning.keys())
            required = set(REQUIRED_REASONING_KEYS)
            _record_check(
                scorecard,
                "structure",
                f"{prefix}_reasoning_exact_keys",
                keys == required,
                (
                    f"{prefix}.reasoning keys mismatch. missing: "
                    f"{', '.join(sorted(required - keys)) or '-'}; extra: "
                    f"{', '.join(sorted(keys - required)) or '-'}"
                ),
            )
            for k in REQUIRED_REASONING_KEYS:
                v = reasoning.get(k)
                _record_check(
                    scorecard,
                    "structure",
                    f"{prefix}_reasoning_{k}_non_empty",
                    isinstance(v, str) and bool(v.strip()),
                    f"{prefix}.reasoning.{k} must be a non-empty string",
                )
        else:
            _record_check(
                scorecard,
                "structure",
                f"{prefix}_reasoning_exact_keys",
                False,
                f"{prefix}.reasoning key check skipped because reasoning is not an object.",
            )
            for k in REQUIRED_REASONING_KEYS:
                _record_check(
                    scorecard,
                    "structure",
                    f"{prefix}_reasoning_{k}_non_empty",
                    False,
                    f"{prefix}.reasoning.{k} must be a non-empty string",
                )

        if tone == "Legal":
            legal_rows.append((day, channel))

    for j, (day, channel) in enumerate(legal_rows):
        if channel != "Email":
            has_legal_email_same_day = any(
                isinstance(a, dict)
                and a.get("day") == day
                and a.get("channel") == "Email"
                and a.get("tone") == "Legal"
                for a in actions
            )
            _record_check(
                scorecard,
                "policy",
                f"legal_pair_{j}",
                has_legal_email_same_day,
                (
                    f"legal-action rule failed: day {day} has Legal via {channel} "
                    "but no same-day Legal Email"
                ),
            )

    validator_errors = validate(input_json, output_json)
    scorecard["validator_errors"] = validator_errors
    scorecard["contract_pass"] = len(validator_errors) == 0

    return _finalize_scorecard(scorecard)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Validate SLM campaign output against business rules"
    )
    parser.add_argument("input_json", help="Path to campaign input JSON")
    parser.add_argument("output_json", help="Path to SLM output JSON")
    args = parser.parse_args()

    try:
        input_obj = load_json_with_duplicate_check(args.input_json)
    except Exception as e:
        print(f"FAIL: invalid input JSON ({e})")
        return 1

    try:
        output_obj = load_json_with_duplicate_check(args.output_json)
    except Exception as e:
        print(f"FAIL: invalid output JSON ({e})")
        return 1

    errors = validate(input_obj, output_obj)
    if errors:
        print("FAIL")
        for err in errors:
            print(f"- {err}")
        return 1

    print("PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
