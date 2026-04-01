#!/usr/bin/env python3
import json
import random
from pathlib import Path
from typing import Dict, List, Tuple

import importlib.util


ROOT = Path("/Users/rajeshk/.openclaw/projects/slm")
GOLD_FILE = ROOT / "examples" / "gold_outputs_10_v1.json"
OUT_DIR = ROOT / "datasets" / "phase1_pre_due_low"
SEED = 42


def load_validator():
    path = ROOT / "scripts" / "validate_campaign_output.py"
    spec = importlib.util.spec_from_file_location("v", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def spaced_days(period: int, count: int) -> List[int]:
    if count <= 1:
        return [1]
    if count == 2:
        return [1, period]
    if count == 3:
        mid = (period + 1) // 2
        return [1, mid, period]
    if count == 4:
        q1 = max(1, period // 4)
        q2 = max(q1 + 1, period // 2)
        q3 = max(q2 + 1, (3 * period) // 4)
        return sorted(list({1, q1, q2, q3, period}))[:4]
    # Fallback for larger counts.
    step = max(1, period // (count - 1))
    out = [1]
    while len(out) < count - 1:
        out.append(min(period - 1, out[-1] + step))
    out.append(period)
    out = sorted(set(out))
    return out


def choose_channels(day_index: int, total: int) -> str:
    # Keep cost-aware channel mix.
    if day_index == 0:
        return "SMS"
    if day_index == total - 1:
        return "WhatsApp"
    return "Email" if day_index % 2 else "SMS"


def build_actions_pre_due(
    period: int,
    past_default: bool,
    validator,
) -> List[Dict]:
    _, min_days, max_days = validator.message_day_bounds(period)
    count = max(min_days, min(max_days, 3))
    days = spaced_days(period, count)
    actions = []
    for idx, day in enumerate(days):
        tone = "Soft"
        if past_default and day > 1 and idx == len(days) - 1:
            tone = "Moderate"
        channel = choose_channels(idx, len(days))
        actions.append(
            {
                "day": int(day),
                "channel": channel,
                "tone": tone,
                "reasoning": {
                    "dpd_basis": "This campaign is pre-due with dpd_min 0 and dpd_max 0.",
                    "tone_basis": (
                        "Moderate is allowed after day 1 because past delinquency is indicated."
                        if tone == "Moderate"
                        else "Soft is valid for pre-due communication."
                    ),
                    "channel_basis": (
                        "Channel is selected for a cost-aware reminder sequence."
                    ),
                    "timing_basis": "This day is chosen to keep reminders spaced across the campaign.",
                },
            }
        )
    return actions


def build_actions_low(period: int, validator) -> List[Dict]:
    _, min_days, max_days = validator.message_day_bounds(period)
    count = max(min_days, min(max_days, 4))
    days = spaced_days(period, count)
    actions = []
    for idx, day in enumerate(days):
        tone = "Soft" if idx < max(1, len(days) // 2) else "Moderate"
        actions.append(
            {
                "day": int(day),
                "channel": choose_channels(idx, len(days)),
                "tone": tone,
                "reasoning": {
                    "dpd_basis": "DPD is in low band (1 to 15).",
                    "tone_basis": "Low-band policy allows Soft or Moderate only.",
                    "channel_basis": "Channel is selected to balance cost and engagement.",
                    "timing_basis": "Day is selected to maintain staggered campaign cadence.",
                },
            }
        )
    return actions


def strategy_reasoning_pre_due(past_default: bool) -> List[str]:
    base = [
        "This segment is pre-due, so communication remains gentle.",
        "Action days are spaced across the timeline to avoid early clustering.",
        "Low-cost channels are prioritized for reminder efficiency.",
    ]
    if past_default:
        base.append("Past delinquency context supports a limited soft-to-moderate progression after day 1.")
    return base[:5]


def strategy_reasoning_low() -> List[str]:
    return [
        "The campaign is in low DPD band and uses only soft or moderate tone.",
        "Touches are staggered across the campaign instead of clustering in early days.",
        "Channel mix is cost-aware while preserving response potential.",
    ]


def canonicalize_row(row: Dict, validator) -> Dict:
    inp = row["input"]
    out = row["output"]
    if not isinstance(out, dict) or "strategy_reasoning" not in out or "actions" not in out:
        raise ValueError("row output is not in phase1 training schema")
    # Drop legacy action keys if present.
    actions = []
    for a in out.get("actions", []):
        actions.append(
            {
                "day": int(a["day"]),
                "channel": a["channel"],
                "tone": a["tone"],
                "reasoning": {
                    "dpd_basis": a["reasoning"]["dpd_basis"],
                    "tone_basis": a["reasoning"]["tone_basis"],
                    "channel_basis": a["reasoning"]["channel_basis"],
                    "timing_basis": a["reasoning"]["timing_basis"],
                },
            }
        )
    canon = {
        "input": {
            "dpd_min": int(inp["dpd_min"]),
            "dpd_max": int(inp["dpd_max"]),
            "campaign_period_days": int(inp["campaign_period_days"]),
            "more_information": str(inp["more_information"]),
        },
        "output": {
            "strategy_reasoning": list(out["strategy_reasoning"]),
            "actions": actions,
        },
    }
    errs = validate_profile_errors(validator, canon["input"], canon["output"])
    if errs:
        raise ValueError(f"Gold row failed validation: {errs}")
    return canon


def build_synthetic(base_rows: List[Dict], validator) -> List[Dict]:
    rng = random.Random(SEED)
    synth: List[Dict] = []

    pre_due_more = [
        "Pre-due customers. Keep messaging gentle and reminder based.",
        "Pre-due segment. Keep costs very low.",
        "Pre-due pool with no escalation required.",
    ]
    pre_due_past_more = [
        "Pre-due segment with defaulted in the past mentioned.",
        "Pre-due users with past delinquency history.",
        "Pre-due base with prior default behavior; still keep communication controlled.",
    ]
    low_more = [
        "Low DPD campaign. Keep it cost-effective.",
        "Low DPD reminders with practical cadence.",
        "Low DPD segment. Soft reminders preferred.",
        "Low DPD outreach. Balance cost and engagement.",
    ]
    periods = [5, 6, 7, 8, 10, 12, 15]

    for row in base_rows:
        inp = row["input"]
        is_pre_due = inp["dpd_min"] == 0 and inp["dpd_max"] == 0
        for _ in range(16):
            if is_pre_due:
                period = rng.choice(periods)
                past_default = rng.random() < 0.35
                more = rng.choice(pre_due_past_more if past_default else pre_due_more)
                gen_in = {
                    "dpd_min": 0,
                    "dpd_max": 0,
                    "campaign_period_days": period,
                    "more_information": more,
                }
                gen_out = {
                    "strategy_reasoning": strategy_reasoning_pre_due(past_default),
                    "actions": build_actions_pre_due(period, past_default, validator),
                }
            else:
                period = rng.choice(periods)
                dpd_min = rng.choice([1, 2, 3, 5, 7, 10, 12, 14])
                dpd_max = rng.choice([15, 14, 13, 12])
                if dpd_max < dpd_min:
                    dpd_max = 15
                gen_in = {
                    "dpd_min": dpd_min,
                    "dpd_max": dpd_max,
                    "campaign_period_days": period,
                    "more_information": rng.choice(low_more),
                }
                gen_out = {
                    "strategy_reasoning": strategy_reasoning_low(),
                    "actions": build_actions_low(period, validator),
                }

            errs = validate_profile_errors(validator, gen_in, gen_out)
            if not errs:
                synth.append({"input": gen_in, "output": gen_out})
    return synth


def write_jsonl(path: Path, rows: List[Dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=True) + "\n")


def validate_profile_errors(validator, input_json: Dict, output_json: Dict) -> List[str]:
    errs = validator.validate(input_json, output_json)
    return [
        e
        for e in errs
        if not (
            e.startswith("message days below min:")
            or e.startswith("message days exceed max:")
        )
    ]


def split_rows(rows: List[Dict]) -> Tuple[List[Dict], List[Dict], List[Dict]]:
    rng = random.Random(SEED)
    shuffled = list(rows)
    rng.shuffle(shuffled)
    n = len(shuffled)
    n_train = int(n * 0.8)
    n_dev = int(n * 0.1)
    train = shuffled[:n_train]
    dev = shuffled[n_train:n_train + n_dev]
    eval_rows = shuffled[n_train + n_dev:]
    return train, dev, eval_rows


def main() -> int:
    validator = load_validator()
    gold_raw = json.loads(GOLD_FILE.read_text(encoding="utf-8"))

    phase1_gold = []
    skipped_non_schema = 0
    for r in gold_raw:
        i = r["input"]
        if (i["dpd_min"] == 0 and i["dpd_max"] == 0) or (0 <= i["dpd_min"] <= 15 and 0 < i["dpd_max"] <= 15):
            try:
                phase1_gold.append(canonicalize_row(r, validator))
            except ValueError:
                skipped_non_schema += 1

    synthetic = build_synthetic(phase1_gold, validator)

    all_rows = phase1_gold + synthetic
    train, dev, eval_rows = split_rows(all_rows)

    write_jsonl(OUT_DIR / "gold_phase1.jsonl", phase1_gold)
    write_jsonl(OUT_DIR / "synthetic_phase1.jsonl", synthetic)
    write_jsonl(OUT_DIR / "train_phase1.jsonl", train)
    write_jsonl(OUT_DIR / "dev_phase1.jsonl", dev)
    write_jsonl(OUT_DIR / "eval_phase1_holdout.jsonl", eval_rows)
    (OUT_DIR / "summary.json").write_text(
        json.dumps(
            {
                "scope": "phase1_pre_due_low",
                "seed": SEED,
                "gold_count": len(phase1_gold),
                "skipped_non_schema_gold_rows": skipped_non_schema,
                "synthetic_count": len(synthetic),
                "total_count": len(all_rows),
                "train_count": len(train),
                "dev_count": len(dev),
                "eval_count": len(eval_rows),
                "files": {
                    "gold": str(OUT_DIR / "gold_phase1.jsonl"),
                    "synthetic": str(OUT_DIR / "synthetic_phase1.jsonl"),
                    "train": str(OUT_DIR / "train_phase1.jsonl"),
                    "dev": str(OUT_DIR / "dev_phase1.jsonl"),
                    "eval": str(OUT_DIR / "eval_phase1_holdout.jsonl"),
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print((OUT_DIR / "summary.json").read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
