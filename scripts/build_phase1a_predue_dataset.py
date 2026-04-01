#!/usr/bin/env python3
import json
import random
from pathlib import Path
from typing import Dict, List, Tuple

import importlib.util


ROOT = Path("/Users/rajeshk/.openclaw/projects/slm")
GOLD_FILE = ROOT / "examples" / "gold_outputs_10_v1.json"
OUT_DIR = ROOT / "datasets" / "phase1a_predue_only"
SEED = 42

TARGET_TRAIN = 220
TARGET_DEV = 30
TARGET_EVAL = 50

NORMAL_MORE = [
    "Pre-due customers. Keep communication gentle and reminder based. Keep cost low.",
    "Pre-due pool. Soft reminders only.",
    "Pre-due campaign. Keep tone gentle and practical.",
    "Pre-due customers. No escalation required; maintain polite reminders.",
    "Pre-due reminders. Keep this economical and non-intrusive.",
    "Pre-due segment. Use a soft cadence across the campaign.",
]

PAST_MORE = [
    "Pre-due segment with defaulted in the past mentioned.",
    "Pre-due users with past delinquency history.",
    "Pre-due base with prior default behavior; keep communication controlled.",
    "Pre-due segment with historical defaults. Soft to moderate only after day 1.",
]

REASONING_VARIANTS = [
    {
        "dpd_basis": "This campaign is pre-due with dpd_min 0 and dpd_max 0.",
        "tone_basis_soft": "Soft is valid for pre-due communication.",
        "tone_basis_mod": "Moderate is allowed after day 1 because past delinquency is indicated.",
        "channel_basis": "Channel is selected for a cost-aware reminder sequence.",
        "timing_basis": "This day is chosen to keep reminders spaced across the campaign.",
    },
    {
        "dpd_basis": "The account remains pre-due throughout this campaign window.",
        "tone_basis_soft": "Soft tone aligns with pre-due policy and avoids unnecessary pressure.",
        "tone_basis_mod": "Past default signal allows a controlled Moderate tone after day 1.",
        "channel_basis": "This channel balances reach and campaign cost.",
        "timing_basis": "Timing is staggered to avoid clustering early touches.",
    },
    {
        "dpd_basis": "DPD range is exactly pre-due and does not require delinquency escalation.",
        "tone_basis_soft": "Soft is the baseline tone for pre-due reminders.",
        "tone_basis_mod": "Moderate is used only after day 1 under past-delinquency exception.",
        "channel_basis": "Selected channel supports practical reminder delivery at low cost.",
        "timing_basis": "This day supports even spacing across the campaign timeline.",
    },
]

STRATEGY_VARIANTS_NORMAL = [
    [
        "This segment is pre-due, so communication remains gentle.",
        "Action days are spaced across the timeline to avoid early clustering.",
        "Low-cost channels are prioritized for reminder efficiency.",
    ],
    [
        "Pre-due outreach is kept soft and non-intrusive.",
        "The schedule is staggered so reminders are spread across the campaign.",
        "Channel choices prioritize cost control with practical reach.",
    ],
    [
        "This campaign handles pre-due accounts with conservative messaging.",
        "Touches are distributed across early and later days for healthier cadence.",
        "Economical channels are preferred while keeping reminder effectiveness.",
    ],
]

STRATEGY_VARIANTS_PAST = [
    [
        "This segment is pre-due, so communication starts gentle.",
        "Action days are spaced across the timeline to avoid early clustering.",
        "Low-cost channels are prioritized for reminder efficiency.",
        "Past delinquency context supports a limited soft-to-moderate progression after day 1.",
    ],
    [
        "Pre-due messaging remains controlled and cost-aware.",
        "Cadence is staggered to avoid compressing touches in early days.",
        "Soft tone is used first, with moderate reserved for later exception handling.",
        "Past default history justifies a careful late-campaign tone shift.",
    ],
    [
        "The account is pre-due, so escalation is tightly limited.",
        "Reminders are spread across the campaign for balanced cadence.",
        "Channel mix stays economical across all touches.",
        "Historical delinquency allows moderate tone only after day 1.",
    ],
]


def load_validator():
    spec = importlib.util.spec_from_file_location(
        "validator", ROOT / "scripts" / "validate_campaign_output.py"
    )
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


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


def read_phase1_gold() -> List[Dict]:
    rows = json.loads(GOLD_FILE.read_text(encoding="utf-8"))
    out = []
    for r in rows:
        i = r.get("input", {})
        o = r.get("output", {})
        if i.get("dpd_min") == 0 and i.get("dpd_max") == 0:
            if isinstance(o, dict) and "strategy_reasoning" in o and "actions" in o:
                out.append({"input": i, "output": o})
    return out


def choose_action_count(period: int, rng: random.Random) -> int:
    if period <= 6:
        return 3
    if period <= 8:
        return 3
    if period <= 12:
        return rng.choice([3, 4])
    return rng.choice([4, 5])


def spaced_days(period: int, count: int) -> List[int]:
    # Hard rule from user: always start on day 1.
    if count <= 1:
        return [1]
    if count == 2:
        return [1, period]
    if count == 3:
        return [1, (period + 1) // 2, period]
    if count == 4:
        d2 = max(3, period // 2)
        d3 = max(d2 + 1, (3 * period) // 4)
        return sorted({1, d2, d3, period})
    # count == 5
    d2 = max(3, period // 3)
    d3 = max(d2 + 1, period // 2)
    d4 = max(d3 + 1, (3 * period) // 4)
    return sorted({1, d2, d3, d4, period})


def diversified_channels(num_actions: int, rng: random.Random) -> List[str]:
    # Diverse low-cost ordering; no fixed channel pattern.
    base_patterns = [
        ["SMS", "Email", "WhatsApp", "SMS", "Email"],
        ["Email", "SMS", "WhatsApp", "Email", "SMS"],
        ["WhatsApp", "SMS", "Email", "WhatsApp", "SMS"],
        ["SMS", "WhatsApp", "Email", "SMS", "WhatsApp"],
        ["Email", "WhatsApp", "SMS", "Email", "WhatsApp"],
    ]
    pattern = rng.choice(base_patterns)
    return pattern[:num_actions]


def build_sample(
    period: int,
    past_default: bool,
    more_information: str,
    rng: random.Random,
) -> Dict:
    count = choose_action_count(period, rng)
    days = spaced_days(period, count)
    channels = diversified_channels(len(days), rng)
    reason_tpl = rng.choice(REASONING_VARIANTS)

    actions = []
    for idx, day in enumerate(days):
        tone = "Soft"
        if past_default and day > 1 and idx == len(days) - 1:
            tone = "Moderate"
        actions.append(
            {
                "day": int(day),
                "channel": channels[idx],
                "tone": tone,
                "reasoning": {
                    "dpd_basis": reason_tpl["dpd_basis"],
                    "tone_basis": (
                        reason_tpl["tone_basis_mod"] if tone == "Moderate" else reason_tpl["tone_basis_soft"]
                    ),
                    "channel_basis": reason_tpl["channel_basis"],
                    "timing_basis": reason_tpl["timing_basis"],
                },
            }
        )

    strategy = (
        rng.choice(STRATEGY_VARIANTS_PAST)
        if past_default
        else rng.choice(STRATEGY_VARIANTS_NORMAL)
    )
    return {
        "input": {
            "dpd_min": 0,
            "dpd_max": 0,
            "campaign_period_days": int(period),
            "more_information": more_information,
        },
        "output": {
            "strategy_reasoning": strategy,
            "actions": actions,
        },
    }


def write_jsonl(path: Path, rows: List[Dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=True) + "\n")


def split_exact(rows: List[Dict], train_n: int, dev_n: int, eval_n: int, rng: random.Random):
    total = train_n + dev_n + eval_n
    if len(rows) < total:
        raise ValueError(f"Need {total} rows, got {len(rows)}")
    shuffled = list(rows)
    rng.shuffle(shuffled)
    return (
        shuffled[:train_n],
        shuffled[train_n:train_n + dev_n],
        shuffled[train_n + dev_n:train_n + dev_n + eval_n],
    )


def main() -> int:
    rng = random.Random(SEED)
    validator = load_validator()

    gold_rows = []
    for row in read_phase1_gold():
        errs = validate_profile_errors(validator, row["input"], row["output"])
        if not errs:
            gold_rows.append(row)

    target_total = TARGET_TRAIN + TARGET_DEV + TARGET_EVAL
    synthetic_needed = max(0, target_total - len(gold_rows))
    synthetic_rows = []

    periods = [5, 6, 7, 8, 9, 10, 12, 15]
    while len(synthetic_rows) < synthetic_needed:
        period = rng.choice(periods)
        past_default = rng.random() < 0.4
        more = rng.choice(PAST_MORE if past_default else NORMAL_MORE)
        row = build_sample(period, past_default, more, rng)
        errs = validate_profile_errors(validator, row["input"], row["output"])
        if not errs:
            synthetic_rows.append(row)

    all_rows = gold_rows + synthetic_rows
    train_rows, dev_rows, eval_rows = split_exact(
        all_rows, TARGET_TRAIN, TARGET_DEV, TARGET_EVAL, rng
    )

    write_jsonl(OUT_DIR / "gold_phase1a.jsonl", gold_rows)
    write_jsonl(OUT_DIR / "synthetic_phase1a.jsonl", synthetic_rows)
    write_jsonl(OUT_DIR / "train_phase1a.jsonl", train_rows)
    write_jsonl(OUT_DIR / "dev_phase1a.jsonl", dev_rows)
    write_jsonl(OUT_DIR / "eval_phase1a_holdout.jsonl", eval_rows)

    summary = {
        "scope": "phase1a_predue_only",
        "seed": SEED,
        "rule_day1_start": True,
        "rule_channel_order_diversity": True,
        "gold_count": len(gold_rows),
        "synthetic_count": len(synthetic_rows),
        "total_count": len(all_rows),
        "train_count": len(train_rows),
        "dev_count": len(dev_rows),
        "eval_count": len(eval_rows),
        "files": {
            "gold": str(OUT_DIR / "gold_phase1a.jsonl"),
            "synthetic": str(OUT_DIR / "synthetic_phase1a.jsonl"),
            "train": str(OUT_DIR / "train_phase1a.jsonl"),
            "dev": str(OUT_DIR / "dev_phase1a.jsonl"),
            "eval": str(OUT_DIR / "eval_phase1a_holdout.jsonl"),
        },
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
