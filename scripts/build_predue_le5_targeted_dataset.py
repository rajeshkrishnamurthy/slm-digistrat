#!/usr/bin/env python3
import json
import random
from pathlib import Path
from typing import Dict, List

import importlib.util


ROOT = Path("/Users/rajeshk/.openclaw/projects/slm")
OUT_DIR = ROOT / "datasets" / "predue_le5_targeted"
SEED = 42

TARGET_TOTAL = 160
TRAIN_N = 120
DEV_N = 20
EVAL_N = 20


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


NORMAL_MORE = [
    "Pre-due customers. Keep communication gentle and reminder based.",
    "Pre-due pool. Soft reminders only.",
    "Pre-due campaign. Keep tone gentle and practical.",
    "Pre-due segment. Keep costs low and reminders polite.",
]

PAST_MORE = [
    "Pre-due segment with defaulted in the past mentioned.",
    "Pre-due users with past delinquency history.",
    "Pre-due base with prior default behavior; keep communication controlled.",
    "Pre-due with history of default in past cycles.",
]

STRATEGY_NORMAL = [
    [
        "This segment is pre-due, so communication remains gentle.",
        "Action days are spaced across the campaign to avoid early clustering.",
        "Low-cost channels are prioritized for reminder efficiency.",
    ],
    [
        "Pre-due outreach is kept soft and non-intrusive.",
        "Touches are staggered so reminders are distributed across timeline.",
        "Channel choices remain cost-aware and practical.",
    ],
]

STRATEGY_PAST = [
    [
        "This segment is pre-due, so communication starts gentle.",
        "Action days are spaced across the campaign to avoid early clustering.",
        "Low-cost channels are prioritized for reminder efficiency.",
        "Past delinquency context supports limited moderate tone after day 1.",
    ],
    [
        "Pre-due messaging remains controlled and economical.",
        "Cadence is staggered with a clear late touchpoint.",
        "Soft tone is used first with moderate reserved for later exception handling.",
        "Historical default behavior justifies careful late-stage moderation.",
    ],
]

CHANNEL_PATTERNS_3 = [
    ["SMS", "Email", "WhatsApp"],
    ["Email", "SMS", "WhatsApp"],
    ["WhatsApp", "Email", "SMS"],
    ["SMS", "WhatsApp", "Email"],
]

CHANNEL_PATTERNS_4 = [
    ["SMS", "Email", "WhatsApp", "SMS"],
    ["Email", "SMS", "WhatsApp", "Email"],
    ["WhatsApp", "Email", "SMS", "WhatsApp"],
    ["SMS", "WhatsApp", "Email", "SMS"],
]


def make_days(days: int, count: int) -> List[int]:
    # Day-1 start is mandatory.
    if count == 3:
        return [1, max(3, (days + 1) // 2), days]
    # count == 4
    return [1, 2, max(3, (days + 1) // 2), days]


def make_row(days: int, past_default: bool, rng: random.Random) -> Dict:
    count = 4 if (days == 5 and rng.random() < 0.35) else 3
    action_days = make_days(days, count)
    channels = rng.choice(CHANNEL_PATTERNS_4 if count == 4 else CHANNEL_PATTERNS_3)

    more_information = rng.choice(PAST_MORE if past_default else NORMAL_MORE)
    strategy = rng.choice(STRATEGY_PAST if past_default else STRATEGY_NORMAL)

    actions = []
    for idx, day in enumerate(action_days):
        tone = "Soft"
        if past_default and day > 1 and idx == len(action_days) - 1:
            tone = "Moderate"
        actions.append(
            {
                "day": int(day),
                "channel": channels[idx],
                "tone": tone,
                "reasoning": {
                    "dpd_basis": "This campaign is pre-due with dpd_min 0 and dpd_max 0.",
                    "tone_basis": (
                        "Moderate is allowed after day 1 because past delinquency is indicated."
                        if tone == "Moderate"
                        else "Soft is valid for pre-due communication."
                    ),
                    "channel_basis": "Channel is selected for a cost-aware reminder sequence.",
                    "timing_basis": "This day is chosen to keep reminders spaced across the campaign.",
                },
            }
        )

    return {
        "input": {
            "dpd_min": 0,
            "dpd_max": 0,
            "campaign_period_days": int(days),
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


def main() -> int:
    rng = random.Random(SEED)
    validator = load_validator()

    rows: List[Dict] = []
    while len(rows) < TARGET_TOTAL:
        days = rng.choice([5, 5, 5, 4, 3])  # overweight 5-day
        past_default = rng.random() < 0.4
        row = make_row(days, past_default, rng)
        errs = validate_profile_errors(validator, row["input"], row["output"])
        if not errs:
            rows.append(row)

    rng.shuffle(rows)
    train = rows[:TRAIN_N]
    dev = rows[TRAIN_N:TRAIN_N + DEV_N]
    eval_rows = rows[TRAIN_N + DEV_N:TRAIN_N + DEV_N + EVAL_N]

    write_jsonl(OUT_DIR / "all.jsonl", rows)
    write_jsonl(OUT_DIR / "train.jsonl", train)
    write_jsonl(OUT_DIR / "dev.jsonl", dev)
    write_jsonl(OUT_DIR / "eval_holdout.jsonl", eval_rows)

    summary = {
        "scope": "predue_le5_targeted",
        "seed": SEED,
        "total_count": len(rows),
        "train_count": len(train),
        "dev_count": len(dev),
        "eval_count": len(eval_rows),
        "files": {
            "all": str(OUT_DIR / "all.jsonl"),
            "train": str(OUT_DIR / "train.jsonl"),
            "dev": str(OUT_DIR / "dev.jsonl"),
            "eval": str(OUT_DIR / "eval_holdout.jsonl"),
        },
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
