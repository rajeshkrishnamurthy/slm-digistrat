#!/usr/bin/env python3
import json
import random
from pathlib import Path


ROOT = Path("/Users/rajeshk/.openclaw/projects/slm")
OUT_CASES = ROOT / "harness" / "predue_broad_eval_40_cases.json"
OUT_FREEZE = ROOT / "harness" / "frozen_predue_broad_eval_40.json"
SEED = 42


NORMAL_MORE = [
    "Pre-due customers. Keep communication gentle and reminder based.",
    "Pre-due pool. Soft reminders only.",
    "Pre-due campaign. Keep tone gentle and practical.",
    "Pre-due segment. Keep costs low and reminders polite.",
    "Pre-due reminders. Keep this economical and non-intrusive.",
]

PAST_MORE = [
    "Pre-due segment with defaulted in the past mentioned.",
    "Pre-due users with past delinquency history.",
    "Pre-due base with prior default behavior; keep communication controlled.",
    "Pre-due with history of default in past cycles.",
]


def main() -> int:
    rng = random.Random(SEED)
    rows = []
    for i in range(1, 41):
        days = rng.choice([3, 4, 5, 5, 5, 6, 7])
        past = rng.random() < 0.4
        more = rng.choice(PAST_MORE if past else NORMAL_MORE)
        rows.append(
            {
                "case_id": f"PB{i:03d}",
                "dpd_min": 0,
                "dpd_max": 0,
                "campaign_period_days": days,
                "more_information": more,
            }
        )

    OUT_CASES.write_text(json.dumps(rows, indent=2), encoding="utf-8")

    freeze = {
        "project_root": str(ROOT),
        "dataset_file": str(OUT_CASES),
        "case_ids": [r["case_id"] for r in rows],
        "prompt_file": str(ROOT / "harness" / "locked_prompt_v1_fix2.txt"),
        "validator_profile": "formula_action_cap_max_only",
        "prompt_mode": "derived_constraints",
        "model": "qwen2.5:3b",
        "seed": 42,
        "temperature": 0.0,
        "retries": 1,
        "timeout_sec": 120,
        "ollama_api": "http://127.0.0.1:11434/api/generate",
        "output_root": str(ROOT / "outputs"),
    }
    OUT_FREEZE.write_text(json.dumps(freeze, indent=2), encoding="utf-8")
    print(str(OUT_CASES))
    print(str(OUT_FREEZE))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
