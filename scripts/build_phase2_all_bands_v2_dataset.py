#!/usr/bin/env python3
import importlib.util
import json
import random
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path('/Users/rajeshk/.openclaw/projects/slm')
OUT_DIR = ROOT / 'datasets' / 'phase2_all_bands_v2'
SEED = 42


def load_validator():
    path = ROOT / 'scripts' / 'validate_campaign_output.py'
    spec = importlib.util.spec_from_file_location('v', path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def split_rows(rows: List[Dict], seed: int = SEED) -> Tuple[List[Dict], List[Dict], List[Dict]]:
    rng = random.Random(seed)
    shuffled = list(rows)
    rng.shuffle(shuffled)
    n = len(shuffled)
    n_train = int(n * 0.8)
    n_dev = int(n * 0.1)
    train = shuffled[:n_train]
    dev = shuffled[n_train:n_train + n_dev]
    test = shuffled[n_train + n_dev:]
    return train, dev, test


def write_jsonl(path: Path, rows: List[Dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=True) + '\n')


def spaced_days(period: int, count: int) -> List[int]:
    if count <= 1:
        return [1]
    points = [round(1 + i * (period - 1) / (count - 1)) for i in range(count)]
    days = sorted(set(int(p) for p in points))
    d = 1
    while len(days) < count and d <= period:
        if d not in days:
            days.append(d)
        d += 1
    return sorted(days)[:count]


def mk_reasoning(inp: Dict, tone: str, channel: str, day: int, period: int) -> Dict:
    # Keep concise to reduce truncation risk.
    return {
        'dpd_basis': f"DPD range is {inp['dpd_min']}-{inp['dpd_max']} for this campaign.",
        'tone_basis': f"{tone} tone is valid for this day and policy band.",
        'channel_basis': f"{channel} is chosen for balance of cost and response likelihood.",
        'timing_basis': f"Day {day} keeps cadence spread across {period} days.",
    }


def strategy_reasoning(band: str, past: bool, legal_pref: bool) -> List[str]:
    lines = [
        'Tone follows the DPD policy band for this campaign.',
        'Action days are spaced to avoid early clustering.',
        'Channel mix balances recovery intent and communication cost.',
    ]
    if band in ('high', 'very_high'):
        lines.append('Escalation increases in later stages for higher delinquency.')
    if past and band == 'pre_due':
        lines.append('Past default context allows limited late moderate tone.')
    if legal_pref and band in ('high', 'very_high'):
        lines.append('Legal tone is reserved for policy-allowed late stage only.')
    return lines[:5]


def pick_channel(rng: random.Random, band: str, idx: int, last_idx: int, ai_used: bool) -> str:
    # Hard pre-due guardrail: never use AI Call for pre-due in training rows.
    if band == 'pre_due':
        if idx == 0:
            return rng.choice(['SMS', 'Email'])
        if idx == last_idx:
            return rng.choice(['WhatsApp', 'SMS', 'Email'])
        return rng.choice(['SMS', 'Email', 'WhatsApp'])

    if band in ('high', 'very_high') and idx == last_idx and not ai_used and rng.random() < 0.25:
        return 'AI Call'
    if idx == 0:
        return rng.choice(['SMS', 'WhatsApp'])
    if idx == last_idx:
        return rng.choice(['WhatsApp', 'Email', 'SMS'])
    return rng.choice(['SMS', 'Email', 'WhatsApp'])


def choose_tone(allowed: List[str], band: str, idx: int, n: int, day: int, period: int, past: bool, legal_pref: bool) -> str:
    if band == 'pre_due':
        if past and idx == n - 1 and day > 1 and 'Moderate' in allowed:
            return 'Moderate'
        return 'Soft'

    if band == 'low':
        return 'Moderate' if idx >= 1 and 'Moderate' in allowed else 'Soft'

    if band == 'mid':
        if idx == n - 1 and 'Firm' in allowed:
            return 'Firm'
        if idx >= 1 and 'Persuasive' in allowed:
            return 'Persuasive'
        return 'Moderate' if 'Moderate' in allowed else allowed[0]

    if band == 'high':
        if legal_pref and idx == n - 1 and 'Legal' in allowed:
            return 'Legal'
        if idx == n - 1 and 'Urgent' in allowed:
            return 'Urgent'
        if idx >= max(1, n // 2) and 'Firm' in allowed:
            return 'Firm'
        return 'Persuasive' if 'Persuasive' in allowed else allowed[0]

    if legal_pref and idx == n - 1 and 'Legal' in allowed:
        return 'Legal'
    if idx >= max(1, n // 2) and 'Urgent' in allowed:
        return 'Urgent'
    if idx >= 1 and 'Firm' in allowed:
        return 'Firm'
    return 'Persuasive' if 'Persuasive' in allowed else allowed[0]


def generate_output(mod, inp: Dict, rng: random.Random) -> Dict:
    period = int(inp['campaign_period_days'])
    more = (inp.get('more_information') or '').lower()
    dpd_min = int(inp['dpd_min'])
    dpd_max = int(inp['dpd_max'])

    band = mod.detect_policy_band(dpd_min, dpd_max, more)
    _, min_days, max_days = mod.message_day_bounds(period)

    if band == 'pre_due':
        desired_days = min(max_days, max(min_days, 3 if period >= 5 else 2))
    else:
        desired_days = min(max_days, max(min_days, rng.choice([min_days, min(min_days + 1, max_days)])))

    days = spaced_days(period, desired_days)

    past = bool(mod.text_has_any(more, mod.PAST_DELINQUENCY_KEYWORDS))
    legal_pref = bool(mod.legal_allowed_by_more_info(more))

    actions: List[Dict] = []
    ai_used = False
    for idx, day in enumerate(days):
        allowed = sorted(mod.allowed_tones_for_action(band, day, period, dpd_min, dpd_max, more))
        tone = choose_tone(allowed, band, idx, len(days), day, period, past, legal_pref)
        if tone not in allowed:
            tone = allowed[0]

        channel = pick_channel(rng, band, idx, len(days) - 1, ai_used)
        if channel == 'AI Call':
            ai_used = True

        actions.append(
            {
                'day': int(day),
                'channel': channel,
                'tone': tone,
                'reasoning': mk_reasoning(inp, tone, channel, int(day), period),
            }
        )

    # Enforce AI Call cap <=1.
    seen_ai = 0
    for a in actions:
        if a['channel'] == 'AI Call':
            seen_ai += 1
            if seen_ai > 1:
                a['channel'] = 'SMS'
                a['reasoning']['channel_basis'] = 'SMS used to stay within AI Call cap and cost controls.'

    # Legal pair rule for non-email Legal action.
    paired: List[Dict] = []
    for a in actions:
        paired.append(a)
        if a['tone'] == 'Legal' and a['channel'] != 'Email':
            paired.append(
                {
                    'day': a['day'],
                    'channel': 'Email',
                    'tone': 'Legal',
                    'reasoning': mk_reasoning(inp, 'Legal', 'Email', a['day'], period),
                }
            )

    paired.sort(key=lambda x: x['day'])
    return {'strategy_reasoning': strategy_reasoning(band, past, legal_pref), 'actions': paired}


def band_key(inp: Dict) -> str:
    mn, mx = int(inp['dpd_min']), int(inp['dpd_max'])
    if mn == 0 and mx == 0:
        return 'pre_due'
    if mn <= 14:
        return 'low'
    if mn <= 45:
        return 'mid'
    if mn <= 89:
        return 'high'
    return 'very_high'


def build_inputs() -> Dict[str, List[Dict]]:
    pre_due = [
        {'dpd_min': 0, 'dpd_max': 0, 'campaign_period_days': d, 'more_information': m}
        for d in [3, 4, 5, 6, 7]
        for m in [
            'Pre-due segment. Keep communication gentle and low cost.',
            'Pre-due customers. Soft reminder based communication.',
            'Pre-due with history of default in past cycles.',
            'Pre-due users with past delinquency history.',
        ]
    ]

    low = [
        {'dpd_min': mn, 'dpd_max': mx, 'campaign_period_days': d, 'more_information': m}
        for (mn, mx) in [(1, 10), (1, 15), (5, 15), (10, 15)]
        for d in [5, 7, 10]
        for m in [
            'Keep campaign cost-effective and practical.',
            'Soft reminders preferred with gradual progression.',
            'Balance cost and response probability.',
        ]
    ]

    mid = [
        {'dpd_min': mn, 'dpd_max': mx, 'campaign_period_days': d, 'more_information': m}
        for (mn, mx) in [(15, 25), (16, 30), (20, 45), (30, 45)]
        for d in [7, 10, 15]
        for m in [
            'Moderate to persuasive progression is expected.',
            'Can move firm in later stage if required.',
            'Recovery focus with cost still considered.',
        ]
    ]

    high = [
        {'dpd_min': mn, 'dpd_max': mx, 'campaign_period_days': d, 'more_information': m}
        for (mn, mx) in [(46, 60), (55, 89), (70, 89), (46, 89)]
        for d in [7, 10, 15]
        for m in [
            'Recovery is important; cost is secondary.',
            'Escalate in second half with stronger urgency.',
            'Legal mention acceptable when needed for statutory reasons.',
        ]
    ]

    very_high = [
        {'dpd_min': mn, 'dpd_max': mx, 'campaign_period_days': d, 'more_information': m}
        for (mn, mx) in [(90, 120), (90, 180), (120, 365), (95, 140)]
        for d in [7, 10, 15, 30]
        for m in [
            'Defaulting customers; legal mention acceptable.',
            'Recovery is highest priority and legal action acceptable.',
            'Strong escalation allowed in later stages.',
        ]
    ]

    return {
        'pre_due': pre_due,
        'low': low,
        'mid': mid,
        'high': high,
        'very_high': very_high,
    }


def main() -> int:
    mod = load_validator()
    rng = random.Random(SEED)

    inputs_by_band = build_inputs()
    target_per_band = {'pre_due': 120, 'low': 120, 'mid': 120, 'high': 120, 'very_high': 120}

    rows: List[Dict] = []
    rejected = 0
    reject_reasons = Counter()

    for band, inputs in inputs_by_band.items():
        pool = list(inputs)
        rng.shuffle(pool)
        built = 0
        i = 0
        attempts = 0
        max_attempts = target_per_band[band] * 12

        while built < target_per_band[band] and attempts < max_attempts:
            attempts += 1
            inp = dict(pool[i % len(pool)])
            i += 1

            out = generate_output(mod, inp, rng)
            errs = mod.validate(inp, out)
            if errs:
                rejected += 1
                reject_reasons[errs[0]] += 1
                continue

            rows.append({'input': inp, 'output': out})
            built += 1

    rng.shuffle(rows)
    train, dev, test = split_rows(rows)

    write_jsonl(OUT_DIR / 'all_phase2_v2.jsonl', rows)
    write_jsonl(OUT_DIR / 'train_phase2_v2.jsonl', train)
    write_jsonl(OUT_DIR / 'dev_phase2_v2.jsonl', dev)
    write_jsonl(OUT_DIR / 'eval_phase2_v2_holdout.jsonl', test)

    counts = Counter(band_key(r['input']) for r in rows)
    summary = {
        'scope': 'phase2_all_bands_v2',
        'seed': SEED,
        'total_count': len(rows),
        'train_count': len(train),
        'dev_count': len(dev),
        'eval_count': len(test),
        'counts_by_band': dict(counts),
        'rejected_count': rejected,
        'top_rejection_reasons': reject_reasons.most_common(10),
        'files': {
            'all': str(OUT_DIR / 'all_phase2_v2.jsonl'),
            'train': str(OUT_DIR / 'train_phase2_v2.jsonl'),
            'dev': str(OUT_DIR / 'dev_phase2_v2.jsonl'),
            'eval': str(OUT_DIR / 'eval_phase2_v2_holdout.jsonl'),
        },
    }
    (OUT_DIR / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')

    review_rows = []
    for band in ['pre_due', 'low', 'mid', 'high', 'very_high']:
        picked = [r for r in rows if band_key(r['input']) == band][:2]
        review_rows.extend(picked)
    (OUT_DIR / 'review_samples_v2.json').write_text(json.dumps(review_rows, indent=2), encoding='utf-8')

    print(json.dumps(summary, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
