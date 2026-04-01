#!/usr/bin/env python3
import json
import random
from pathlib import Path
from typing import Dict, List

ROOT = Path('/Users/rajeshk/.openclaw/projects/slm')
SRC = ROOT / 'datasets' / 'predue_le5_targeted'
OUT = ROOT / 'datasets' / 'predue_le5_targeted_reasoning_var'
SEED = 42

TONE_SOFT = [
    'Soft tone is appropriate at this pre-due stage to keep communication gentle.',
    'A soft tone is chosen because pre-due outreach should remain non-confrontational.',
    'Soft wording fits this stage and avoids unnecessary pressure before due status changes.',
    'Soft tone is valid here to encourage action without sounding aggressive.',
    'This touch stays soft because the account is still in a pre-due window.'
]

TONE_MODERATE = [
    'Moderate tone is used here because past delinquency allows a measured escalation after day 1.',
    'A moderate tone is valid at this point due to historical default context in the segment.',
    'This step moves to moderate language to strengthen urgency without becoming firm.',
    'Moderate tone is chosen as a controlled escalation for repeat-risk customers.',
    'At this stage, moderate tone balances reminder intent with higher repayment push.'
]

TIMING_DAY1 = [
    'Day 1 starts the campaign early so the customer gets timely pre-due awareness.',
    'This first-day touch opens the sequence and sets a low-friction reminder baseline.',
    'Day 1 is selected to establish contact early in the campaign timeline.',
    'The campaign begins on day 1 to maximize runway for spaced reminders.',
    'Day 1 is used as the kickoff touchpoint for proactive pre-due communication.'
]

TIMING_MID = [
    'This mid-campaign day keeps spacing healthy and avoids clustering messages too early.',
    'The selected day provides a practical gap from prior outreach, maintaining cadence quality.',
    'This timing reinforces recall while preserving a staggered communication pattern.',
    'A mid-window touchpoint is chosen to sustain momentum without over-communication.',
    'This day is placed to balance reach and spacing across the campaign period.'
]

TIMING_LAST = [
    'This final-phase day ensures the campaign closes with a late reminder in the second half.',
    'The day is placed near campaign end to provide a strong final touchpoint.',
    'This timing is chosen as the closing reminder to maximize end-window visibility.',
    'A late-stage day is used so the final message lands close to campaign completion.',
    'This last touchpoint keeps the cadence complete with a meaningful end-of-window reminder.'
]


def to_prompt(inp: Dict) -> str:
    return (
        'You are a digital communication strategist for debt collection campaigns. '
        'Return strict JSON only with keys strategy_reasoning and actions. '
        'Use only allowed channels and tones for pre_due and low DPD campaigns. '
        'Keep action days staggered across campaign duration.\n\n'
        f'Input JSON:\n{json.dumps(inp, ensure_ascii=True)}\n\n'
        'Output JSON:'
    )


def variant_tone_basis(action: Dict, rng: random.Random) -> str:
    tone = str(action.get('tone', '')).strip().lower()
    if tone == 'moderate':
        return rng.choice(TONE_MODERATE)
    return rng.choice(TONE_SOFT)


def variant_timing_basis(action: Dict, max_day: int, last_day: int, rng: random.Random) -> str:
    day = int(action.get('day', 1))
    if day <= 1:
        return rng.choice(TIMING_DAY1)
    if day == last_day or day >= max_day:
        return rng.choice(TIMING_LAST)
    return rng.choice(TIMING_MID)


def augment_row(row: Dict, rng: random.Random) -> Dict:
    out = json.loads(json.dumps(row['output']))
    actions = out.get('actions', [])
    if not isinstance(actions, list) or not actions:
        return row

    max_day = max(int(a.get('day', 1)) for a in actions)
    for a in actions:
        rsn = a.get('reasoning', {})
        if isinstance(rsn, dict):
            rsn['tone_basis'] = variant_tone_basis(a, rng)
            rsn['timing_basis'] = variant_timing_basis(a, max_day=max_day, last_day=max_day, rng=rng)
            a['reasoning'] = rsn

    return {'input': row['input'], 'output': out}


def write_jsonl(path: Path, rows: List[Dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=True) + '\n')


def load_jsonl(path: Path) -> List[Dict]:
    rows = []
    with path.open('r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def build_mlx_sft(rows: List[Dict], out_dir: Path) -> None:
    mlx_train = []
    for r in rows:
        mlx_train.append({
            'prompt': to_prompt(r['input']),
            'completion': json.dumps(r['output'], ensure_ascii=True),
        })

    n = len(mlx_train)
    n_valid = max(1, int(n * 0.125))
    n_test = max(1, int(n * 0.125))
    n_train = max(1, n - n_valid - n_test)

    train = mlx_train[:n_train]
    valid = mlx_train[n_train:n_train + n_valid]
    test = mlx_train[n_train + n_valid:]
    if not test:
        test = valid[:1]

    write_jsonl(out_dir / 'train.jsonl', train)
    write_jsonl(out_dir / 'valid.jsonl', valid)
    write_jsonl(out_dir / 'test.jsonl', test)
    (out_dir / 'summary.json').write_text(
        json.dumps(
            {
                'source_dir': str(OUT),
                'out_dir': str(out_dir),
                'train': len(train),
                'valid': len(valid),
                'test': len(test),
                'example_prompt': train[0]['prompt'] if train else '',
            },
            indent=2,
        ),
        encoding='utf-8',
    )


def main() -> int:
    rng = random.Random(SEED)

    train_rows = load_jsonl(SRC / 'train.jsonl')
    dev_rows = load_jsonl(SRC / 'dev.jsonl')
    eval_rows = load_jsonl(SRC / 'eval_holdout.jsonl')

    def expand(rows: List[Dict], n_variants: int) -> List[Dict]:
        out = []
        for r in rows:
            out.append(r)
            for _ in range(n_variants):
                out.append(augment_row(r, rng))
        return out

    train_aug = expand(train_rows, n_variants=2)
    dev_aug = expand(dev_rows, n_variants=1)
    eval_aug = eval_rows

    all_rows = train_aug + dev_aug + eval_aug

    write_jsonl(OUT / 'train.jsonl', train_aug)
    write_jsonl(OUT / 'dev.jsonl', dev_aug)
    write_jsonl(OUT / 'eval_holdout.jsonl', eval_aug)
    write_jsonl(OUT / 'all.jsonl', all_rows)

    (OUT / 'summary.json').write_text(
        json.dumps(
            {
                'scope': 'predue_le5_reasoning_variants',
                'seed': SEED,
                'train_count': len(train_aug),
                'dev_count': len(dev_aug),
                'eval_count': len(eval_aug),
                'total_count': len(all_rows),
                'files': {
                    'train': str(OUT / 'train.jsonl'),
                    'dev': str(OUT / 'dev.jsonl'),
                    'eval': str(OUT / 'eval_holdout.jsonl'),
                    'all': str(OUT / 'all.jsonl'),
                },
            },
            indent=2,
        ),
        encoding='utf-8',
    )

    build_mlx_sft(train_aug, OUT / 'mlx_sft')

    print(json.dumps(json.loads((OUT / 'summary.json').read_text()), indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
