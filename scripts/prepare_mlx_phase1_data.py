#!/usr/bin/env python3
import json
from pathlib import Path
from typing import Dict, Iterable, List


ROOT = Path("/Users/rajeshk/.openclaw/projects/slm")


DEFAULT_INSTRUCTION = (
    "You are a digital communication strategist for debt collection campaigns. "
    "Return strict JSON only with keys strategy_reasoning and actions. "
    "Use only allowed channels and tones for pre_due and low DPD campaigns. "
    "Keep action days staggered across campaign duration."
)


def read_jsonl(path: Path) -> List[Dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def to_prompt(row: Dict, instruction: str) -> str:
    payload = row["input"]
    return (
        f"{instruction}\n\n"
        "Input JSON:\n"
        f"{json.dumps(payload, ensure_ascii=True)}\n\n"
        "Output JSON:"
    )


def to_completion(row: Dict) -> str:
    return json.dumps(row["output"], ensure_ascii=True)


def to_mlx_rows(rows: Iterable[Dict], instruction: str) -> List[Dict]:
    out = []
    for row in rows:
        out.append(
            {
                "prompt": to_prompt(row, instruction),
                "completion": to_completion(row),
            }
        )
    return out


def write_jsonl(path: Path, rows: Iterable[Dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=True) + "\n")


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Prepare MLX SFT data from phase dataset")
    parser.add_argument("--source-dir", type=Path, required=False, default=ROOT / "datasets" / "phase1_pre_due_low")
    parser.add_argument("--train-file", type=str, required=False, default="train_phase1.jsonl")
    parser.add_argument("--dev-file", type=str, required=False, default="dev_phase1.jsonl")
    parser.add_argument("--eval-file", type=str, required=False, default="eval_phase1_holdout.jsonl")
    parser.add_argument("--out-subdir", type=str, required=False, default="mlx_sft")
    parser.add_argument("--instruction", type=str, required=False, default=DEFAULT_INSTRUCTION)
    parser.add_argument("--instruction-file", type=Path, required=False, default=None)
    args = parser.parse_args()

    source_dir = args.source_dir
    out_dir = source_dir / args.out_subdir

    train_rows = read_jsonl(source_dir / args.train_file)
    dev_rows = read_jsonl(source_dir / args.dev_file)
    eval_rows = read_jsonl(source_dir / args.eval_file)

    instruction = args.instruction
    if args.instruction_file is not None:
        instruction = args.instruction_file.read_text(encoding="utf-8").strip()

    mlx_train = to_mlx_rows(train_rows, instruction)
    mlx_valid = to_mlx_rows(dev_rows, instruction)
    mlx_test = to_mlx_rows(eval_rows, instruction)

    write_jsonl(out_dir / "train.jsonl", mlx_train)
    write_jsonl(out_dir / "valid.jsonl", mlx_valid)
    write_jsonl(out_dir / "test.jsonl", mlx_test)

    summary = {
        "source_dir": str(source_dir),
        "out_dir": str(out_dir),
        "train": len(mlx_train),
        "valid": len(mlx_valid),
        "test": len(mlx_test),
        "example_prompt": mlx_train[0]["prompt"] if mlx_train else "",
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
