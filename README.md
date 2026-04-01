# SLM Campaign Planner (Baby Steps)

This repo is a sandbox to move from a strong GPT prompt to a reliable small-model workflow.

## What is already set up
- Prompt adapted for small-model use: `prompts/slm_campaign_strategy_v1.txt`
- Sample inputs:
  - `examples/campaign_input_low_dpd.json`
  - `examples/campaign_input_60plus_dpd.json`
- Runner: `scripts/run_slm_campaign.sh`
- Validator gate: `scripts/validate_campaign_output.py`
- Local dashboard server: `scripts/dashboard_server.py`
- Local dashboard UI: `ui/index.html`

## Run one case
```bash
cd /Users/rajeshk/.openclaw/projects/slm
./scripts/run_slm_campaign.sh ./examples/campaign_input_low_dpd.json > ./outputs/low_dpd_run.json
./scripts/validate_campaign_output.py ./examples/campaign_input_low_dpd.json ./outputs/low_dpd_run.json
```

## Run the dashboard
```bash
cd /Users/rajeshk/.openclaw/projects/slm
python3 ./scripts/dashboard_server.py --host 127.0.0.1 --port 8765
```

Open `http://127.0.0.1:8765` in your browser.
The UI shows:
- input normalization
- assembled full prompt
- raw model output
- parsed JSON output
- validator PASS/FAIL and exact errors
- deterministic scorecard:
  - contract pass/fail
  - numeric score (0-100) with policy-heavy weighting
  - category scores (`json`, `input`, `structure`, `policy`)
  - failed check list

## Modal HF/PEFT burst (portable adapters)
Use this for short cloud fine-tune + eval loops that stay compatible with Windows deployment stacks.

```bash
cd /Users/rajeshk/.openclaw/projects/slm
modal run scripts/modal_peft_burst.py \
  --run-label modal_peft_predue_le5_r1 \
  --max-steps 80 \
  --learning-rate 1e-4 \
  --eval-max-new-tokens 350
```

Artifacts are written locally under `outputs/<run-label>/`:
- `summary.json`
- `per_case.json`
- `failures.json`
- `config.json`

Adapter is stored on Modal Volume:
- volume: `slm-peft-adapters`
- path: `/root/adapters/<run-label>`

## Why this matters
For SLMs, prompt quality alone is not enough.
You need a hard validator gate so output quality is measured, not assumed.

## Current status
- Pipeline is fully instrumented end-to-end for local SLM runs.
- Output validity is enforced by a deterministic validator.
- Some cases pass and some fail depending on model behavior; this is expected in early SLM setup.

## Next baby step
Build a small gold dataset:
- 20-30 real input cases
- one expected output JSON per case
- run model output through validator and compare against gold outputs

Then choose one path:
1. Keep model + improve prompt + add output repair layer
2. Fine-tune a small model (LoRA) on your gold dataset
