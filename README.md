# Vibration Trend Classification and Onset Estimation

[![make.fun](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/arvm12gt/vibration-trend-classification/rank.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/arvm12gt/vibration-trend-classification/reward.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

Classify an irregularly sampled vibration series and estimate when its baseline
changed. Entry for the [make.fun bounty](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
($20, winner-take-all).

## What it does

Given one JSON line `{"timestamps": [...], "values": [...]}` (elapsed days,
strictly increasing; positive vibration amplitudes), `main.py` outputs exactly
`{"label": ..., "onset_time": ...}` where the label is one of:

- `sustained_rise` — baseline keeps rising through the end
- `step_stable` — a persistent higher plateau
- `spike_recovery` — a genuine multi-reading, multi-day elevation that recovers
- `no_change` — essentially unchanged (drift and temporary effects do not count)
- `insufficient_data` — too few active readings, too short a span, or a clear
  upward departure only at the very end (rules A / B / C of the brief)

## Approach

Most entrants will threshold or CUSUM the raw samples. This entry is built
around the irregular sampling instead of ignoring it:

- **Floor separation.** Inactive periods log low floor readings (or none).
  The floor is found from the largest gap in the sorted log-values below the
  median, guarded so a real low regime is never mistaken for a floor.
- **Glitch removal.** Isolated readings far from their local median are
  excluded from level estimation only; all confirmation counts use the full
  active set, as the brief requires.
- **Time-aware segmentation.** Log-values are reduced to time-binned medians
  and split by an exact dynamic-programming segmentation (Gaussian cost,
  BIC-style penalty) whose minimum segment is a *time* span (≥7 days), not a
  bin count, so sparse series can still split. The noise scale comes from
  binned successive differences, robust to drift and cycles.
- **Shape-first classification.** Levels, peak elevation, end slope and jump
  structure decide spike vs rise vs step before any threshold; a decaying
  end-of-series tail is recognised as a restart transient, not a departure.
- **Onset by walk-back.** From the detected split (or the start of a spike's
  elevated run) the onset is walked back to the last reading at or below the
  pre-change upper envelope, which adapts to the pre-change spread.

Everything is Python standard library only, deterministic (two runs write
identical bytes), and fast: a 30,000-reading series classifies in ~0.2 s,
well inside the 1.2 s per-case cap.

## Run

```sh
MAKEFUN_INPUT_DIR=/path/to/input MAKEFUN_OUTPUT_DIR=/path/to/output python3 main.py
```

It reads every `<stem>.in` from the input directory and writes the matching
`<stem>.out` to the output directory (defaults `/input` and `/output`).

## Local validation

- **Public examples (house reference checker): 8/8 pass**, including onset
  42.087 vs expected 42.0869 on the gradual-rise case.
- **Own synthetic set (125 cases, 25 per label, ground-truth labels; generator
  not shipped): 68.0% and 77.6% across two seeds (average ~73%)** — the
  synthetic set is deliberately harder than the house cases (gradual rises
  with onsets 5–15 days late, 0.08 dex steps, 0.15 dex / 2-day spikes);
  per-label: insufficient_data 80–88%, no_change 76–92%, spike_recovery
  72–76%, step_stable 68–76%, sustained_rise 40–60%.

## License

MIT — see [LICENSE](LICENSE).
