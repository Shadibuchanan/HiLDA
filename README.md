# HiLDA

HiLDA learns and refines hierarchical context maps from prior navigation experiences to enable efficient
Declarative Attention (DA) in long-context language models.

The model reads a document through a map of numbered chunks. It opens a directory page with `route`, exposes
chunks with `focus`, and falls back to `global` when the map misleads it. A controller turns those tags into a
KV-cache mask, so hidden chunks cost no attention reads. Four systems run today: full attention, original DA, and
the static flat and hierarchical maps. Map refinement is next, and [docs/map_refinement_loop.md](docs/map_refinement_loop.md)
diagrams the planned loop.

## Layout

```text
hilda/
├── types.py         # documents, chunks, maps, systems, traces
├── chunking.py      # ~2,048-token chunks that concatenate back to the source
├── maps.py          # extractive and model-written maps, page and root budgets
├── prompt.py        # shared-prefix prompt: chunks first, then instructions, map, question
├── controller.py    # turns route/focus/local/global tags into a visible set of chunks
├── engine.py        # masked greedy decoding with cache rollback after each answer
├── metrics.py       # answer scoring, first-focus precision, KV reads vs. full attention
├── run.py           # experiment runner (CLI `hilda-run`), resumes from its output file
├── report.py        # tables and plots with document-bootstrap intervals (CLI `hilda-report`)
├── rescore.py       # recomputes stored scores after a metrics change
└── data/            # synthetic planted-fact documents, LooGLE loader, dev/eval split
scripts/
├── pilot.py         # masking proof and memory/latency profile on a real checkpoint
├── pace_setup.sh    # one-time PACE-ICE environment
├── pace_download.sh # LooGLE file and Gemma 4 12B/31B weights
└── pace/hilda.sbatch
tests/               # run on tiny Llama and Gemma models, no GPU needed
docs/                # project proposal PDF, refinement diagrams
```

## Setup

Python 3.10 or newer. HiLDA builds on the reference DA package, installed from a clone of
[lucidrains/declarative-attention](https://github.com/lucidrains/declarative-attention) (0.0.8 or later).

```bash
git clone https://github.com/lucidrains/declarative-attention ../declarative-attention
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ../declarative-attention
pip install -e ".[test]"
```

## Tests

```bash
pytest
```

The LooGLE tests are skipped unless `HILDA_LOOGLE_PATH` points at a local copy of LooGLE's
`longdep_qa.jsonl`.

## Running an experiment

```bash
python -m hilda.run --model google/gemma-4-12B-it --dataset synthetic --split dev \
    --lengths 16000,32000,64000 --docs 3 --describer extractive --out results/g12-synthetic.jsonl
```

- `--systems` picks from `full,da,static_flat,static_hier` (all four by default).
- `--dataset loogle` reads LooGLE from `--loogle-path` or `HILDA_LOOGLE_PATH`, and `--docs` is then the total
  number of documents.
- `--describer llm` builds model-written maps, and its tokens are counted as construction cost.
- `--filler offline` swaps the synthetic prose for placeholder text, for smoke tests without LooGLE.
- A rerun with the same `--out` skips every question and system pair that already has a row.

Summarize one or more result files, and rescore them after changing `hilda/metrics.py`:

```bash
hilda-report results/g12-*.jsonl --out results/summary   # summary.md, summary.csv, two plots
python -m hilda.rescore results/*.jsonl                  # rewrites score fields in place
```

## PACE-ICE

Keep everything under `~/scratch/hilda`, since the home quota is small. The batch script expects this layout:

```text
~/scratch/hilda/
├── code/                    # this repo
├── declarative-attention/   # the reference DA clone
├── .venv/  hf/  data/  results/  logs/
```

Copy the code over from a local checkout, then set up the environment and download the weights once:

```bash
git archive HEAD | ssh pace-ice 'mkdir -p ~/scratch/hilda/code && cd ~/scratch/hilda/code && tar -x'
# on PACE, from ~/scratch/hilda/code
mkdir -p ~/scratch/hilda/{logs,data,results}
bash scripts/pace_setup.sh > ~/scratch/hilda/logs/setup.log 2>&1
bash scripts/pace_download.sh > ~/scratch/hilda/logs/download.log 2>&1
```

Submit one job per model. Each job runs the pilot, the synthetic runs with extractive and model-written maps, and
the LooGLE development set, and resubmitting continues where a job stopped.

```bash
MODEL=google/gemma-4-12B-it TAG=g12 DOCS=3 sbatch -p coc-gpu --gres=gpu:l40s:1 -t 12:00:00 scripts/pace/hilda.sbatch
MODEL=google/gemma-4-31B-it TAG=g31 sbatch -p ice-gpu --gres=gpu:h200:1 -t 12:00:00 scripts/pace/hilda.sbatch
```

`STEPS` limits a job to a subset of `pilot,synthetic,llm,loogle`, and `DOCS` sets synthetic documents per length.
The job's log path in `hilda.sbatch` names one user's home directory, so change it to your own before submitting.
