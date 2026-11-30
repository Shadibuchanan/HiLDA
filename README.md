# HiLDA

HiLDA tests whether a short directory helps a language model find evidence in long documents.
The model can use a flat list of chunks or open a page of a hierarchical directory with `route`.
It writes `focus` to read selected chunks and `global` to read the whole document. A controller
turns those choices into an attention mask while the model generates its answer.

Two experiments ask different questions. The **refined map** uses PEEK to update per-document notes
after practice questions, then freezes the notes for evaluation. The **quick map** has a fixed directory.
It answers as soon as it opens a chunk. Its neighbor variants also open one or two chunks on either
side of each selection. Both can be compared with full attention and original Declarative Attention (DA).
The runner records visible KV reads and elapsed answer time separately. Masked positions still occupy
the cache, so a reduction in counted reads does not imply the same reduction in runtime.

## Results

These are development results on Gemma 4 31B, one document per cache. Reads, generated tokens and
modeled time are relative to full attention. Intervals are 95% bootstrap intervals over documents.

**Synthetic documents.** On 48 held-out questions from six documents, the refined map answered 46 at
0.55× the reads. DA answered 46 at 2.23× and full attention answered all 48. A solver given only the
final notes, with no document, recovered 43 of the 48 answers. The notes therefore held answers, and
the tie with DA does not show better navigation.

**LooGLE, refined map.** On 50 judged questions from 14 documents, a first-pass map answered 31.
Adding question-driven notes lowered that to 25. The LooGLE systems below use a fixed keyword map.

**LooGLE, fixed map.** 511 questions from 64 documents:

| System | Right | Accuracy | Reads | Tokens | Modeled time |
|---|---|---|---|---|---|
| `full` | 391 | 76.5% | 1.00× | 1.00× | 1.00× |
| `da` | 365 | 71.4% | 1.47× | 2.53× | 2.09× |
| `static_flat` | 284 | 55.6% | 0.52× | 2.00× | 1.39× |
| `quick_flat` | 293 | 57.3% | 0.29× | 0.54× | 0.43× |
| `quick_flat`, then `full` on trouble | 311 | 60.9% | 0.37× | 0.59× | 0.50× |
| `quick_flat`, then `full` on trouble or giving up | 331 | 64.8% | 0.46× | 0.69× | 0.59× |

Full attention beat DA on accuracy and on time. The quick map with both retries used 28% of DA's
modeled time and scored 6.7 points below DA (−11.3 to −1.8).

**Opening neighbors.** On 334 of the 526 development questions (42 documents), with both retries,
`quick_flat` scored 65.6%, `quick_reach1` 69.2% and `quick_reach2` 72.5%. DA scored 68.9% and full
attention 77.2% on the same questions. `quick_reach2` against DA is +3.6 points (−1.1 to +8.4) at
27% of DA's modeled time. Fifty-two further documents are reserved for a confirmation run that has
not finished, so no claim that a map beats DA is supported yet.

**How to read these.**

- "Trouble" means no answer, a detected loop, or the token limit. `scripts/study_report.py` prints
  that retry table from the logged rows, since decoding is greedy.
- "Giving up" means the answer says the text lacks the fact. That rule and the modeled time were
  computed by analysis scripts that are not in this repository.
- Modeled time is `0.1003 s × generated tokens + 2.24 µs × attended reads`, a fit to our own runs.
  The engine masks hidden positions and does not skip them, so wall time follows generated tokens.
- The prompts were written while looking at some of these documents. On the 312 questions from
  documents not inspected before the quick prompt was written, the quick map with both retries is
  6.4 points below DA (−12.9 to +0.4).

To rerun the fixed-map comparison, use the LooGLE commands under [Held-out study](#held-out-study)
with `--model google/gemma-4-31B-it` and the document range in `--first-doc` and `--docs`.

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
├── study.py         # per-document adaptation and held-out evaluation (CLI `hilda-study`)
├── refine.py        # scout evidence and update map notes using PEEK
├── judge.py         # grade free-text answers against references
├── report.py        # tables and plots with document-bootstrap intervals (CLI `hilda-report`)
├── rescore.py       # recomputes stored scores after a metrics change
└── data/            # synthetic planted-fact documents, LooGLE loader, dev/eval split
scripts/
├── pilot.py         # masking proof and memory/latency profile on a real checkpoint
├── study_report.py  # summarize held-out scores, refinement costs and full-attention retries
├── pace_setup.sh    # one-time PACE-ICE environment
├── pace_download.sh # LooGLE file and Gemma 4 12B/31B weights
└── pace/hilda.sbatch
tests/               # run on tiny Llama and Gemma models, no GPU needed
docs/                # project proposal PDF, refinement diagrams
```

## Setup

Use Python 3.11 or newer for refinement and the full test suite. The baseline runner also supports
Python 3.10. The commands below install the reference DA package and the PEEK policy used by the
refinement tests.

```bash
git clone https://github.com/lucidrains/declarative-attention ../declarative-attention
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ../declarative-attention
pip install "peek-ai @ git+https://github.com/zhuohangu/peek.git@8b109771b51126284ea337f23827facde1db05ed"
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

- `hilda-run` defaults to `full,da,static_flat,static_hier`. It also accepts `quick_flat`,
  `quick_reach1` and `quick_reach2`.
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

## Held-out study

Compare a learned flat map with its static starting point on the same synthetic questions. Each
document starts with a fresh map. Only the adaptation questions can change its notes.

```bash
hilda-study --model google/gemma-4-12B-it --dataset synthetic --filler offline \
    --lengths 16000 --docs 1 --systems full,da,static_flat,refined_flat \
    --out results/study-synthetic.jsonl
```

For a fixed-map comparison on real documents, set `HILDA_LOOGLE_PATH` to `longdep_qa.jsonl`.
`--hold-out-all` scores every question. Use a new output path when changing settings because
the runner skips document, question and system combinations already in that file.

```bash
hilda-study --model google/gemma-4-12B-it --dataset loogle --docs 2 --hold-out-all \
    --systems full,da,quick_flat,quick_reach1,quick_reach2 --frozen-views '' \
    --out results/study-loogle.jsonl
python -m hilda.judge --model google/gemma-4-12B-it results/study-loogle.jsonl
python scripts/study_report.py results/study-loogle.jsonl
```

The study writes one JSONL file of answers and a sibling `.maps.jsonl` with the final notes and
review log for each refined map. The report reads free-text grades from the sibling `.judge.jsonl`
when available and otherwise uses the stored answer score. Its intervals resample whole documents.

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

For refined-map jobs, also install PEEK into `~/scratch/hilda/.venv` using the pinned command above.

Submit one job per model. Each job runs the pilot, the synthetic runs with extractive and model-written maps, and
the LooGLE development set, and resubmitting continues where a job stopped.

```bash
MODEL=google/gemma-4-12B-it TAG=g12 DOCS=3 sbatch -p coc-gpu --gres=gpu:l40s:1 -t 12:00:00 scripts/pace/hilda.sbatch
MODEL=google/gemma-4-31B-it TAG=g31 sbatch -p ice-gpu --gres=gpu:h200:1 -t 12:00:00 scripts/pace/hilda.sbatch
```

`STEPS` limits a job to a subset of `pilot,synthetic,llm,loogle`, and `DOCS` sets synthetic documents per length.
The job's log path in `hilda.sbatch` names one user's home directory, so change it to your own before submitting.
