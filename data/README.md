# Data

## Question sets (`questions/`)

| File | Questions | Used in the traces |
|---|---|---|
| `answerable.json` | 360 GSM8K test questions with their answers, and how many steps GSM8K's own solution takes (`steps`, which the shift to harder questions uses) | the first 288 |
| `unanswerable.json` | 120 other GSM8K test questions cut to their last sentence, kept only when no number is left, so the facts needed are missing (`gold` is null) | the first 96 |
| `shift.json` | 120 MATH-500 questions with integer answers, with their level and subject | the first 96 |

`scripts/build_datasets.py` rebuilds these files from the original datasets (shuffles seeded with 0).

## Traces (`traces/`)

Qwen3-0.6B reasoned on each question with sampling (temperature 0.6, top-p 0.95, top-k 20), with a budget of 1024
tokens for GSM8K and 1536 for MATH-500. One batch of 16 MATH questions ran to 2048 tokens; the analysis cuts those
traces at 1536 like the rest. Every 64 tokens, and when it stopped on its own, its answer was forced from a
copy of the cache with a fixed suffix (`...The final answer is $\boxed{`) and read greedily.

| File | What it holds |
|---|---|
| `records.json.gz` | One record per question: `id`, `set`, `gold`, `level`, budget `T`, `nat_end` (token where reasoning ended on its own, or null), `n_tokens`, the reasoning `text`, and its checkpoints |
| `hidden_mid.npy`, `hidden_top.npy` | Hidden states of layers 14 and 28 at each checkpoint (7,353 × 1024, float16), rows in record order, then checkpoint order |
| `question_mid.npy`, `question_top.npy` | The same layers at the last prompt token of each question (480 × 1024), used by the novelty gate |

Each checkpoint has `t` (reasoning tokens so far), `natural` (the model had stopped on its own), `ans` (normalised
forced answer), `raw` (the answer as decoded), `lp_mean` and `lp_first` (mean and first log-probability of the
answer tokens) and `closed` (the answer's closing brace was produced within 10 tokens).

Load everything with `triage.load_records()`, or the evaluation sets with `triage.load_queries()`. To use traces you
generated yourself, pass their folder (`load_records("mytraces")`) or set `TRIAGE_DATA`.

The questions come from GSM8K and MATH (both MIT) and the traces from Qwen3-0.6B (Apache 2.0); see
`../THIRD_PARTY_NOTICES.md`.
