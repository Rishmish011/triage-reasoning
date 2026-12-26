# TRIAGE: answer, abstain, or think longer

[![tests](https://github.com/Rishmish011/triage-reasoning/actions/workflows/tests.yml/badge.svg)](https://github.com/Rishmish011/triage-reasoning/actions/workflows/tests.yml)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Rishmish011/triage-reasoning/blob/main/notebooks/play_with_triage.ipynb)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Reasoning models keep thinking after their answer has settled, and keep going on questions they cannot solve.
TRIAGE checks in every 64 tokens and makes a three-way call:

- **answer now**, when a probe on the model's hidden states says the current answer will not change with more thinking;
- **abstain**, when a second probe says even full reasoning will fail;
- **think longer**, when a novelty gate finds the question unlike the ones it was calibrated on: it gets a larger
  budget and no early stop.

Both thresholds are certified together with Learn-then-Test, so two risks stay below a target you choose, with high
probability: **R1**, answering early with a different answer than full reasoning would give, and **R2**, abstaining
although full reasoning would have been right. An audited online mode keeps the long-run risk in check when the
questions change. Auditing an early answer needs no answer key, only the answer that full reasoning ends with;
auditing an abstention does need one.

This repository holds the code and data behind the paper *Answer, Abstain, or Think Longer* (preprint coming soon).
Everything runs on a CPU from traces of Qwen3-0.6B that ship with the repository: no GPU and no model download.

## Try it

Open the notebook in Colab with the button above, or locally:

```bash
git clone https://github.com/Rishmish011/triage-reasoning
cd triage-reasoning
pip install -r requirements.txt -e .
jupyter notebook notebooks/play_with_triage.ipynb     # needs jupyter installed
```

Tested on Linux with Python 3.13 and the versions in `requirements.txt`; newer versions should work too.

Or in a few lines of Python:

```python
from triage import load_queries, split, TriageController

Q = load_queries()                                   # 384 GSM8K questions (96 unanswerable), 96 MATH-500 questions
train, calib, test = split(Q["familiar"], seed=1)
ctrl = TriageController(alpha_stop=0.1, alpha_abstain=0.1).fit(train, calib)

ctrl.evaluate(test)                                         # tokens, correct, wrong, abstain, R1, R2
ctrl.evaluate(Q["shift"], extended=Q["shift_extended"])     # unfamiliar questions; the gate sends them to 1536 tokens
ctrl.decide(test[0])                                        # Decision(action='answer', checkpoint=..., tokens=..., ...)

stream = test + Q["shift"]                                  # familiar questions, then unfamiliar ones
log = ctrl.run_online(stream, extended=Q["shift_extended"], audit_rate=0.2)   # one row per question
```

## Results

Means over 60 random splits of the GSM8K questions (45% train the probes, 30% calibrate the thresholds, 25% test),
risk target 0.1 for both risks, certified with probability 0.9. Square brackets hold 95% bootstrap intervals over
questions.

![Correct and wrong answers against reasoning tokens](figures/familiar.png)

| Familiar questions (GSM8K, a quarter unanswerable) | Tokens | Correct | Wrong | Abstain |
|---|---:|---:|---:|---:|
| Full reasoning (1024-token budget) | 843 | 0.532 | 0.468 | 0 |
| Answer confidence (DEER-like) | 602 | 0.498 | 0.502 | 0 |
| Consistency probe (thought-calibration-like) | 610 | 0.513 | 0.487 | 0 |
| **TRIAGE** | **485** | 0.495 | **0.252** | 0.253 |

TRIAGE uses 42% fewer reasoning tokens than full reasoning (358 fewer per question [340, 376]) and gives about half as
many wrong answers, at a cost of 3.7 accuracy points [2.4, 5.1]; when it does answer, it is right 66% of the time
against 53%. On the unanswerable questions (measured without the gate, which flags 4% of familiar questions) it
abstains 78% of the time, after 313 tokens on average instead of 860 tokens of reasoning that ends in a wrong answer.

Abstention does most of the work. Stopping on plain answer confidence with the same abstention head is about as good as
TRIAGE without its gate (454 tokens against 469, no clear difference in correct or wrong answers). Abstaining on answer
confidence, though, could be certified in only 14 of 60 splits, against 48 for the success forecast.

**When the questions change**, some of the thresholds certified on familiar questions break:

![Realized risk per split: familiar questions, harder GSM8K questions, MATH-500](figures/shift_risk.png)

| Splits over the risk target | Harder GSM8K | MATH-500 |
|---|---:|---:|
| Static token budget | 20% | 92% |
| Answer stability (Dynasor-like) | 25% | 100% |
| Answer confidence (DEER-like) | 5% | 0% |
| TRIAGE without the gate | 0% | 63% |
| **TRIAGE** | **0%** | **0%** |

- **Harder GSM8K questions.** Everything is fitted and certified on questions with at most three solution steps, then
  used on those with four or more. TRIAGE takes 647 tokens against 900 for full reasoning and gives 0.417 wrong answers
  per question against 0.526, at a cost of 3.2 accuracy points [1.9, 4.6]. The gate hardly notices this shift (it flags
  7.5% of the questions); here the certified thresholds held by themselves.
- **MATH-500.** The gate flags 94% of these questions and gives them 1536 tokens, so TRIAGE comes close to full
  reasoning at that budget: 1345 tokens and 0.547 correct, against 1381 and 0.562. The default budget of 1024 gives
  0.490 for 984 tokens; the gain over it, 5.8 points [-0.4, 12.2], is not significant on 96 questions. Without the gate,
  TRIAGE gives up too early on MATH and gets 0.346 correct.

**With audits**, on streams of 600 familiar then 600 MATH questions, premature abstention on MATH falls from 0.132 to
0.064, for 162 more tokens per question (to 0.004 with the gate as well), and the answer-stability rule's changed
answers fall from 0.170 to 0.079. On streams of harder GSM8K questions, the stability rule and the static budget go from
20% of streams over the target to none.

`results/summary.md` holds the full tables after a run; the paper's own outputs are in `reference/`.

## Reproduce the paper

```bash
python scripts/reproduce_paper.py        # the main tables: 60 splits, online streams, sensitivity (3-5 minutes)
python scripts/added_analyses.py         # harder GSM8K questions, ablations, settings, intervals (about 10 minutes)
python scripts/synthetic_check.py        # the synthetic check of the online guarantee (under a minute)
python scripts/make_figures.py           # figures/ from results/
pytest                                   # the tests (about a minute)
```

The first two scripts end by comparing their numbers with `reference/`. Probe scores are float32, so their 7th digit
depends on the CPU kernel and thread count your maths library uses, which can flip a few decisions. With OpenBLAS's
AVX-512 kernel on two threads every file comes out bit for bit as the paper's: on a CPU with AVX-512, put
`OPENBLAS_CORETYPE=SkylakeX OPENBLAS_NUM_THREADS=2` before the command. With another setting we tested (OpenBLAS's
Haswell kernel on one thread), 2,812 of the 2,820 per-split results were identical and 15 of the rounded values
changed, TRIAGE's by at most one in the last digit. The largest change: on harder GSM8K questions the consistency probe
was over the target in 8% of splits instead of 10%.

## Regenerate the data (optional)

The traces took about 3.7 hours on two CPU cores; a GPU makes it minutes.

```bash
pip install -r requirements-generate.txt        # CPU-only torch: add --index-url https://download.pytorch.org/whl/cpu
python scripts/build_datasets.py --out rebuilt  # the question sets; identical to data/questions/
python scripts/generate_traces.py --out regenerated
TRIAGE_DATA=regenerated python scripts/reproduce_paper.py
```

Generation samples at temperature 0.6 with fixed seeds. With the pinned versions on two threads of an AVX-512 CPU,
regenerating the paper's first batch of 16 questions gave identical traces: the same reasoning texts, answers,
log-probabilities and hidden states. On other hardware, floating-point differences can change the sampled tokens, so
expect traces that differ in detail and results close to, not equal to, the paper's.

## What is where

| Path | What it holds |
|---|---|
| `triage/core.py` | The method as used for the paper: probes, the answer/abstain/continue simulator, Learn-then-Test, the novelty gates, audited online control, baselines |
| `triage/controller.py` | `TriageController`, the short interface above |
| `triage/data.py` | Loads and saves traces (JSON and NumPy arrays; nothing in the data can run code when opened) |
| `data/` | The question sets and the Qwen3-0.6B traces: 480 questions, 7,353 checkpoints, hidden states of two layers |
| `scripts/` | Reproduce the tables, run the added analyses and the synthetic check, draw the figures, rebuild the data |
| `notebooks/` | The notebook to play with |
| `reference/` | The paper's own outputs, for comparison |
| `figures/` | The paper's figures, drawn by `scripts/make_figures.py` |
| `tests/` | Tests, run on every push by GitHub Actions |

## The method in brief

- **Two probes, one per decision.** Logistic regressions on PCA-reduced hidden states (layers 14 and 28) plus seven
  scalar features. The consistency probe predicts whether the current answer equals the full-budget answer, the
  success forecast whether full reasoning will be right. R1 depends only on the first and R2 only on the second. The
  *gain* from thinking longer, which some controllers forecast instead, is wrong answers fixed minus right answers
  broken: the right quantity for trading accuracy against compute, but neither of the two risks. As a stopping signal
  the gain forecaster trails here (AUROC 0.67 against 0.89 for the consistency probe).
- **Certified thresholds.** A grid of candidate thresholds fixed from training scores; exact binomial p-values for
  both risks, combined by their maximum; fixed-sequence testing along each abstention level and weighted Bonferroni
  across levels; the certified pair with the fewest calibration tokens is used, and full reasoning if none is certified.
- **Novelty gate.** Mahalanobis distance of the prompt's hidden state in a 32-dimensional PCA space plus its residual
  norm, turned into a conformal p-value; questions at or below 0.05 get 1536 tokens and no early stop. At most 5% of
  familiar questions are flagged, in expectation, and the gate never increases the risk.
- **Audited online control.** A random 20% of early decisions are continued to the full budget, which shows whether
  stopping changed the answer or, given the right answer, whether abstaining was premature. After each question a
  threshold offset moves by `θ ← θ + η(Bℓ/π − α)`, clipped to `[0, θ̄ + η/π]`. For any stream, the long-run risk is at
  most `α + (θ̄ + η/π)/(ηN)` in expectation (0.1125 for 1,200 questions).

## Limitations

- One small model (Qwen3-0.6B), math questions only, 480 questions in all. The splits share questions, and MATH-500 is
  the same 96 questions in every split, so read the intervals over questions, not only the share of splits.
- The baselines are re-implementations in the spirit of DEER, Dynasor, LYNX, thought calibration, Re-FORC and
  Conformal Thinking, not their authors' code.
- The certificate covers questions like the calibration ones. The gate catches a shift as large as GSM8K to MATH-500
  but hardly sees the one to harder GSM8K questions, where the thresholds held although nothing guaranteed it. Under
  such shifts, only the audited online mode carries a guarantee.
- The gate's residual term was added after looking at MATH data; the Mahalanobis-only gate, chosen beforehand, also
  kept every split within the risk target. Pilot runs on some of the same questions informed other settings, which
  `reference/settings.csv` varies: with 96 principal components instead of 48, abstention is certified in only 3 of 60
  splits and wrong answers stay at 0.474; with 24, in 59 splits.
- Tokens are counted, not energy or time. Each forced-answer probe adds 31 prompt tokens and 3.4 generated tokens on
  average, which the token counts above leave out. Counted at par with reasoning tokens, they cut TRIAGE's saving on
  familiar questions from 42% to 14%.


## License and credits

Code: MIT, see [LICENSE](LICENSE). The questions come from GSM8K (OpenAI, MIT) and MATH (Hendrycks et al., MIT)
through the MATH-500 subset (OpenAI's PRM800K, MIT); the traces were generated with Qwen3-0.6B (Apache 2.0).
See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

To cite this code, use [CITATION.cff](CITATION.cff); the paper reference will be added once the preprint is out.
