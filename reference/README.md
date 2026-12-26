# The paper's own outputs

These files are the results behind the paper's tables, figures and numbers, saved when its experiments ran.
`scripts/reproduce_paper.py` and `scripts/added_analyses.py` write the same files to `results/` and, after a full run,
compare the two.

| File | What it holds |
|---|---|
| `descriptives.csv` | Full-reasoning accuracy, natural endings, tokens and checkpoints per question set |
| `accuracy_vs_budget.csv` | Accuracy and tokens of full reasoning cut at budgets from 128 tokens up |
| `offline_splits.csv` | One row per split, controller and test set (familiar or MATH-500): tokens, outcomes, both risks, thresholds |
| `offline_summary.csv` | Means over the 60 splits, 2.5th and 97.5th percentiles, share of splits over the 0.1 target (`viol`) |
| `certified_thresholds.csv` | The stop and abstain thresholds Learn-then-Test certified, per split and controller |
| `signal_roles_summary.csv` | AUROC of each signal for the stop and abstain (`abandon`) decisions (mean, 2.5th and 97.5th percentiles). For abstaining, the gain and regret scores are turned round: a high one means full reasoning can still get there |
| `gate_flags.csv` | Share of familiar and MATH-500 questions each novelty gate flagged, per split |
| `by_question_type.csv` | Outcomes on answerable and unanswerable familiar questions, per split |
| `online_summary.csv` | Online streams: risks, accuracy, tokens and audit cost per controller and phase (30 streams). `tokens` includes the audits of the controllers that audit |
| `online_losses.npz` | Per-question losses (0 or 1) of the 30 streams, for the online figure |
| `sensitivity_alpha.csv` | Results at risk targets 0.05 and 0.2 (30 splits) |
| `sensitivity_audit_rate.csv` | Online results at audit rates 0.1 and 0.3 (15 splits) |
| `paired_differences.csv` | Per-split differences between TRIAGE and other controllers |
| `probe_cost.json` | Tokens per forced-answer probe: fixed suffix (`prefill`) and mean decoded answer (`decode`) |
| `synthetic_online.npz` | The synthetic check of the online guarantee (100 runs per stream) |

From `scripts/added_analyses.py`:

| File | What it holds |
|---|---|
| `near_shift_splits.csv` | Fitted and certified on GSM8K questions with at most three solution steps, used on the 147 with four or more plus 49 unanswerable ones: one row per split and controller |
| `ablation_splits.csv` | Answer confidence in place of the stop head or of the abstention head, per split and test set |
| `added_summary.csv` | The two files above averaged over the splits, laid out as `offline_summary.csv` |
| `near_shift_online_summary.csv` | 30 streams of 1,200 of the harder questions, with and without audits and gate |
| `intervals_over_questions.csv` | Differences between controllers, and both risks under shift, with 95% bootstrap intervals over questions; `n_lower` and `n_higher` count the splits where the difference is below or above zero |
| `over_target.csv` | Share of splits over the 0.1 target, and with more losses than chance explains at a true risk of 0.1 (binomial test, 5%) |
| `settings.csv` | TRIAGE with one setting changed at a time, among them those that pilot runs informed |
| `other_numbers.csv` | Single numbers from the paper's text: token use with hindsight, MATH answers fixed and broken by the longer budget |

The `.npz` files load with `numpy.load(path)`; nothing in them can run code. Columns named `lam_s` and `lam_a` are
thresholds; `-1` for `lam_a` means abstention was not certified, `inf` for `lam_s` means never stop early.

Two files were corrected on 26 December 2026. In `online_summary.csv`, controllers with fixed thresholds are no longer
charged for audits, which they do not run; their token counts were too high, risks and accuracies are unchanged. In
`signal_roles_summary.csv`, the gain and regret scores now point the right way for abstaining, which turns each of
those four AUROCs x into 1 - x.
