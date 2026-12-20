# SOC-MLD-Gym: anonymized artifact for review

This archive accompanies the submission *"When Is Reinforcement Learning Worth It
for SOC Response? A Measurement Study on a Live Multi-Tier Range."* It contains the
labeled three-day dataset, the causal feature module, the trace builder, the
environment and training/evaluation code, and the result files behind every table
and figure in the paper.

Author-identifying information has been removed for double-blind review.

## Layout

| Path | Content |
| --- | --- |
| `dataset/traces_3day.csv` | The pooled dataset used in the paper: 2,014 traces, 12,025 windows, 1,134 attack and 880 benign, 41 causal per-IP features. |
| `dataset/traces_run5_main.csv`, `..._run6_...`, `..._run7_...` | The three per-day collections that make up the pooled set. |
| `results/E1_main/` | In-distribution experiment: `summary.csv` (per-policy detection and false-block with exact Clopper-Pearson CIs), `per_trace.csv`, `mcnemar_attack.csv`, `summary_rl_seeds.csv`, `provenance.json`. |
| `results/E6_loco_*/` | Six leave-one-category-out experiments (flood, scan, webrecon, webinj, webauth, adaptive). |
| `code/socfeat/` | Causal 41-feature extractor (nginx access log + Suricata events). |
| `code/traces/` | Trace builder: interval labeling, per-IP timelines. |
| `code/gym/` | Gymnasium environment, baselines, classifier training and evaluation, `run_decisive.sh` (orchestration for the seven experiments). |
| `code/collect/` | Range collection and run-check tooling (defensive side only). |
| `paper_anonymized.pdf` | The anonymized submission PDF. |

## Headline result

On the in-distribution test (355 attack, 262 benign traces):

| Policy | Detection S | hard-FP |
| --- | --- | --- |
| Random forest (tuned) | 0.989 | 0.034 |
| Gradient boosting (tuned) | 0.952 | 0.004 |
| PPO (RL, 5 seeds) | 0.885 +/- 0.034 | 0.086 +/- 0.042 |
| DQN (RL, 5 seeds) | 0.869 +/- 0.011 | 0.030 +/- 0.017 |

A tuned classifier dominates both RL agents on detection and false-block at once.
Under leave-one-category-out, the classifiers collapse on a held-out adaptive
attacker (0.17 detection) while RL holds 0.95, but only by blocking about 48 percent
of benign traffic, which a trivial block-on-alert rule reproduces at 0.91 detection.

## Reproduce

1. Create a Python environment with PyTorch (CPU), Stable-Baselines3, Gymnasium, and
   scikit-learn.
2. From `code/gym/`, run `run_decisive.sh` with `dataset/traces_3day.csv` as input.
   It trains PPO and DQN (five seeds), the tuned classifiers, and the rule baselines,
   then evaluates every policy and writes the `summary.csv` files under `results/`.
3. The paper numbers are read directly from those `summary.csv` files.

## Notes

- Split: the three days are pooled and split stratified by scenario (70 percent
  train, 30 percent test, fixed seed). LOCO holds out one attack family entirely as
  the test set.
- Raw packet captures (Suricata `eve.json`) are excluded for size; the derived,
  labeled traces are included in full.
- Known capture limitation: on two of the three days, nine L3/L4 scan and flood
  scenarios were captured incompletely under concurrent adaptive-attacker load
  (about 5 percent of attack traces). The attacks ran in full; this is a capture
  limitation, documented in the paper.
