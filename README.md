# SOC-MLD-Gym: anonymized artifact for review

This archive accompanies the submission *"When Is Reinforcement Learning Worth It
for SOC Allow/Block Response? A Measurement Study on a Live Multi-Tier Range."* It
contains the labeled three-day dataset, the causal feature module, the trace
builder, the environment and training/evaluation code, the per-algorithm tuning and
threshold-sweep tooling, and the result files behind every table and figure in the
paper, including the two public-benchmark replications (CIC-IDS2017, UNSW-NB15).

Author-identifying information has been removed for double-blind review.

## Layout

| Path | Content |
| --- | --- |
| `dataset/traces_3day.csv` | The pooled dataset used in the paper: 2,014 traces, 12,025 windows, 1,134 attack and 880 benign, 41 causal per-IP features. |
| `dataset/traces_run5_main.csv`, `..._run6_...`, `..._run7_...` | The three per-day collections that make up the pooled set. |
| `results/E1_main/` | In-distribution experiment: `summary.csv` (per-policy detection and false-block with exact Clopper-Pearson CIs), `per_trace.csv`, `mcnemar_attack.csv`, `summary_rl_seeds.csv`, `provenance.json`. |
| `results/E6_loco_*/` | Six leave-one-category-out experiments (flood, scan, webrecon, webinj, webauth, adaptive). |
| `results/cic_main/`, `results/unsw_main/` | Replication on the public CIC-IDS2017 and UNSW-NB15 benchmarks: `summary.csv` (per-policy detection and false-block with exact CIs), `mcnemar_attack.csv`, `provenance.json`. |
| `results/tune_cic/`, `results/tune_unsw/` | Per-algorithm hyperparameter + reward search (tuned PPO/DQN) on each public benchmark. |
| `results/sweep_indist/` | Threshold-sweep achievable frontier on the in-distribution test set, the RL seed points, and the dominance check (Fig. 2). |
| `results/sweep_cic_noport/` | Port-shortcut ablation: CIC classifier frontier with `destination_port` removed. |
| `code/socfeat/` | Causal 41-feature extractor (nginx access log + Suricata events). |
| `code/traces/` | Trace builder: interval labeling, per-IP timelines. |
| `code/gym/` | Gymnasium environment, baselines, classifier training and evaluation (`supervised_baseline.py`), `run_decisive.sh` orchestration, per-algorithm tuning (`tune_rl.py`), threshold-sweep frontier (`threshold_sweep.py`), and the public-benchmark adapters (`cic_to_traces.py`, `unsw_to_traces.py`). |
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
The in-distribution comparison replicates on CIC-IDS2017 and UNSW-NB15
(`results/cic_main/`, `results/unsw_main/`): on both, no RL seed meets the
pre-registered beat criterion. A threshold sweep (`results/sweep_indist/`) shows the
classifier's achievable frontier dominates every RL seed at every false-block budget
(20 of 20 seed-classifier pairs); removing the `destination_port` shortcut on CIC
leaves this unchanged (`results/sweep_cic_noport/`).

## Reproduce

1. Create a Python environment with PyTorch (CPU), Stable-Baselines3, Gymnasium, and
   scikit-learn.
2. From `code/gym/`, run `run_decisive.sh` with `dataset/traces_3day.csv` as input.
   It trains PPO and DQN (five seeds), the tuned classifiers, and the rule baselines,
   then evaluates every policy and writes the `summary.csv` files under `results/`.
3. The paper numbers are read directly from those `summary.csv` files.
4. Tuning and the threshold-sweep frontier are reproduced with `tune_rl.py` and
   `threshold_sweep.py` in `code/gym/` (see each file's header for arguments).

## Public benchmarks (CIC-IDS2017, UNSW-NB15)

We do not redistribute the public datasets. Obtain CIC-IDS2017 and UNSW-NB15 from
their official sources, then convert them to the trace format used here with
`code/gym/cic_to_traces.py` and `code/gym/unsw_to_traces.py` (each flow becomes a
single-step trace). Run the same pipeline with `--features-file` and
`--reward-mode sparse` to reproduce `results/cic_main/`, `results/unsw_main/`,
`results/tune_cic/`, `results/tune_unsw/`, and `results/sweep_cic_noport/`.

## Notes

- Split: the three days are pooled and split stratified by scenario (70 percent
  train, 30 percent test, fixed seed), at the trace level. It is not disjoint by
  attack instance; because every method is scored on the identical split this cannot
  favour any of them, and generalization is probed by LOCO, which holds out whole
  attack families and is therefore instance-disjoint.
- Raw packet captures (Suricata `eve.json`) are excluded for size; the derived,
  labeled traces are included in full.
- Known capture limitation: on two of the three days, nine L3/L4 scan and flood
  scenarios were captured incompletely under concurrent adaptive-attacker load
  (about 5 percent of attack traces). The attacks ran in full; this is a capture
  limitation, documented in the paper.
