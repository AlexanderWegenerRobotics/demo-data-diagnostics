# 01 — Project context

Course: BU ENG EC518 Robot Learning, Fall 2026, final project. Solo (Alexander Wegener, wegener@bu.edu).
Title: **When to Stop Collecting: Quality and Coverage Diagnostics for Teleoperated Demonstration Data**
Repo: github.com/AlexanderWegenerRobotics/demo-data-diagnostics (public; this is also a portfolio piece for robot-learning / data-engine roles, so the README and plots matter).

## Problem

Imitation-learning policies (Diffusion Policy, ACT) are trained on teleoperated demonstrations. Collection is the dominant cost. Whether a dataset is sufficient is currently judged by training a policy and evaluating it, so teams default to collecting more. Three recurring failures: low-quality demos enter the dataset unnoticed; data is dense in one part of the task and absent elsewhere; there is no principled stopping criterion.

## Proposed solution

An offline diagnostic. Input: a demonstration dataset plus a declared **task specification** (distribution over initial conditions, e.g. object spawn ranges, plus a list of perturbations of interest). Output, before training the target policy:

1. **Quality score** per demonstration, from the trajectory alone (duration, path-length ratio vs. start-to-goal distance, pauses, velocity reversals, jerk, gripper toggles). A simple ranker. Reference: operator skill tiers in RoboMimic-MH; optionally CUPID influence scores.
2. **Coverage map** over the task spec: density of the dataset in a learned latent (VAE over observation-action windows), or kNN density in a hand-picked low-dim state as the cheap version. Candidate conditions sampled from the spec are scored; low density = uncovered. Needs no policy.
3. **Sufficiency estimate** inside covered regions: a cheap proxy for the target policy's uncertainty (ensemble of 5 small MLP policies, disagreement; alternatively a GP surrogate over the spec). High disagreement = thin. Together with the density map this is batch active learning with query synthesis: the next collection batch is placed where it is thin/uncovered.

Per-region label: uncovered / covered-but-thin / saturated. Suspicious demos listed. "Done" = all regions saturated.

Coverage and sufficiency are deliberately separate questions: coverage is breadth (support over the spec, answerable from data alone), sufficiency is depth (marginal gain per region, needs a policy-side signal).

## Research questions

- **RQ1 Quality.** Can quality be scored from the trajectory alone, immediately after the episode? How well does it agree with influence-based scores and operator tiers? Where does it disagree (hypothesis: on recovery demos, which look bad kinematically but matter for coverage)? Does filtering by it improve policy success?
- **RQ2 Coverage.** Does latent/kNN density predict where the trained policy fails? Validated with a planted gap (demos concentrated at one spawn pose, success measured vs. displacement) and with perturbation rollouts.
- **RQ3 Sufficiency.** Does the proxy predict where additional demos still help, so that a fixed budget placed by the diagnostic beats the same budget placed at random?
- **RQ4 Generality.** Same code, unchanged, across RoboMimic tasks and the teleop sim task (and bimanual as stretch).

## Data and environments

| Purpose | Source | Notes |
|---|---|---|
| RQ1, scaling curve | RoboMimic-MH (Lift, Can, Square). 300 demos/task, 6 operators in 3 skill tiers (better/okay/worse). Low-dim first. | Evaluated in robosuite. Train with robomimic's own trainer (BC-RNN or its Diffusion Policy config) — do NOT spend time converting to LeRobot unless a brief says so. |
| RQ2, RQ3 | Alex's own MuJoCo Franka sim with VR teleop (repos below). Existing data: ~120 parcel-sorting episodes, ~200 FMB-assembly episodes, a can-sorting set. Trained ACT sorting checkpoints exist. | Full control of spawn poses (episode_config_server), closed-loop ACT via the orchestrator, perturbations to be added. Collection is ~10–20 s per demo plus resets. |
| Real data | none | Sim only. No hardware for this project. |

Local repos on Alex's Mac (`/Users/alex/Workspace/projects/`):
- `teleop-simulator` — C++ MuJoCo backend. `scripts/episode_config_server.py` serves per-episode spawns (modes: random / fixed / scatter / replay-by-seed); spawn ranges live in `config/tasks/*.yaml` (`spawn:` block = the task spec). `scripts/episode_to_hdf5.py` builds synced training HDF5 from `logs/NNN/`. No perturbation hook yet.
- `teleop-orchestrator` — Python. `teleop_orchestrator/policy_module.py` runs an ACT checkpoint closed-loop through `live/arm_channel.py` (absolute-pose command port). `CommandAuthority` POLICY/HUMAN/HOLD exists (DAgger-style intervention).
- `teleop-policy` — ACT implementation, `scripts/train.py`, `scripts/build_dataset.py`, `scripts/eval_open_loop.py`, configs `configs/act_sorting*.yaml`, dataset loader `dataset/teleop_dataset.py` (HDF5, proprio = pos(3)+rot6d+gripper, optional head dims).

Framing rule for the report/README: the sim is "a MuJoCo simulation of a Franka arm with VR teleoperation". Do not tie the project to Alex's other research (teleop platform, intention recognition, nudging); it is just the data-collection tool.

Compute: local RTX 3090 (24 GB) for ACT training and sim evals; BU SCC for robomimic seed sweeps.

## Key literature

Anchor papers (the proposal builds on these two):
- Agia et al., *CUPID: Curating Data Your Robot Loves with Influence Functions*, CoRL 2025 — influence scores per demo; expensive reference for quality.
- Hejna et al., *Robot Data Curation with Mutual Information Estimators*, RSS 2025 — policy-free ranking on VAE embeddings; basis for the coverage latent.

Curation: Chen, Lessing, Liu, Finn, *Curating Demonstrations using Online Experience* (Demo-SCORE), arXiv 2503.03707 · Zhang et al., *SCIZOR*, arXiv 2505.22626 · *Quality over Quantity* (influence-function curation), arXiv 2603.09056 · Lin et al., *Data Scaling Laws in Imitation Learning*, arXiv 2410.18647.
Active/interactive collection: Hoque et al., *ThriftyDAgger*, CoRL 2021 · Bagatella et al., *Active Fine-Tuning of Generalist Policies*, arXiv 2410.05026 · HIL-SERL (Luo et al. 2024) for the intervention flavor.
Policies/data/tools: Chi et al., *Diffusion Policy*, RSS 2023 · Zhao et al., *ACT*, RSS 2023 · Mandlekar et al., *robomimic*, CoRL 2021 · MimicGen (Mandlekar et al., CoRL 2023) if demos are generated · LeRobot (Cadene et al. 2024) · BoTorch / Gotovos et al. 2013 (level-set estimation) if the GP surrogate is used.

## Deliverables

- Public repo with README leading with the result plots.
- 10-page report (IEEE), sections mirror the proposal: abstract, intro, approach (quality / coverage / sufficiency), experiments per RQ, limitations (incl. translation to humanoid/loco-manipulation coverage), conclusion.
- Presentation slides (white background, little per slide, research question first).
- (Video dropped on 2026-12-04: not required by the final guidelines.)

Dates: presentation Dec 7 or 9, 2026 (5 min + 2 min Q&A, randomized order); final report + code zip by email Dec 17, 2026, 23:59. Report ≥ 6 pages, ≥ 6 references, IEEE format; must state the learning components and that it is not a reproduction.
