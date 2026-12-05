# E2 — Final presentation slides (10 min) + 1-min video storyboard

**Track:** E · **Depends on:** C3R (done), D1R (one slide, placeholder until eval lands) · **Priority:** core

## Goal
A 10-minute talk built around the C3R figure. Research question first, motivation on one slide, white background, little per slide (default Google Slides look). ~10 slides, about one minute each.

## Slide plan
1. Title — "When to Stop Collecting: Quality and Coverage Diagnostics for Teleoperated Demonstration Data"
2. Motivation (the only motivation slide) — collection is the dominant cost; today "enough?" is answered by train → evaluate → collect more
3. Research question — can the data alone, before training, say where a policy will fail and where to collect next? Three sub-questions: quality, coverage, sufficiency
4. Approach — dataset + task spec → quality score / coverage density / sufficiency → per-region label (uncovered / thin / saturated); draw.io-style diagram
5. RQ1 quality — score ranks operators (ρ = 0.73, AUC 0.98, n = 300); filtering by it does not help on Square-MH (all subsets within noise)
6. RQ2 test design — planted gap in Can-PH: train on the half with can y > median, evaluate a 6×6 spawn grid, 2 seeds × 20 rollouts per cell
7. C3R figure (centrepiece) — gap 0.51 vs covered 0.93, ρ = 0.87; control on all 200 demos ρ = 0.18
8. Reading — failure is graded with distance into the gap (0.77 → 0.49 → 0.25); default threshold is conservative, never misses a failing cell
9. RQ3 targeted collection (D1R) — targeted picks 28/30 in the gap vs 15/30 random; success PLACEHOLDER
10. Takeaways — three lines

## Numbers
From results/*.json and planning/results/*_results.md only (C3R_results.md, A1, A2 re-eval). D1R stays marked TBD until its results file exists.

## Video storyboard (1 min, from 01_context.md)
0–15 s policy failing at a gap spawn (Can-PH, y ≈ −0.39) · 15–30 s coverage map with that spawn in the low-density region · 30–45 s 30 demos chosen by density · 45–60 s retrained policy succeeding at the same spawn. Needs D1R checkpoint + robosuite rollout videos.

## Not in scope
Re-running experiments; new figures beyond the approach diagram; the report.

## Report back
Update E2 row in 04_tasks.md; link the deck.
