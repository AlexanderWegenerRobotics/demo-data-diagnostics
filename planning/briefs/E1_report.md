# E1 — Report skeleton and first drafted sections

**Track:** E · **Depends on:** A2 final (done), C4, A5; C3R/D1R land later into placeholders · **Priority:** core · **Runs on:** Mac (Overleaf)

## Goal
An Overleaf project in IEEE conference format (same class as the proposal) with every section present, figures wired to `results/*.png`, and the sections whose results exist drafted in research style (no first person; see `planning/preferences` of the planning chat: concise, plain article, no fancy formatting). Target 8–10 pages. Placeholders for C3R and D1R figures and numbers, clearly marked.

## Inputs
- `proposal.tex` (title, abstract, references to reuse), `planning/01_context.md`, `05_decisions.md` (all), `planning/results/A1,A2,A5,B1,B2,C1,C4_results.md` and their PNGs, `results/*.json` for exact numbers.

## Structure
1. Abstract (rewrite from proposal with actual findings).
2. Introduction: problem; the three diagnostics; contributions as a list of findings, including the negative ones.
3. Related work (from proposal, trimmed).
4. Method: 4.1 quality score (features, 4-feature heuristic), 4.2 coverage (kNN density on spec, relative threshold; trajectory-state density; VAE if C2 lands), 4.3 sufficiency (scaling curve; proxy/pool selection as used in D1R), 4.4 what "task specification" means and the coverage/sufficiency distinction.
5. Experimental setup: RoboMimic-MH/PH + robosuite + BC-RNN (A2 settings, MuJoCo pin); teleop MuJoCo Franka sim data (208 episodes, bimanual, 4 parcels) used offline only; seeds and rollouts.
6. Results, one subsection per RQ:
   - RQ1: ranking vs. tiers on Can and Square (A1, A2), filtering table with all five conditions and the scaling curve; A5 as the real-teleop check and the "labels ≠ quality" note.
   - RQ2: planted-bias detection (C4 ii, table), phase density vs. ACT error (C4 i, negative result, precision-vs-coverage reading), planted gap in Can-PH (C3R, PLACEHOLDER).
   - RQ3: pool-based targeted vs. random (D1R, PLACEHOLDER), with the scaling curve as the reference.
   - RQ4: same features/code across Can, Square, teleop data; VAE vs. kNN (C2, PLACEHOLDER if not done).
7. Limitations and lessons: simulator drift (B2), absolute success below published numbers (version skew), seed noise and rollout counts, single policy class per environment, sim only.
8. Conclusion.

## Rules
- Every number in the text comes from a `results/*.json`; cite the file in a LaTeX comment next to it.
- Figures: `results/*.png` included as-is; one block diagram of the pipeline drawn in draw.io style (export PNG), inputs → three diagnostics → per-region label.
- No first person. Research register. Short sentences.

## Output
- Overleaf project (link in `planning/04_tasks.md`), `report/` folder in the repo with the `.tex`, `.bib`, and figure copies.
- Done when: it compiles, every section has text or a marked placeholder, and the RQ1 and RQ2-offline sections are complete with numbers.
