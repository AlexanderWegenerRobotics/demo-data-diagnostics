# D1R — Pool-based targeted selection vs. random (RQ3, replaces teleop collection)

**Track:** D · **Depends on:** C3R (gap policy, pool, grid, density) · **Priority:** frontier · **Runs on:** same as C3R

## Goal
Test whether a fixed collection budget placed by the diagnostic beats the same budget placed at random. The held-out `c3r_pool` (~100 demos) stands in for "demos you could collect"; selection is by the diagnostic's density over initial can poses.

## Steps
1. Selection strategies, 50 demos each from `c3r_pool`:
   - `targeted_density`: greedy, pick the pool demo whose initial pose has the lowest density under the current training set, add it, recompute density, repeat (batch-mode with diversity by construction).
   - `random`: uniform from the pool, one draw per seed.
   - Optional `targeted_proxy` (D4): disagreement of 5 small MLP policies trained on `c3r_gap_train`, evaluated at each pool demo's initial pose, pick the 50 highest.
2. Train BC-RNN on `c3r_gap_train` + each 50-demo set, 2 seeds each (4–6 runs).
3. Evaluate on C3R's grid with the same rollouts per cell. Report success overall, in the former gap region, and out of it; density map before/after each selection ("step-by-step density" figure); the fraction of selected demos that fell in the gap region.
4. Also the scaling reference from A2 to say what +50 random demos is worth in general.

## Output
- `configs/subsets/d1r_targeted.txt`, `d1r_random_s{0,1}.txt`, `results/d1r_pool_selection.json/.png`, `planning/results/D1R_results.md`.
- Done when: targeted vs. random reported with seeds, in-gap and overall, plus the before/after density maps.

## Not in scope
New demos. Teleop. GP surrogate unless D4 is trivially available.

## Report back
Targeted vs. random success (overall and in-gap) with std over seeds; where the targeted demos landed; whether the proxy variant (if run) differed from density.
