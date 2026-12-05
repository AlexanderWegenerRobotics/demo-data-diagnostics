# E2 — Final presentation slides (5 min + 2 min Q&A)

**Track:** E · **Depends on:** C3R (done), D1R (numbers on slide 6, [TBD] until results/D1R_results.md exists) · **Priority:** core

## Goal
A 5-minute talk, ready by Dec 7 (order randomized over Dec 7/9). 6 slides, research question first, white background, little per slide (default Google Slides look). Speaker notes under 60 words per slide; rehearse to 4:50.

Deck: https://claude.ai/artifact/36sRyt1A7nSRY3Brud6gmt

## Slide plan
1. Title + project overview (graded on its own): problem / method / result in three boxes
2. Research question + motivation: data alone, before training → where will it fail, where to collect; collect → train → evaluate → collect more… where?
3. Method in one picture: demos + spec → quality score / kNN coverage density → flag weak demos / collect where density is low
4. RQ1 result: ρ = 0.73 vs. operator tier (Can-MH, n = 300, AUC 0.98); top-200 0.41 vs. random 0.44 vs. all 0.43 on Square-MH (within noise)
5. RQ2 C3R figure: gap 0.51 vs. covered 0.93, ρ = 0.87; all-data control ρ = 0.18
6. RQ3 D1R + takeaway + future work: targeted picks 28/30 in the gap vs. random 15/30; success in gap and overall [TBD]

## Numbers
From results/*.json and planning/results/*_results.md only. Fill slide 6 table and its note from D1R_results.md when it exists.

## Not in scope
Video (not required); new figures; re-running experiments; the report.

## Report back
Update E2 row in 04_tasks.md.
