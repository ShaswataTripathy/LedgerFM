# LedgerFM v0.2: holdout report

Scored once, under the rules fixed in `results/FREEZE_v02.md` (commit 25199c1, code f5e2f27) before any holdout label was read.
Raw numbers: `results/holdout/metrics.json`; scores: `results/holdout/scores/*.npz`; log: `logs/holdout_metrics.log`.

## Commit hashes (history rewrite, 2026-12-10)
The freeze commits held 19 dry-run score files (`results/holdout_dry/scores/*.npz`, 118 MB each), which are over
GitHub's file size limit, so they could not be pushed. The three local commits were rebuilt without those files only.
Every other file is byte-identical (`git diff --stat freeze-v02-original main` lists only those 19 files).
Old -> new: code `f5e2f27` -> `18e13b2`, freeze `25199c1` -> `8c4e5ee`, holdout `1ae5889` -> `0c2276e`.
`FREEZE_v02.md`/`.json` still cite `f5e2f27` (left unedited, since they are frozen). The original commits are kept in local tag
`freeze-v02-original` and in `../LedgerFM-dev_freeze_original_2026-12-10.bundle`.

## Data
IBM AML HI-Large, 2022-08-12..2022-10-04: 54 complete days, 98,483,496 target rows. These rows were never used for any
choice (pretraining, fine-tuning, model selection, blend weights). Blend weights and logit z-scaling come from validation only.

## Note on the run
The first metrics run (2026-12-10 ~00:10) was stopped by hand partway through the 10% level, before it wrote any output
(log kept: `logs/holdout_metrics_partial_run1.log`). The frozen script was then rerun unchanged on the same saved
scores (2026-12-10 11:34-14:30). The overlapping numbers match the first run exactly. This was a recomputation, not a re-tune.

## Primary endpoints (pre-registered)
Mean over 3 seeds of PR-AUC(v0.2 blend) minus PR-AUC(XGBoost), 95% interval from a bootstrap over the 54 days
(B = 1000). A level is a win only if the interval excludes 0.

| Labels | v0.2 blend | XGBoost | Difference | 95% CI | Result |
|---|---|---|---|---|---|
| 100% | .4744 | .4354 | **+.0390** | [.0343, .0434] | win |
| 10%  | .3822 | .3776 | **+.0046** | [.0004, .0083] | win (narrow) |
| 1%   | .1991 | .1601 | **+.0390** | [.0310, .0469] | win |

Three levels, no multiplicity correction (as stated in the freeze). The 10% win would not survive a Bonferroni
correction across three levels (the one-sided bootstrap p is about .018).

## Secondary endpoints
| Labels | v0.2 FM alone - XGBoost | v0.2 blend - v0.1 blend |
|---|---|---|
| 100% | +.0117 [.0044, .0186] | +.0170 [.0127, .0215] |
| 10%  | **-.0811 [-.0915, -.0719]** | +.0058 [.0008, .0104] |
| 1%   | +.0300 [.0205, .0393] | (not pre-registered) |

At 10% labels, the v0.1 blend picked weight 0 on validation, so it equals XGBoost alone.

## Per seed (PR-AUC)
| Labels | Seed | FM | XGBoost | Blend (w on FM) |
|---|---|---|---|---|
| 100% | 0 | .4641 | .4354 | .4885 (.8) |
| 100% | 1 | .4535 | .4354 | .4733 (.9) |
| 100% | 2 | .4235 | .4354 | .4614 (.8) |
| 10% | 0 | .3114 | .3763 | .3683 (.8) |
| 10% | 1 | .2592 | .3766 | .3931 (.7) |
| 10% | 2 | .3188 | .3798 | .3852 (.9) |
| 1% | 0 | .2653 | .2300 | .2922 (.9) |
| 1% | 1 | .0743 | .0744 | .0743 (1.0) |
| 1% | 2 | .2308 | .1760 | .2308 (1.0) |

At 100% labels there is one XGBoost model, shared by all seeds. At 10% and 1% each seed draws its own label subset,
which both models share. v0.1 at 100%: FM .4377, blend .4575.

## Where v0.2 loses or is weak (reported in full)
- **10% labels, FM alone is clearly worse than XGBoost** (-.081). The gain at 10% comes only from blending, and it is small.
- **10% labels, seed 0: the blend loses to XGBoost** (.3683 vs .3763): the blend weight chosen on validation did not
  carry over to the holdout. Seeds 1 and 2 win, and the 3-seed mean is a narrow win.
- **1% labels, seed 1 collapses** for both models (about .074): that label draw is too small to learn from. The blend
  weight was 1.0 (FM only) there and on seed 2, so at 1% the "blend" is mostly the FM alone.
- **Seed spread is large** at 1% (.074-.265 FM) and still visible at 100% (FM .424-.464). Single-seed claims are not reliable.
- All results are on one synthetic dataset family (IBM AML HI-Large); no real bank data. Earlier val results show
  v0.2 is close to XGBoost on hi_medium-like data.

## By week (100%, seed 0)
The blend beats XGBoost in every one of the 8 holdout weeks (week 0: .410 vs .365; week 7: .493 vs .446). No sign of
decay over the 54 days.

## Recall at fixed false-positive rate (100%, seed 0)
Recall at 1% FPR: blend .789, FM .772, XGBoost .707. Recall at 0.1% FPR: blend .495, FM .476, XGBoost .442.

## Conclusion
v0.2 (A1 pretraining, top-2-layer fine-tune at low labels, logit-z blend with XGBoost chosen on validation) beats
XGBoost on the untouched holdout at all three label levels. The gains are clear at 100% and 1% (+.039 each) and small
at 10% (+.005), where the FM alone is worse than XGBoost. v0.2 also beats v0.1 at 100% and 10%.
The holdout is now spent: `HI-Large_Patterns.txt` may be used from here on, and any later change is a post-holdout change.
