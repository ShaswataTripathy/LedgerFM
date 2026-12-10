# v0.2 FREEZE (written before any holdout label is read)

Date: 2026-12-09. Code commit: `f5e2f2741251a54b18ec33d02148aac71436e4d5` (private LedgerFM-dev). File hashes: `results/FREEZE_v02.json`.
Everything below was decided on validation only (`results/decisions_v02.md`). After this file is committed the holdout
is scored once (`models/holdout_score.py --real --confirm`, then `models/holdout_metrics.py --real`) and nothing is
re-tuned on it. Any later change is reported as a post-holdout change, never silently.

## Data
- Holdout: IBM AML HI-Large rows 2022-08-12..2022-10-04 (54 complete days, 98,483,496 rows), `data/holdout/aml_hi_large_v02.parquet`.
  Never used for training, selection or inspection; its labels have not been summarised.
- Models are the ones fitted on the HI-Large slice (2022-08-01..08-11): train split for fitting, val split for early stopping,
  blend weights and score transforms. Account histories run on from 1 August into the holdout (`build/holdout_world.py`).
- The sharded build was checked on the slice: tokens and features identical to the in-memory build (`logs/holdout_world_dry.log`),
  and scoring reproduces logged XGBoost val PR-AUC exactly and v0.1's published test PR-AUC (.3319 vs .332) (`logs/holdout_score_dry.log`).
- `HI-Large_Patterns.txt` has not been downloaded; it is not used before this holdout is scored.

## Arms (seed k of the fine-tune is paired with XGBoost seed k at the same label fraction)
| level | v0.2 FM (recipe) | XGBoost | v0.1 reference |
|---|---|---|---|
| 100% labels | a1_both_s0, _s1, _s2 (A1 pretrain, full fine-tune) | xgb (one model) | fm_v01 + blend with xgb |
| 10% labels | c2_top2_lf0.1, _s1, _s2 (top-2-layer fine-tune) | xgb_lf0.1_vl0.1, _s1, _s2 | fm_v01_lf0.1 + blend with xgb_lf0.1 |
| 1% labels | c2_top2_lf0.01, _s1, _s2 | xgb_lf0.01_vl0.01, _s1, _s2 | none |

Low-label runs saw only that fraction of train labels and of val labels (`label_keep(txn_id, frac, seed)`).

## Blend rule (v0.2)
Logit of each model's score, z-scored with the mean and sd of that model's val scores; weight w in {0, .1, ..., 1}
picked by PR-AUC on the val labels the run could see (all val labels at 100%); same transform and weight applied to the holdout.
The v0.1 reference blend uses the same transform with weights picked on all val labels (as in v0.1).

## Metrics
- PRIMARY, one per label level: mean over the 3 seeds of holdout PR-AUC(v0.2 blend) minus the mean over seeds of
  PR-AUC(XGBoost), with a 95% percentile interval from a bootstrap over the 54 days (B = 1000, seed 20261209, same
  resamples for every arm). A level counts as a win only if the interval excludes 0. Three levels, no multiplicity correction (stated).
- Secondary: v0.2 FM alone minus XGBoost; v0.2 blend minus v0.1 blend (100%, 10%); ROC-AUC; recall at 0.1% and 1% FPR;
  PR-AUC by week (weeks from 2022-08-12). Interval computations use 1M equal-count score bins; the bin error of each
  point estimate is reported.
- Everything is reported, including losses. Expected weak spots from val: 100% and 10% labels on hi_medium-like data
  are close to XGBoost; 1% results vary a lot between seeds.

## Known issues found before the freeze (no effect on holdout scoring)
- Training-time val PR-AUC of fine-tunes was computed with head dropout on (fixed in `models/finetune.py` 2026-12-09);
  rescored val is .000-.008 higher for every fine-tune. Blend weights here use the rescored (dropout-off) val scores.
- `models/blend_v02.py` probability clip bug fixed before the Track C decision (see decisions_v02.md).
