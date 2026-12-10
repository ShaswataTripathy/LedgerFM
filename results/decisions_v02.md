# v0.2 decisions (validation only; holdout untouched)

Written 2026-12-08 from results/finetune_v02.jsonl (212 jobs). PR-AUC on all of val; early stopping saw the same
label fraction as training. Means over 3 fine-tune seeds unless n=1.

## Track A: pretraining ablation -> winner A1 (v0.1 recipe, masked + next, causal)

| set | labels | A1 both | A3 next | A4 mask fix | A2 masked (n=1) | A5 bidir->causal (n=1) | A6 bidir (n=1) | scratch (n=1) |
|---|---|---|---|---|---|---|---|---|
| sparkov | 100% | .9890 | .9870 | .9901 | .9891 | .9872 | .9802 | .9649 |
| sparkov | 10% | .9716 | .9574 | .9712 | .9610 | .9652 | .9595 | .8174 |
| hi_large | 100% | .3011 | .3193 | .3083 | .2914 | .2838 | .2729 | .2030 |
| hi_large | 10% | .1576 | .1673 | .1770 | .1390 | .1658 | .1285 | .0701 |
| hi_medium | 100% | .6630 | .6698 | .6637 | .6565 | .6476 | - | .5974 |
| hi_medium | 10% | .5871 | .5763 | .5864 | .5693 | .5508 | - | .4336 |
| li_medium | 100% | .2415 | .2441 | .2379 | .2455 | .2240 | - | .1340 |
| li_medium | 10% | .1739 | .1821 | .1640 | .1089 | .1102 | - | .0639 |
| **mean of 8** | | .3856 | .3879 | .3873 | | | | |

- A1 pretraining-seed spread (s0 vs s1, same fine-tune seed): up to .020 (hi_large 10%), .009 (hi_medium 100%).
- A1, A3 and A4 are within .003 on the 8-cell mean and inside the seed spread on every cell except A3 on
  sparkov 10% (-.014). Rule (simplest within max(.005, spread) of best wins): **A1**, the existing recipe; it needs
  no change, and the B4/B5 continued pretraining already starts from it.
- Masked-only (A2) is clearly worst when frozen (hi_medium .383 vs .606; li_medium .066 vs .187) and at 10% on li_medium.
- Bidirectional (A5/A6) loses on every set by .007-.06, so A6 stops at the screen (rule: must win by >= .01).
  Its weights are still released as a variant (promised publicly).
- Pretraining beats scratch everywhere (e.g. hi_large .301 vs .203; sparkov 10% .972 vs .817).

## Track B: merged in+out ledger (B4) and owner ledger (B5) -> ship as OPTIONS, not default

| set | labels | A1 plain | A1 on merged input | B4 merged | B5 owner |
|---|---|---|---|---|---|
| hi_small | 100% | .586 | .607 | .618 | .595 |
| hi_small | 10% | .498 | .483 | .512 | .511 |
| li_small | 100% | .235 | .246 | .255 | .264 |
| li_small | 10% | .116 | .170 | .147 | .176 |
| hi_medium | 100% | .663 | - | .671 | .664 |
| hi_medium | 10% | .587 | - | .581 | .577 |
| li_medium | 100% | .242 | - | .253 | .254 |
| li_medium | 10% | .174 | - | .181 | .195 |

- Default-on rule: >= .01 gain on an AML medium set and no set losing > .005. Both pass the gain part
  (li_medium: B4 +.011, B5 +.012 / +.021) but both lose on hi_medium at 10% labels (B4 -.006, B5 -.010, B5 sd .024).
  Strictly applied: **both ship as options** with the results above in the card. Gains on the small sets and
  li_medium are real and consistent.
- B3 entity features in XGBoost (CPU) did pass: hi_medium .620 -> .678, li_medium .224 -> .251 (seed 0);
  small sets 3 seeds .594 -> .646, .255 -> .315.

## Track C: few labels -> winner c2_top2 (fine-tune top 2 layers, lr 5e-5) + XGBoost blend, logit z, picked w

Written 2026-12-09 from results/finetune_v02.jsonl (272 jobs) and results/blend_v02.jsonl (96 blends).
Variants on A1: c1 frozen + logistic head; c2 top-2 layers, lr 5e-5; c3 full fine-tune + tabular velocity branch.
Screen at seed 0 (c1 and c3 lose clearly: c3 hi_large 10% .159, li_medium 1% .020; c1 hi_medium 10% .514),
then 3 fine-tune seeds for c2, c1 (1% only) and plain A1. Val PR-AUC, mean over 3 seeds (+-sd):

| set | labels | xgb | A1 full fine-tune | c1 frozen+lin | c2 top-2 |
|---|---|---|---|---|---|
| sparkov | 10% | .895 | **.972** +-.007 | .882 (n=1) | .963 +-.005 |
| sparkov | 1% | .600 | .820 +-.052 | .806 +-.028 | **.838** +-.023 |
| hi_large | 10% | .227 | .158 +-.015 | .175 (n=1) | **.235** +-.022 |
| hi_large | 1% | .064 | .101 +-.044 | .136 +-.049 | **.145** +-.081 |
| hi_medium | 10% | .586 | **.587** +-.013 | .514 (n=1) | .571 +-.005 |
| hi_medium | 1% | **.491** | .405 +-.009 | .489 +-.013 | .483 +-.024 |
| li_medium | 10% | .178 | .174 +-.009 | .110 (n=1) | **.186** +-.007 |
| li_medium | 1% | .043 | .042 +-.019 | **.117** +-.006 | .116 +-.026 |

- At 1% labels c2 beats A1 full fine-tune on all 4 sets (mean of 4 .396 vs .342) and xgb on 3 (ties hi_medium).
  The seed-0 hi_large 1% number (.195) was a lucky seed; the 3-seed mean is .145 with sd .081.
- At 10% it is mixed alone (c2 wins hi_large +.077 and li_medium +.012, loses sparkov -.009, hi_medium -.016),
  but after blending with xgb c2 is level or ahead (mean of 4: .509 vs .504).

Blend (models/blend_v02.py, weight chosen only on the visible val labels), mean of 4 sets:

| fm | labels | fm alone | xgb | pick (logit) | shrunk (logit) | fixed .5 | pick (rank) |
|---|---|---|---|---|---|---|---|
| c2_top2 | 1% | .396 | .299 | **.409** | .400 | .383 | .410 |
| c2_top2 | 10% | .489 | .472 | **.509** | .510 | .497 | .506 |
| A1 | 1% | .342 | .299 | .380 | .379 | .373 | .371 |
| A1 | 10% | .473 | .472 | .504 | .504 | .497 | .500 |

- Blend >= best single model on the 4-set mean at both label levels (as in v0.1); largest gains hi_medium
  (10%: .571 -> .617; 1%: .483 -> .529).
- logit vs rank transform and pick vs shrunk weight are within .003-.009 of each other: keep the simplest,
  **logit z + pick** (the v0.1 rule). Shrunk (C4) does not help, so it is dropped.
- blend_v02.py bug fixed before these numbers: a 1e-7 probability clip merged tiny scores into ties
  (sparkov 1% c2 seed 0 read .786 instead of .851). The first, buggy run is not used.
- Decision: **labels <= 10% -> c2_top2 fine-tune + xgb blend; full labels -> A1 full fine-tune + xgb blend.**
  c2 was not run at 100% labels, so the full-label recipe stays as in v0.1.
