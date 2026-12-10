# LedgerFM v0.2

**An open foundation model for transaction sequences, for fraud and anti-money-laundering (AML) work.**

Large payment companies run transaction foundation models, but none of them are open (Stripe, Visa, Mastercard, Feedzai and Revolut all keep theirs closed). LedgerFM is a small open alternative. It is a 26.6M-parameter causal transformer that reads an account's transaction history and returns one embedding per transaction. You can fine-tune it, or add its embeddings to the XGBoost features you already use.

- Weights: Apache-2.0, trained only on permissively licensed synthetic data (see [Training data](#training-data)).
- Recommended use: **fine-tuned LedgerFM blended with your XGBoost model**, with the blend weight chosen on your own validation data. With few labels (10% or less), fine-tune only the top 2 layers.
- Honest scope: it helps on **long account histories**. On short histories XGBoost alone is as good or better. With 10% labels the model alone is weaker than XGBoost, and only the blend comes out ahead. Details below.

## What is new in v0.2

- **A once-only holdout**: 98.5M transactions that no model or choice ever saw, scored once after every decision was frozen (`results/FREEZE_v02.md`, `results/holdout_report.md`).
- **Pretraining ablation** (masked fields vs next transaction vs both, bidirectional attention), with every variant's weights released.
- **Multi-account signals**: entity features for XGBoost, plus merged in+out ledgers and per-owner ledgers for the model (released as options).
- **Few-label recipe**: fine-tune only the top 2 layers and blend with XGBoost. This fixes the v0.1 weakness at 1% labels.
- `ledgerfm evaluate`: compare LedgerFM, XGBoost and their blend on your own labelled data, locally.
- v0.1 stays loadable: `load(revision="v0.1")`.

## Results

PR-AUC is the main metric (positives are 0.05–1% of rows). All splits are **temporal**, every choice was made on validation, and the holdout was scored once.

### Once-only holdout (the main result)

IBM AML **HI-Large**, 2022-08-12 to 2022-10-04: 54 days, **98,483,496 transactions**. These rows were never used for pretraining, fine-tuning, model selection or blend weights. The arms, the blend rule and the primary test were frozen in `results/FREEZE_v02.md` before any holdout label was read. The difference is the 3-seed mean, with a 95% interval from a bootstrap over the 54 days. A level counts as a win only if the interval excludes 0.

| Labels | Recipe | v0.2 blend | XGBoost | Difference | 95% CI |
|---|---|---|---|---|---|
| 100% | full fine-tune + XGBoost blend | **.474** | .435 | **+.039** | [.034, .043] |
| 10% | top-2 fine-tune + XGBoost blend | **.382** | .378 | **+.005** | [.0004, .008] |
| 1% | top-2 fine-tune + XGBoost blend | **.199** | .160 | **+.039** | [.031, .047] |

- **LedgerFM alone vs XGBoost:** +.012 [.004, .019] at 100% and +.030 [.021, .039] at 1%, but **−.081 [−.092, −.072] at 10%**. At 10%, all of the gain comes from blending.
- **v0.2 vs v0.1** (blend vs blend): +.017 [.013, .022] at 100% and +.006 [.001, .010] at 10%. At 10% the v0.1 blend chose XGBoost alone.
- **Recall at 1% false-positive rate** (100% labels, seed 0): blend .789, LedgerFM .772, XGBoost .707.
- The blend beats XGBoost in each of the 8 holdout weeks, with no sign of decay.
- **Weak spots:** at 10% labels, fine-tune seed 0 lost to XGBoost (.368 vs .376). The 10% win would not survive a correction for three tests. At 1%, one seed's label draw was too small for either model (about .074 each). Results vary a lot by seed at low labels.

### Pretraining ablation (validation, 3 fine-tune seeds)

| Set | Labels | A1 both (default) | A3 next only | A4 mask fix | A2 masked only | A5 bidir → causal | A6 bidir | no pretraining |
|---|---|---|---|---|---|---|---|---|
| Sparkov | 100% | .989 | .987 | .990 | .989 | .987 | .980 | .965 |
| Sparkov | 10% | .972 | .957 | .971 | .961 | .965 | .960 | .817 |
| HI-Large | 100% | .301 | .319 | .308 | .291 | .284 | .273 | .203 |
| HI-Large | 10% | .158 | .167 | .177 | .139 | .166 | .129 | .070 |
| HI-Medium | 100% | .663 | .670 | .664 | .657 | .648 | – | .597 |
| HI-Medium | 10% | .587 | .576 | .586 | .569 | .551 | – | .434 |
| LI-Medium | 100% | .242 | .244 | .238 | .246 | .224 | – | .134 |
| LI-Medium | 10% | .174 | .182 | .164 | .109 | .110 | – | .064 |

A2, A5, A6 and the no-pretraining column are single runs. A1, A3 and A4 tie within the spread between pretraining seeds (up to .020), so the simplest recipe, A1 (the v0.1 objective), is the default. **Bidirectional attention loses on every set**, by .007 to .06. Masked-only is clearly worst when the encoder is frozen. Pretraining beats training from scratch everywhere. All variants are downloadable (see [Variants](#variants)).

### Multi-account signals (validation)

- **Entity features in XGBoost** (distinct and new senders into the receiver, pass-through timing, two-hop fan-in, per-owner counts): HI-Medium .620 → .678, LI-Medium .224 → .251, HI-Small .594 → .646, LI-Small .255 → .315 (small sets: 3 seeds). On IEEE-CIS (real data; device, card, address and email links): .189 → .293 on the canonical fields, .602 → .607 with all fields. Code: `build/entity_feats.py`, `models/entity_xgb.py`.
- **Merged ledgers in the model** (B4: one sequence per account with sent *and* received transactions; B5: all accounts of one owner). Gains on the small sets and LI-Medium (+.011 to +.021), but losses on HI-Medium at 10% labels (−.006 / −.010), so they ship as **options**, not as the default. Full table: `results/decisions_v02.md`.
- Owner links in the IBM data are simulated, and shared devices are not simulated at all.

### Few labels (validation, mean of 4 sets, 3 seeds)

| Recipe | 1% labels | 10% labels |
|---|---|---|
| XGBoost | .299 | .472 |
| full fine-tune (v0.1 recipe) | .342 | .473 |
| top-2-layer fine-tune | .396 | .489 |
| **top-2 fine-tune + XGBoost blend** | **.409** | **.509** |

### v0.1 results

The v0.1 benchmark study (8 datasets, including IEEE-CIS, PaySim and leave-one-out transfer) and its fresh test are kept in `results/final_test_notes.md` and in the [v0.1 model card](https://huggingface.co/tripathyShaswata/LedgerFM/blob/v0.1/README.md). Headline numbers: on the 11-day HI-Large slice, LedgerFM v0.1 + XGBoost reached .338 test PR-AUC against .289 for XGBoost; on IEEE-CIS (short histories) XGBoost won clearly (.492 vs .152).

## Limitations

- **Mostly synthetic data.** Pretraining, the holdout and most evaluation use simulators (IBM AMLworld, IBM card, Sparkov), and IBM-trained models may be flattered by IBM-like test data. The one real dataset (IEEE-CIS) has short histories, and there LedgerFM alone is weak. Validate on your own data (`ledgerfm evaluate`).
- **Short histories.** If most accounts have only a few transactions, use XGBoost, or the blend, which chooses this for you on validation.
- **10% labels.** LedgerFM alone is clearly worse than XGBoost on the holdout. The blend wins, but only narrowly.
- **Seed variance.** At 1–10% labels results swing by up to .2 PR-AUC between label draws. Use several seeds before trusting a single run.
- **Drift.** In the IBM card data, chip-card fraud appears only in the test years. Every model collapses there (see `results/final_test_notes.md`). v0.2 measures drift but does not fix it.
- **Multi-account input** is tested only on simulated owner links and IEEE-CIS device fields.

## Input format

One row per transaction (a polars DataFrame, or a CSV/Parquet file for the CLI). Missing optional fields can be null.

| Column | Type | Notes |
|---|---|---|
| `txn_id` | int64 | unique |
| `ts` | datetime | transaction time |
| `account` | str | sender / card / customer. The model reads this account's history |
| `counterparty` | str | receiver / merchant |
| `amount`, `currency` | float, str | converted to USD on a fixed scale |
| `amount_recv`, `currency_recv` | float, str | optional (cross-currency) |
| `category`, `channel`, `location`, `instrument`, `src_bank`, `dst_bank`, `errors` | str | optional, hashed |

The tokenizer uses no dataset statistics (fixed transforms and md5 hashing), so new institutions need no refitting. It is unchanged from v0.1.

## Usage

**[Live demo](https://huggingface.co/spaces/tripathyShaswata/LedgerFM-demo)**: score a CSV of transactions in your browser. It runs locally with ONNX and your data never leaves your device.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ShaswataTripathy/LedgerFM/blob/main/notebooks/LedgerFM_quickstart.ipynb): a 5-minute walkthrough on 1.85M public card transactions ([demo dataset](https://huggingface.co/datasets/tripathyShaswata/ledgerfm-demo-sparkov)). On test PR-AUC, XGBoost on per-transaction fields scores 0.796; adding frozen v0.2 embeddings brings it to 0.934. That is slightly below the 0.943 of the v0.1 weights, which were also pretrained on the validation period.

Upgrading from `ledgerfm` 0.1.x: `load()` with no arguments now downloads the v0.2 weights, and 0.1.x can load them. To keep v0.1, upgrade and use `load(revision="v0.1")`.

```bash
pip install ledgerfm
```

```python
from ledgerfm import load, embed, Blend
fm = load()                              # v0.2 weights, tripathyShaswata/LedgerFM (106 MB safetensors)
E = embed(fm, df)                        # polars: txn_id, emb0..emb255

b = Blend().fit(y_val, p_fm_val, p_xgb_val)   # weight chosen on validation
score = b.predict(p_fm_new, p_xgb_new)

fm_v01 = load(revision="v0.1")           # the previous release
fm_bidir = load(variant="a5_bidir")      # an ablation checkpoint
```

```bash
ledgerfm embed transactions.parquet embeddings.parquet --pca 32          # embeddings (PCA optional)
ledgerfm evaluate labelled.csv --label is_fraud --out report.json        # LedgerFM vs XGBoost vs blend, on your data
```

`ledgerfm evaluate` needs `pip install "ledgerfm[train]"`. It runs a time-ordered 60/20/20 split, chooses everything on validation and scores test once. It uses frozen embeddings, so it is a quick lower-bound check. The recipe below is stronger.

**Recommended recipe** (repo scripts, `pip install -r requirements.txt`):
1. Fine-tune: `python models/finetune.py --ds <set> --init <weights>`. This is a sequence classifier: the encoder plus a head, 6k steps. With 10% labels or fewer, add `--train-top 2 --lr 5e-5` (only the top 2 layers are trained).
2. Train XGBoost on your tabular features. Entity features (`build/entity_feats.py`) help on AML data.
3. Blend: z-scored logits, `w * z_fm + (1 - w) * z_xgb`, with `w` picked on validation (`Blend`, or `models/blend_v02.py`).

## Variants

`load(variant=...)` downloads one of these from `variants/<name>/` on the Hub. The `a*` variants have the default's size and were pretrained for 25k steps on the same data and train period. `b4_mrg` and `b5_own` continue the default for 8k steps on the four IBM AML sets, with 2.6k extra parameters for the direction field.

| Variant | What it is |
|---|---|
| *(default)* `a1_both_s0` | masked fields + next transaction, causal attention (the v0.1 objective) |
| `a1_both_s1` | same recipe, second pretraining seed |
| `a2_masked` | masked fields only |
| `a3_next` | next-transaction prediction only |
| `a4_fix` | both objectives, also hiding row fields that give a masked field away |
| `a5_bidir` | bidirectional attention within a window, masked fields only |
| `b4_mrg` | A1 continued on merged sent + received ledgers (needs a direction field: `build/merge_ledger.py --by account`) |
| `b5_own` | A1 continued on per-owner ledgers (`build/merge_ledger.py --by owner`) |

`b4_mrg` and `b5_own` need the merged-ledger input, so `embed()` refuses them. Use them through the repo scripts.

## Model

- **Encoder:** 6 layers, d = 256, 8 heads, context of 128 transactions. Each transaction is the sum of 14 categorical field embeddings and 12 continuous features.
- **Packing:** several accounts are packed into one sequence, with causal attention within each account.
- **Pretraining objectives:** masked fields (amount bucket, category, channel, location, currency, counterparty, hour) and next-transaction prediction (amount, category, channel, time gap, flags).
- **v0.2 training run:** 25k steps, batch 128, on the **train period only** of the pretraining sets (v0.1 also used the validation period). These are exactly the weights evaluated on the holdout. One RTX 4070 Laptop GPU (8 GB), about 50 minutes.

## Training data

| Dataset | Licence | Role |
|---|---|---|
| IBM AMLworld HI/LI-Small, HI/LI-Medium | CDLA-Sharing-1.0 (§3.5: no restrictions on Results) | pretraining + evaluation |
| IBM credit-card transactions (TabFormer) | Apache-2.0 | pretraining + evaluation |
| Sparkov | CC0 | pretraining + evaluation |
| IBM AMLworld HI-Large | CDLA-Sharing-1.0 | evaluation (11-day slice) + once-only holdout (54 days) |
| PaySim (CC BY-SA 4.0), IEEE-CIS (competition rules) | | evaluation only |

The licence reasoning is in `docs/data_licences.md`. No data is redistributed here.

## Reproducing

The `build/` scripts download the data, convert it to the canonical schema, then build features and tokens. The `models/` scripts cover pretraining, fine-tuning, baselines, blending and scoring. `build/run_v02.py` is the exact v0.2 run queue (272 fine-tunes, 8 pretrains). `build/holdout_world.py`, `models/holdout_score.py` and `models/holdout_metrics.py` are the holdout pipeline. Every number above is in `results/` (`*_v02.jsonl`, `decisions_v02.md`, `holdout/metrics.json`).

## Citation

```
@misc{ledgerfm2026,
  title  = {LedgerFM: an open foundation model for transaction sequences},
  author = {Tripathy, Shaswata},
  year   = {2026},
  url    = {https://huggingface.co/tripathyShaswata/LedgerFM}
}
```
