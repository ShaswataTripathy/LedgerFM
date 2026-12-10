# ledgerfm

An open foundation model for **transaction sequences**, for fraud detection and anti-money-laundering (AML).

LedgerFM reads an account's transaction history and returns a 256-dimensional embedding for every transaction. Use the embeddings as extra features, fine-tune the model, or blend its scores with the XGBoost model you already run.

- Weights (Apache-2.0, 26.6M parameters) on Hugging Face: https://huggingface.co/tripathyShaswata/LedgerFM
- Code, training pipeline and every result: https://github.com/ShaswataTripathy/LedgerFM

```bash
pip install ledgerfm
```

- Live in-browser demo: https://huggingface.co/spaces/tripathyShaswata/LedgerFM-demo
- Colab walkthrough: https://colab.research.google.com/github/ShaswataTripathy/LedgerFM/blob/main/notebooks/LedgerFM_quickstart.ipynb

## Embed transactions

```python
import polars as pl
from ledgerfm import load, embed

fm = load()                      # downloads the v0.2 weights from Hugging Face once
# load(revision="v0.1") for the previous release, load(variant="a5_bidir") for an ablation checkpoint
df = pl.read_parquet("transactions.parquet")
E = embed(fm, df)                # txn_id, emb0 .. emb255
```

Or from the command line, reducing to 32 dimensions for use as XGBoost features:

```bash
ledgerfm embed transactions.parquet embeddings.parquet --pca 32
```

Compare LedgerFM, XGBoost and their blend on your own labelled data (runs locally; `pip install "ledgerfm[train]"`):

```bash
ledgerfm evaluate labelled.csv --label is_fraud --out report.json
```

### Input columns

| column | type | |
|---|---|---|
| `txn_id` | int | unique id |
| `ts` | datetime | transaction time |
| `account` | str | sender / card / customer (the model reads this account's history) |
| `counterparty` | str | receiver / merchant |
| `amount`, `currency` | float, str | |
| `amount_recv`, `currency_recv`, `category`, `channel`, `location`, `instrument`, `src_bank`, `dst_bank`, `errors` | optional | may be null |

The tokenizer uses no dataset statistics, so you don't need to refit anything for your own data.

## Blend with your existing model

```python
from ledgerfm import Blend
b = Blend().fit(y_val, p_ledgerfm_val, p_xgb_val)   # picks the weight on validation
score = b.predict(p_ledgerfm_new, p_xgb_new)
print(b.w, b.curve)
```

If LedgerFM adds nothing on your data, the blend picks weight 0 and you keep your XGBoost result.

## How good is it?

v0.2 was scored once on a holdout no model or choice had seen: IBM AML HI-Large, 54 days, 98.5M transactions.
PR-AUC, mean of 3 seeds, LedgerFM fine-tuned + XGBoost blend vs XGBoost alone (95% interval over days):

| labels | XGBoost | LedgerFM + XGBoost blend | difference |
|---|---|---|---|
| 100% | 0.435 | 0.474 | +0.039 [0.034, 0.043] |
| 10% | 0.378 | 0.382 | +0.005 [0.000, 0.008] |
| 1% | 0.160 | 0.199 | +0.039 [0.031, 0.047] |

Limits: it was trained mostly on synthetic data; XGBoost wins on short account histories; with 10% labels LedgerFM alone is
weaker than XGBoost and only the blend comes out (narrowly) ahead. Full results and limitations are in the
[GitHub README](https://github.com/ShaswataTripathy/LedgerFM).
