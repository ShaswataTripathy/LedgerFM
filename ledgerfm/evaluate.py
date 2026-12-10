"""`ledgerfm evaluate`: test LedgerFM against XGBoost on your own labelled transactions. Nothing leaves your machine.

    ledgerfm evaluate labelled.csv --label is_fraud [--out report.json]

Protocol (the one used for the published results):
  * rows are ordered by time and split 60 / 20 / 20 into train / validation / test
  * every choice (XGBoost early stopping, blend weight) is made on validation; test is scored once
  * all features are causal: a row only sees the same account's (and receiver's) earlier transactions
Arms:
  xgb        XGBoost on velocity features (counts / sums over 1h, 24h, 7d per sender and receiver, gaps, new pair, ...)
  fm         LedgerFM embeddings (frozen) + logistic regression
  xgb+fm     XGBoost on the velocity features + 32 PCA dims of the embeddings
  blend      z-scored blend of xgb and fm, weight picked on validation (the v0.2 rule)
This is a quick check with frozen embeddings. The published v0.2 numbers fine-tune the encoder (models/finetune.py;
top 2 layers at low label counts) before blending, which is stronger; see the README.
Reported on test: PR-AUC (with a 95% bootstrap interval), ROC-AUC, recall at 1% false-positive rate, and the
bootstrap interval of PR-AUC(blend) - PR-AUC(xgb). Needs: pip install "ledgerfm[train]"
"""
import json, sys
import numpy as np, polars as pl

WINDOWS = ["1h", "24h", "7d"]
CATS = ["channel", "category", "currency", "location"]


def _side(df, key, p):
    df = df.sort(key, "ts", "txn_id")
    la = pl.col("amount").abs().log1p()
    ex = [pl.col("txn_id"), pl.int_range(pl.len()).over(key).alias(f"{p}_n_prev"),
          pl.col("ts").diff().over(key).dt.total_seconds().alias(f"{p}_gap_s")]
    for w in WINDOWS:
        ex.append(pl.col("amount").is_not_null().cast(pl.Int32).rolling_sum_by("ts", window_size=w).over(key).alias(f"{p}_cnt_{w}"))
        ex.append(la.rolling_sum_by("ts", window_size=w).over(key).alias(f"{p}_sumlamt_{w}"))
    return df.select(ex)


def features(df):
    """Causal velocity features, the same family as the published XGBoost baseline."""
    base = df.select("txn_id", pl.col("amount").abs().log1p().alias("lamt"), pl.col("ts").dt.hour().alias("hour"),
                     pl.col("ts").dt.weekday().alias("wday"), (pl.col("account") == pl.col("counterparty")).cast(pl.Int8).alias("self_txn"),
                     *[pl.col(c).cast(pl.Categorical).alias(c) for c in CATS if df[c].null_count() < df.height])
    pair = df.sort("account", "counterparty", "ts", "txn_id").select(
        "txn_id", (pl.int_range(pl.len()).over("account", "counterparty") == 0).cast(pl.Int8).alias("new_pair"))
    f = base.join(_side(df, "account", "s"), on="txn_id").join(pair, on="txn_id")
    if df["counterparty"].null_count() < df.height:
        f = f.join(_side(df.filter(pl.col("counterparty").is_not_null()), "counterparty", "r"), on="txn_id", how="left")
    return f


def _metrics(y, s):
    from sklearn.metrics import average_precision_score, roc_auc_score
    neg = np.sort(s[y == 0])
    thr = neg[int(0.99 * (len(neg) - 1))] if len(neg) else np.inf
    return dict(pr_auc=float(average_precision_score(y, s)), roc_auc=float(roc_auc_score(y, s)),
                recall_at_1pct_fpr=float((s[y == 1] > thr).mean()))


def _z(s, ref):
    l = lambda x: np.log(np.clip(x, 1e-7, 1 - 1e-7) / (1 - np.clip(x, 1e-7, 1 - 1e-7)))
    return (l(s) - l(ref).mean()) / l(ref).std()


def _boot(y, scores, reps=200, seed=0):
    """95% intervals for each arm's PR-AUC and for blend - xgb, resampling test rows."""
    from sklearn.metrics import average_precision_score as ap
    r = np.random.default_rng(seed); n = len(y); out = {k: [] for k in scores}; diff = []
    for _ in range(reps):
        i = r.integers(0, n, n)
        if y[i].sum() == 0:
            continue
        v = {k: ap(y[i], s[i]) for k, s in scores.items()}
        for k in v:
            out[k].append(v[k])
        diff.append(v["blend"] - v["xgb"])
    q = lambda a: [round(float(np.percentile(a, 2.5)), 4), round(float(np.percentile(a, 97.5)), 4)]
    return {k: q(v) for k, v in out.items()}, q(diff)


def evaluate(df, label, model="tripathyShaswata/LedgerFM", device=None, frac=(0.6, 0.2), seed=0, revision=None, variant=None):
    import xgboost as xgb
    from sklearn.linear_model import LogisticRegression
    from .hub import load, embed, canonical
    if label not in df.columns:
        raise ValueError(f"label column {label!r} not found")
    df = canonical(df).with_columns(pl.col(label).cast(pl.Int8).alias("_y")).sort("ts", "txn_id")
    if df["txn_id"].n_unique() != df.height:
        raise ValueError("txn_id must be unique")
    n = df.height; a, b = int(frac[0] * n), int((frac[0] + frac[1]) * n)
    split = np.r_[np.zeros(a, np.int8), np.ones(b - a, np.int8), np.full(n - b, 2, np.int8)]
    df = df.with_columns(pl.Series("_split", split))
    y_all = df["_y"].to_numpy()
    for k, nm in enumerate(("train", "validation", "test")):
        if y_all[split == k].sum() == 0:
            raise ValueError(f"no positive labels in the {nm} part (time-ordered 60/20/20 split)")
    print(f"[evaluate] {n:,} rows, {int(y_all.sum()):,} positives; train/val/test = {a:,}/{b - a:,}/{n - b:,}", file=sys.stderr)

    f = features(df).join(df.select("txn_id", "_y", "_split"), on="txn_id").sort("txn_id")
    print("[evaluate] embedding with LedgerFM ...", file=sys.stderr)
    E = embed(load(model, device=device, revision=revision, variant=variant), df).sort("txn_id")
    X = E.drop("txn_id").to_numpy().astype(np.float32)
    sp, y = f["_split"].to_numpy(), f["_y"].to_numpy()
    mu, sd = X[sp == 0].mean(0), X[sp == 0].std(0) + 1e-6
    Xs = (X - mu) / sd
    tr = sp == 0
    _, _, Vt = np.linalg.svd(Xs[tr][np.random.default_rng(seed).choice(tr.sum(), min(tr.sum(), 200_000), replace=False)], full_matrices=False)
    P = Xs @ Vt[:32].T

    feat_cols = [c for c in f.columns if c not in ("txn_id", "_y", "_split")]
    def run_xgb(extra=None):
        Xf = f.select(feat_cols).to_pandas()
        if extra is not None:
            for j in range(extra.shape[1]):
                Xf[f"fm{j}"] = extra[:, j]
        d = {k: xgb.DMatrix(Xf[sp == k], label=y[sp == k], enable_categorical=True) for k in (0, 1, 2)}
        bst = xgb.train(dict(objective="binary:logistic", eval_metric="aucpr", tree_method="hist", max_depth=8, learning_rate=0.05,
                             subsample=0.8, colsample_bytree=0.8, min_child_weight=5, max_cat_to_onehot=1, seed=seed),
                        d[0], 3000, evals=[(d[1], "val")], early_stopping_rounds=150, verbose_eval=False)
        r = (0, bst.best_iteration + 1)
        return bst.predict(d[1], iteration_range=r), bst.predict(d[2], iteration_range=r)

    print("[evaluate] training XGBoost ...", file=sys.stderr)
    xv, xt = run_xgb()
    xev, xet = run_xgb(P)
    lr = LogisticRegression(max_iter=2000, C=0.1).fit(Xs[tr], y[tr])
    fv, ft = lr.predict_proba(Xs[sp == 1])[:, 1], lr.predict_proba(Xs[sp == 2])[:, 1]
    from sklearn.metrics import average_precision_score as ap
    yv, yt = y[sp == 1], y[sp == 2]
    grid = [round(w, 1) for w in np.linspace(0, 1, 11)]
    w_pick = max(grid, key=lambda w: ap(yv, w * _z(fv, fv) + (1 - w) * _z(xv, xv)))
    w = w_pick
    bt = w * _z(ft, fv) + (1 - w) * _z(xt, xv)
    scores = {"xgb": xt, "fm": ft, "xgb+fm": xet, "blend": bt}
    rep = {k: _metrics(yt, s) for k, s in scores.items()}
    ci, dci = _boot(yt, scores)
    for k in rep:
        rep[k]["pr_auc_95ci"] = ci[k]
    return dict(rows=n, positives=int(y_all.sum()), test_rows=int(n - b), test_positives=int(yt.sum()),
                blend_weight_fm=w, blend_minus_xgb_pr_auc_95ci=dci, model=model, results=rep)


def print_report(r):
    print(f"\nLedgerFM evaluation: {r['rows']:,} rows ({r['positives']:,} positive); "
          f"test = last 20% by time ({r['test_rows']:,} rows, {r['test_positives']:,} positive)\n")
    print(f"{'arm':<8} {'PR-AUC':>8} {'95% CI':>17} {'ROC-AUC':>8} {'recall@1%FPR':>13}")
    for k, m in r["results"].items():
        print(f"{k:<8} {m['pr_auc']:8.4f} {str(m['pr_auc_95ci']):>17} {m['roc_auc']:8.4f} {m['recall_at_1pct_fpr']:13.3f}")
    lo, hi = r["blend_minus_xgb_pr_auc_95ci"]
    print(f"\nblend weight on the FM: {r['blend_weight_fm']}; PR-AUC(blend) - PR-AUC(xgb) 95% CI [{lo:+.4f}, {hi:+.4f}]")
    verdict = ("the blend beats XGBoost on this data" if lo > 0 else "XGBoost beats the blend on this data" if hi < 0
               else "no clear difference between the blend and XGBoost on this data")
    print(f"Result: {verdict}. Sharing these numbers (never the data) helps the project, whichever way they go:"
          " https://github.com/ShaswataTripathy/LedgerFM/issues")
