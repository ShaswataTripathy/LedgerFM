"""Command line:
  ledgerfm embed transactions.parquet embeddings.parquet [--pca 32] [--model tripathyShaswata/LedgerFM] [--revision v0.1] [--variant a5_bidir]
  ledgerfm evaluate labelled.csv --label is_fraud [--out report.json]   (LedgerFM vs XGBoost on your data, locally)

Input: Parquet or CSV in the canonical schema (see README). Output: Parquet with txn_id + emb* columns.
--pca k reduces to k dimensions (PCA fitted on the input rows), the form that worked best as XGBoost features.
"""
import argparse, sys
import numpy as np, polars as pl


def _read(path):
    return pl.read_csv(path, try_parse_dates=True) if str(path).lower().endswith(".csv") else pl.read_parquet(path)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="ledgerfm")
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("embed", help="embed transactions with LedgerFM")
    e.add_argument("input"); e.add_argument("output")
    e.add_argument("--model", default="tripathyShaswata/LedgerFM")
    e.add_argument("--pca", type=int, default=0); e.add_argument("--device", default=None)
    for q in (e,):
        q.add_argument("--revision", default=None, help='e.g. v0.1 for the previous release')
        q.add_argument("--variant", default=None, help="a v0.2 ablation checkpoint, e.g. a5_bidir")
    v = sub.add_parser("evaluate", help="compare LedgerFM, XGBoost and their blend on your labelled data (runs locally)")
    v.add_argument("input"); v.add_argument("--label", required=True)
    v.add_argument("--model", default="tripathyShaswata/LedgerFM"); v.add_argument("--device", default=None)
    v.add_argument("--out", default=None, help="also write the report as JSON")
    v.add_argument("--revision", default=None); v.add_argument("--variant", default=None)
    a = ap.parse_args(argv)
    if a.cmd == "evaluate":
        import json
        from .evaluate import evaluate, print_report
        r = evaluate(_read(a.input), a.label, a.model, a.device, revision=a.revision, variant=a.variant)
        print_report(r)
        if a.out:
            json.dump(r, open(a.out, "w"), indent=1)
        return
    from .hub import load, embed
    df = _read(a.input)
    E = embed(load(a.model, device=a.device, revision=a.revision, variant=a.variant), df)
    if a.pca:
        X = E.drop("txn_id").to_numpy().astype(np.float32); mu = X.mean(0)
        _, _, Vt = np.linalg.svd(X[np.random.default_rng(0).choice(len(X), min(len(X), 200_000), replace=False)] - mu,
                                 full_matrices=False)
        Z = (X - mu) @ Vt[:a.pca].T
        E = pl.DataFrame({"txn_id": E["txn_id"]}).with_columns([pl.Series(f"fm{j}", Z[:, j]) for j in range(a.pca)])
    E.write_parquet(a.output)
    print(f"wrote {E.height:,} rows x {E.width - 1} dims to {a.output}", file=sys.stderr)


if __name__ == "__main__":
    main()
