"""Rows that happen later must not change the embedding of an earlier row; masking must not leave same-row shortcuts."""
import sys, pathlib, datetime as dt
import numpy as np, polars as pl, pytest, torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from ledgerfm.model import LedgerFM, Config, FIDX, FLIDX
from ledgerfm.tokens import INT_FIELDS, FLOAT_FIELDS, MASK_TARGETS
from ledgerfm import hub
from ledgerfm.hub import embed

T0 = dt.datetime(2024, 1, 1)


def txns(n, seed, start_min, id0):
    r = np.random.default_rng(seed)
    return pl.DataFrame(dict(
        txn_id=np.arange(id0, id0 + n), ts=[T0 + dt.timedelta(minutes=int(start_min + i)) for i in range(n)],
        account=[f"a{x}" for x in r.integers(0, 4, n)], counterparty=[f"a{x}" for x in r.integers(0, 6, n)],
        amount=r.lognormal(4, 1, n), currency=["USD"] * n, currency_recv=["USD"] * n, channel=["ACH"] * n))


def model(attn):
    torch.manual_seed(0)
    return LedgerFM(Config(d=32, layers=2, heads=4, max_len=16, attn=attn)).eval()


@pytest.mark.parametrize("attn", ["causal", "bidir"])
def test_future_rows_do_not_change_the_past(attn):
    past, fut = txns(200, 1, 0, 0), txns(150, 2, 500, 1000)
    fm = model(attn)
    a = embed(fm, past).sort("txn_id"); b = embed(fm, pl.concat([past, fut])).filter(pl.col("txn_id") < 1000).sort("txn_id")
    A, B = a.drop("txn_id").to_numpy(), b.drop("txn_id").to_numpy()
    assert not np.isnan(A).any() and len(A) == 200
    np.testing.assert_allclose(A, B, atol=2e-2)  # bf16 autocast noise


def test_the_test_has_power():
    """Scoring a bidirectional model with the causal (shared-window) path must leak."""
    past, fut = txns(200, 1, 0, 0), txns(150, 2, 500, 1000)
    fm = model("bidir")
    def leaky(df):
        st = None
        ctx = hub.context_columns(hub.canonical(df)); i, f = hub.tokenize(ctx)
        st = hub._Store(i, f, ctx["account"].to_numpy()); H = np.zeros((st.N, 32), np.float32)
        import ledgerfm.infer as inf
        fm.c.attn = "causal"; real = fm.encode
        def enc(*x):
            fm.c.attn = "bidir"; o = real(*x); fm.c.attn = "causal"; return o
        fm.encode = enc
        inf.run_rows(fm, st, 16, {0}, lambda h, idx: H.__setitem__(idx, h.numpy()), device="cpu")
        fm.encode = real; fm.c.attn = "bidir"
        return pl.DataFrame({"txn_id": ctx["txn_id"], "h": H.tolist()}).filter(pl.col("txn_id") < 1000).sort("txn_id")
    A, B = [np.array(x["h"].to_list()) for x in (leaky(past), leaky(pl.concat([past, fut])))]
    assert np.abs(A - B).max() > 0.1


@pytest.mark.parametrize("objective,attn", [("both", "causal"), ("masked", "causal"), ("next", "causal"), ("masked", "bidir")])
def test_objectives(objective, attn):
    fm = model(attn); B, L = 2, 16
    ints = torch.stack([torch.randint(1, v, (B, L)) for v in INT_FIELDS.values()], -1)
    fl = torch.randn(B, L, len(FLOAT_FIELDS)); seg = torch.ones(B, L, dtype=torch.long); pos = torch.arange(L).expand(B, L)
    torch.manual_seed(1)
    loss, parts = fm.pretrain_loss(ints, fl, seg, pos, p_mask=.5, objective=objective, mask_fix=True)
    assert torch.isfinite(loss)
    assert any(k[0] == "m" for k in parts) == (objective != "next")
    assert any(k[0] == "n" for k in parts) == (objective != "masked")


def test_bidir_next_is_refused():
    with pytest.raises(ValueError):
        model("bidir").pretrain_loss(torch.ones(1, 4, len(INT_FIELDS), dtype=torch.long), torch.zeros(1, 4, len(FLOAT_FIELDS)),
                                     torch.ones(1, 4, dtype=torch.long), torch.arange(4)[None], objective="both")


def test_mask_fix_hides_linked_fields():
    fm = model("causal"); seen = {}
    real = fm.encode
    def spy(i, f, s, p):
        seen["i"], seen["f"] = i, f; return real(i, f, s, p)
    fm.encode = spy
    ints = torch.full((1, 8, len(INT_FIELDS)), 3); ints[..., FIDX["flags"]] = 63
    fl = torch.ones(1, 8, len(FLOAT_FIELDS))
    fm.pretrain_loss(ints, fl, torch.ones(1, 8, dtype=torch.long), torch.arange(8)[None], p_mask=1.1, mask_fix=True)
    for k in ("currency", "currency_recv", "cp", "r_n_b", "r_gap_b", "flags"):
        assert (seen["i"][..., FIDX[k]] == 0).all(), k
    for k in ("lamt", "s_dev", "r_lnprev", "r_has"):
        assert (seen["f"][..., FLIDX[k]] == 0).all(), k
    fm.pretrain_loss(ints, fl, torch.ones(1, 8, dtype=torch.long), torch.arange(8)[None], p_mask=1.1, mask_fix=False)
    assert (seen["i"][..., FIDX["flags"]] == 63).all() and (seen["i"][..., FIDX["currency_recv"]] == 3).all()
