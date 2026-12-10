"""v0.2 merged ledgers: extra inputs start neutral; the merged store keeps every sent row once, in time order."""
import sys, pathlib
import numpy as np, pytest, torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ledgerfm.model import LedgerFM, Config
from ledgerfm.tokens import INT_FIELDS, FLOAT_FIELDS


def test_zero_init_extra_is_neutral():
    torch.manual_seed(0)
    fm = LedgerFM(Config(d=32, layers=2, heads=4, max_len=16)).eval()
    B, L = 2, 16
    ints = torch.stack([torch.randint(1, v, (B, L)) for v in INT_FIELDS.values()], -1)
    fl = torch.randn(B, L, len(FLOAT_FIELDS)); seg = torch.ones(B, L, dtype=torch.long); pos = torch.arange(L).repeat(B, 1)
    h0 = fm.encode(ints, fl, seg, pos)
    fm.add_extra()
    ints2 = torch.cat([ints, torch.randint(1, 3, (B, L, 1))], -1); fl2 = torch.cat([fl, torch.rand(B, L, 1)], -1)
    assert torch.allclose(h0, fm.encode(ints2, fl2, seg, pos), atol=1e-6)


@pytest.mark.parametrize("suffix", ["__mrg", "__own"])
def test_merged_store(suffix):
    d = ROOT / "data/tokens" / f"aml_hi_small{suffix}"
    if not d.exists():
        pytest.skip("merged store not built")
    sc = np.load(d / "score.npy").astype(bool); tid = np.load(d / "txn_id.npy"); lab = np.load(d / "label.npy")
    base = ROOT / "data/tokens/aml_hi_small"
    t0 = np.load(base / "txn_id.npy"); l0 = np.load(base / "label.npy")
    assert sorted(tid[sc]) == sorted(t0) and (tid[~sc] < 0).all() and lab[~sc].sum() == 0
    o = np.argsort(tid[sc]); p = np.argsort(t0)
    assert (lab[sc][o] == l0[p]).all()
    ints = np.load(d / "ints.npy", mmap_mode="r")
    assert ints.shape[1] == len(INT_FIELDS) + 1 and set(np.unique(ints[:, -1])) == {1, 2}
    assert ((ints[:, -1] == 1) == sc).all()
