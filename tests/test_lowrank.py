"""Unit tests for the low-rank correction pipeline (scripts/lowrank_rot.py and helpers).

Fast math tests run on CPU; the integration tests build a tiny random Qwen3 (2 layers, hidden 128) with the KV-quantization
attention and need a GPU. Run from the repo root:
    python -m unittest discover -s tests -v          (or: pytest tests)
"""
import math, os, sys, unittest
from unittest import mock
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
import lowrank_rot as L                     # noqa: E402
import tf_baseline as tfb                   # noqa: E402
from accept_len import tokens_per_round, boot_diff   # noqa: E402

GPU = torch.cuda.is_available()


def rand_orth(n, k, seed=0):
    return torch.linalg.qr(torch.randn(n, k, generator=torch.Generator().manual_seed(seed), dtype=torch.float64)).Q


def rand_rot(k, seed=0):
    Q = rand_orth(k, k, seed)
    if torch.linalg.det(Q) < 0:
        Q[:, 0] = -Q[:, 0]
    return Q


# --------------------------------------------------------------------------------------------------------------------------
class TestQuantizer(unittest.TestCase):
    def setUp(self):
        self.W = torch.randn(64, 256, generator=torch.Generator().manual_seed(0))

    def test_asym_error_and_levels(self):
        q = L.quant_w4(self.W, "rtn_asym")
        x, qx = self.W.reshape(64, 2, 128), q.reshape(64, 2, 128)
        s = (x.amax(-1) - x.amin(-1)) / 15
        self.assertTrue(((x - qx).abs() <= s[..., None] / 2 + 1e-6).all(), "RTN error must be <= half a step")
        for r in range(4):
            self.assertLessEqual(qx[r, 0].unique().numel(), 16)
        self.assertTrue(torch.allclose(qx.amin(-1), x.amin(-1), atol=1e-6))   # asym grid hits the group minimum

    def test_sym_grid(self):
        q = L.quant_w4(self.W, "rtn_sym").reshape(64, 2, 128)
        s = self.W.reshape(64, 2, 128).abs().amax(-1, keepdim=True) / 7
        lev = q / s
        self.assertTrue(torch.allclose(lev, lev.round(), atol=1e-4))
        self.assertTrue((lev.round() >= -8).all() and (lev.round() <= 7).all())

    def test_8bit_per_channel(self):
        q = L.quant_w4(self.W, "rtn_asym", group=256, bits=8)
        self.assertLessEqual(q[0].unique().numel(), 256)
        self.assertLess((q - self.W).abs().max().item(), (self.W.amax(1) - self.W.amin(1)).max().item() / 255)

    def test_8bit_finer_than_4bit(self):
        e4 = (L.quant_w4(self.W, "rtn_asym") - self.W).pow(2).mean()
        e8 = (L.quant_w4(self.W, "rtn_asym", bits=8) - self.W).pow(2).mean()
        self.assertLess(e8, e4 / 100)

    def test_w8_flag_parsing(self):
        # regression: "g128_asym".endswith("sym") made the default W8 quantizer symmetric
        self.assertEqual(L.w8_quant_cfg("g128_asym"), ("rtn_asym", 128))
        self.assertEqual(L.w8_quant_cfg("g128_sym"), ("rtn_sym", 128))
        self.assertEqual(L.w8_quant_cfg("chan_asym"), ("rtn_asym", 0))
        self.assertEqual(L.w8_quant_cfg("chan_sym"), ("rtn_sym", 0))

    def test_qlinear_uses_w8_config(self):
        lin = torch.nn.Linear(256, 64, bias=False)
        for name in ("g128_asym", "g128_sym", "chan_asym", "chan_sym"):
            sch, g = L.w8_quant_cfg(name)
            with mock.patch.dict(L.W8Q, scheme=sch, group=g):
                q = L.QLinear(lin, "rtn_asym", "0.q_proj", True, w8=True)
            ref = L.quant_w4(lin.weight.data, sch, group=g or 256, bits=8).half()
            self.assertTrue(torch.equal(q.w8, ref), name)
        self.assertEqual(L.W8Q, dict(scheme="rtn_asym", group=128))   # default untouched


# --------------------------------------------------------------------------------------------------------------------------
class TestCorrection(unittest.TestCase):
    def make(self, k=16, seed=0):
        torch.manual_seed(seed)
        lin = torch.nn.Linear(256, 128, bias=False)
        q = L.QLinear(lin, "rtn_asym", "0.q_proj", True)
        B, O = rand_orth(128, k, seed).float(), rand_rot(k, seed + 1).float()
        q.set_corr(B, O)
        with torch.no_grad():
            q.A.normal_(0, 0.1)                         # move O away from O0 so the exp map is exercised
        return q, lin

    def test_R_parts_orthogonal(self):
        q, _ = self.make()
        with torch.no_grad():
            q.Bp.add_(0.05 * torch.randn_like(q.Bp))   # B drifts during training; R_parts must re-orthonormalize
        B, O = q.R_parts()
        k = B.shape[1]
        self.assertTrue(torch.allclose(B.T @ B, torch.eye(k), atol=1e-5))
        self.assertTrue(torch.allclose(O.T @ O, torch.eye(k), atol=1e-5))
        self.assertAlmostEqual(torch.linalg.det(O).item(), 1.0, places=4)

    def test_forward_equals_dense_rotation(self):
        q, lin = self.make()
        x = torch.randn(5, 256)
        L.WM.update(mode="w4", corr=True)
        try:
            y = q(x)
        finally:
            L.WM.update(mode="w16")
        B, O = q.R_parts()
        R = torch.eye(128) + B @ (O - torch.eye(B.shape[1])) @ B.T
        y0 = x @ q.w4.float().T
        self.assertTrue(torch.allclose(y, y0 @ R, atol=1e-4))
        self.assertTrue(torch.allclose(R.T @ R, torch.eye(128), atol=1e-5))
        self.assertTrue(torch.allclose(y.norm(dim=1), y0.norm(dim=1), rtol=1e-4))   # orthogonal: norms preserved

    def test_identity_and_disabled_are_plain_w4(self):
        q, lin = self.make()
        x = torch.randn(3, 256)
        y0 = x @ q.w4.float().T
        L.WM.update(mode="w4", corr=False)
        try:
            self.assertTrue(torch.allclose(q(x), y0, atol=1e-5))
            L.WM["corr"] = True
            q.set_corr(rand_orth(128, 16).float(), torch.eye(16))
            self.assertTrue(torch.allclose(q(x), y0, atol=1e-5))
        finally:
            L.WM.update(mode="w16", corr=True)

    def test_verifier_modes(self):
        lin = torch.nn.Linear(256, 128, bias=False)
        q = L.QLinear(lin, "rtn_asym", "0.q_proj", True, w8=True)
        x = torch.randn(2, 256)
        L.WM.update(mode="w16", vw8=False)
        self.assertTrue(torch.allclose(q(x), lin(x)))
        L.WM["vw8"] = True
        try:
            self.assertTrue(torch.allclose(q(x), x @ q.w8.float().T, atol=1e-5))
        finally:
            L.WM["vw8"] = False

    def test_set_mode_routing(self):
        for m, mode, vw8 in (("draft", "w4", False), ("verify", "w16", True), ("cap", "w16", True), ("fp", "w16", True)):
            L.set_mode(m)
            self.assertEqual((L.WM["mode"], L.WM["vw8"], tfb.ST["mode"]), (mode, vw8, m), m)


# --------------------------------------------------------------------------------------------------------------------------
class TestWqScope(unittest.TestCase):
    """--wq-scope mlp: attention modules keep full-precision weights in the draft; MLP modules are 4-bit; default unchanged."""

    def tearDown(self):
        L.WM.update(mode="w16", corr=True, vw8=False)

    def test_draft_fp_module(self):
        torch.manual_seed(0)
        lin = torch.nn.Linear(256, 128, bias=False)
        x = torch.randn(3, 256)
        q = L.QLinear(lin, "rtn_asym", "0.q_proj", True, draft_fp=True)
        self.assertTrue(torch.equal(q.w4, lin.weight.data.half()))
        L.WM.update(mode="w4", corr=False)
        self.assertTrue(torch.equal(q(x), lin(x)))                       # draft = FP weights, exactly
        q8 = L.QLinear(lin, "rtn_asym", "0.q_proj", True, w8=True, draft_fp=True)
        self.assertTrue(torch.equal(q8.w4, lin.weight.data.half()))      # w4 does not depend on the verifier
        self.assertTrue(torch.equal(q8(x), lin(x)))                      # W8 verifier: the draft still runs FP weights
        L.WM.update(mode="w16", vw8=True)
        self.assertTrue(torch.allclose(q8(x), x @ q8.w8.float().T, atol=1e-5))   # while the verifier runs W8
        q4 = L.QLinear(lin, "rtn_asym", "0.q_proj", True)                # default: 4-bit
        self.assertTrue(torch.equal(q4.w4, L.quant_w4(lin.weight.data, "rtn_asym").half()))

    def test_wrap_scope(self):
        from transformers import Qwen3Config, Qwen3ForCausalLM
        cfg = Qwen3Config(vocab_size=96, hidden_size=128, intermediate_size=256, num_hidden_layers=2, num_attention_heads=4,
                          num_key_value_heads=2, head_dim=32, max_position_embeddings=1024)
        torch.manual_seed(0)
        mods = L.wrap(Qwen3ForCausalLM(cfg), "rtn_asym", scope="mlp")
        self.assertEqual(len(mods), 14)
        for n, q in mods.items():
            attn = n.split(".")[1] in ("q_proj", "k_proj", "v_proj", "o_proj")
            self.assertEqual(q.draft_fp, attn, n)
            ref = q.lin.weight.data.half() if attn else L.quant_w4(q.lin.weight.data, "rtn_asym").half()
            self.assertTrue(torch.equal(q.w4, ref), n)
            self.assertEqual(q.correct, n.split(".")[1] in L.TARGETS, n)  # rotations still on all five types
        torch.manual_seed(0)
        self.assertFalse(any(q.draft_fp for q in L.wrap(Qwen3ForCausalLM(cfg), "rtn_asym").values()))   # default scope all

    def test_step1_identity_on_unquantized_module(self):
        torch.manual_seed(0)
        lin = torch.nn.Linear(256, 128, bias=False)
        q = L.QLinear(lin, "rtn_asym", "0.q_proj", True, draft_fp=True)
        X = torch.randn(2048, 256, dtype=torch.float64)
        q.gram, q.n = (X.T @ X).float(), X.shape[0]
        L.step1({"0.q_proj": q}, 8)
        self.assertTrue(torch.allclose(q.O0, torch.eye(16), atol=1e-4))   # draft and verifier outputs agree: O* = I
        self.assertTrue(torch.allclose(q.Bp.T @ q.Bp, torch.eye(16), atol=1e-4))
        q8 = L.QLinear(lin, "rtn_asym", "0.q_proj", True, w8=True, draft_fp=True)
        q8.gram, q8.n = (X.T @ X).float(), X.shape[0]
        L.step1({"0.q_proj": q8}, 8)
        self.assertGreater((q8.O0 - torch.eye(16)).abs().max().item(), 1e-6)   # W8 verifier: Step 1 fits the FP -> W8 difference


# --------------------------------------------------------------------------------------------------------------------------
class TestCorrParam(unittest.TestCase):
    """--corr-param: non-orthogonal parameterizations (lowrank_free, dense_mul, dense_add); default orth unchanged."""
    KINDS = ("orth", "lowrank_free", "dense_mul", "dense_add")

    def setUp(self):
        torch.manual_seed(0)
        self.lin = torch.nn.Linear(256, 128, bias=False)
        self.x = torch.randn(5, 256)
        L.WM.update(mode="w4", corr=True)

    def tearDown(self):
        L.WM.update(mode="w16", corr=True, vw8=False)

    def make(self, kind, B, O):
        q = L.QLinear(self.lin, "rtn_asym", "0.q_proj", True)
        q.set_corr_param(kind, B, O)
        return q

    def test_identity_start_is_plain_w4(self):
        B, I = rand_orth(128, 16).float(), torch.eye(16)
        for kind in self.KINDS:
            q = self.make(kind, B, I)
            self.assertTrue(torch.allclose(q(self.x), self.x @ q.w4.float().T, atol=1e-5), kind)
        self.assertTrue(torch.equal(self.make("dense_mul", B, I).Rd, torch.eye(128)))
        self.assertTrue(torch.equal(self.make("dense_add", B, I).D, torch.zeros(128, 256)))
        self.assertTrue(torch.equal(self.make("lowrank_free", B, I).M, torch.zeros(16, 16)))

    def test_same_start_gives_same_output(self):
        B, O = rand_orth(128, 16).float(), rand_rot(16, 1).float()
        ref = self.make("orth", B, O)(self.x)
        for kind in self.KINDS[1:]:
            self.assertTrue(torch.allclose(self.make(kind, B, O)(self.x), ref, atol=1e-4), kind)

    def test_param_counts_and_orth_order(self):
        B, O = rand_orth(128, 16).float(), torch.eye(16)
        n = {k: sum(p.numel() for p in self.make(k, B, O).corr_params()) for k in self.KINDS}
        self.assertEqual(n, dict(orth=128 * 16 + 16 * 16, lowrank_free=128 * 16 + 16 * 16, dense_mul=128 * 128, dense_add=128 * 256))
        q = self.make("orth", B, O)
        self.assertEqual([id(t) for t in q.corr_params()], [id(q.Bp), id(q.A)])     # canonical Adam parameter order
        q0 = L.QLinear(self.lin, "rtn_asym", "0.q_proj", True)
        self.assertEqual((q0.kind, q0.corr_params(), q0.corr_state()), ("orth", [], None))

    def test_lowrank_free_is_not_projected(self):
        q = self.make("lowrank_free", rand_orth(128, 16).float(), torch.eye(16))
        with torch.no_grad():
            q.Bp.mul_(3.0).add_(0.1 * torch.randn_like(q.Bp)); q.M.normal_(0, 0.1)
        R = torch.eye(128) + q.Bp @ q.M @ q.Bp.T
        y = q(self.x)
        self.assertTrue(torch.allclose(y, self.x @ q.w4.float().T @ R, atol=1e-4))
        self.assertGreater((R.T @ R - torch.eye(128)).abs().max().item(), 1e-2)   # not orthogonal
        y.sum().backward()
        self.assertTrue(q.Bp.grad.abs().sum() > 0 and q.M.grad.abs().sum() > 0)

    def test_dense_grads_and_corr_off(self):
        for kind, attr in (("dense_mul", "Rd"), ("dense_add", "D")):
            q = self.make(kind, rand_orth(128, 16).float(), torch.eye(16))
            q(self.x).sum().backward()
            self.assertGreater(getattr(q, attr).grad.abs().sum().item(), 0, kind)
            with torch.no_grad():
                getattr(q, attr).add_(0.01)
            L.WM["corr"] = False
            self.assertTrue(torch.allclose(q(self.x), self.x @ q.w4.float().T, atol=1e-5), kind)   # no-correction eval
            L.WM["corr"] = True
            self.assertIsNone(q.corr_state())

    def test_step1_lstsq(self):
        X = torch.randn(4096, 256, dtype=torch.float64) @ torch.diag(torch.linspace(3, 0.1, 256, dtype=torch.float64))
        Y4 = lambda q: X @ q.w4.double().T
        Y16 = X @ self.lin.weight.double().T
        res = {}
        for kind, fit in (("orth", "procrustes"), ("lowrank_free", "procrustes"), ("lowrank_free", "lstsq"), ("dense_mul", "lstsq"), ("dense_add", "lstsq")):
            q = L.QLinear(self.lin, "rtn_asym", "0.q_proj", True)
            q.gram, q.n = (X.T @ X).float(), X.shape[0]
            L.step1({"0.q_proj": q}, 8, fit, kind)
            with torch.no_grad():
                res[kind, fit] = (q(X.float()).double() - Y16).pow(2).sum().item()
        base = (Y4(q) - Y16).pow(2).sum().item()
        self.assertAlmostEqual(res["lowrank_free", "procrustes"] / res["orth", "procrustes"], 1.0, places=4)   # same start
        self.assertLess(res["lowrank_free", "lstsq"], res["orth", "procrustes"])        # unconstrained fit in span(B) is better
        self.assertLess(res["dense_mul", "lstsq"], res["lowrank_free", "lstsq"])
        self.assertLess(res["orth", "procrustes"], base)
        self.assertLess(res["dense_add", "lstsq"] / base, 1e-8)                          # D = W16 - W4: draft output = FP output
        with self.assertRaises(AssertionError):
            L.step1({"0.q_proj": q}, 8, "lstsq", "orth")

    def test_step1_gram_identity(self):
        """--step1-gram: identity reads no activations; with G = I each fit is optimal for the unweighted error ||W4^T R - W16^T||."""
        X = torch.randn(4096, 256, dtype=torch.float64) @ torch.diag(torch.linspace(3, 0.1, 256, dtype=torch.float64))
        W16 = self.lin.weight.double()
        err = {}
        for kind, fit in (("orth", "procrustes"), ("lowrank_free", "lstsq")):
            for gram in ("act", "identity", "identity_fit"):
                q = L.QLinear(self.lin, "rtn_asym", "0.q_proj", True)
                if gram != "identity":
                    q.gram, q.n = (X.T @ X).float(), X.shape[0]
                B, O = L.step1({"0.q_proj": q}, 8, fit, kind, gram)["0.q_proj"]
                with torch.no_grad():
                    err[kind, gram] = (q(torch.eye(256)).double() - W16.T).pow(2).sum().item()   # unweighted (X = I) error
                if gram == "identity":
                    E = W16 - q.w4.double()
                    S = torch.linalg.svd(E)[2][:8].T                                         # top right singular vectors
                    P = B.double() @ B.double().T
                    self.assertTrue(torch.allclose(P @ (E @ S), E @ S, atol=1e-6))               # E S lies in span(B)
        self.assertLess(err["lowrank_free", "identity_fit"], err["lowrank_free", "act"])      # same B, unweighted LS is optimal
        self.assertLessEqual(err["orth", "identity_fit"], err["orth", "act"] + 1e-9)         # same B, unweighted Procrustes is optimal

    def test_load_w4_and_hash(self):
        import tempfile
        mods = {f"{i}.{n}": L.QLinear(torch.nn.Linear(256, 128, bias=False), "rtn_asym", f"{i}.{n}", True)
                for i in (0, 1, 10) for n in ("q_proj", "down_proj")}
        w4 = {k: torch.randn(128, 256).half() for k in mods}
        with tempfile.TemporaryDirectory() as d:
            torch.save(w4, f"{d}/w4.pt")
            h = L.load_w4(mods, f"{d}/w4.pt")
        for k in mods:
            self.assertTrue(torch.equal(mods[k].w4, w4[k]))
        import hashlib
        order = ["0.down_proj", "0.q_proj", "1.down_proj", "1.q_proj", "10.down_proj", "10.q_proj"]   # (layer number, name)
        self.assertEqual(h, hashlib.sha256(b"".join(w4[k].view(torch.int16).numpy().tobytes() for k in order)).hexdigest())


# --------------------------------------------------------------------------------------------------------------------------
class TestStep1(unittest.TestCase):
    def test_procrustes_optimal(self):
        torch.manual_seed(0)
        lin = torch.nn.Linear(256, 128, bias=False)
        q = L.QLinear(lin, "rtn_asym", "0.q_proj", True)
        X = torch.randn(512, 256) @ torch.diag(torch.linspace(3, 0.1, 256))
        q.gram, q.n = (X.T @ X).double(), X.shape[0]
        out = L.step1({"0.q_proj": q}, 8)
        B, O = out["0.q_proj"]
        B, O = B.double(), O.double()
        k = B.shape[1]
        self.assertEqual(k, 16)
        self.assertTrue(torch.allclose(B.T @ B, torch.eye(k, dtype=B.dtype), atol=1e-6))
        self.assertAlmostEqual(torch.linalg.det(O).item(), 1.0, places=5)
        A, T = X.double() @ q.w4.double().T @ B, X.double() @ lin.weight.double().T @ B
        obj = lambda R: (A @ R - T).pow(2).sum().item()
        best = obj(O)
        self.assertLessEqual(best, obj(torch.eye(k, dtype=B.dtype)) + 1e-6)
        for s in range(20):
            self.assertLessEqual(best, obj(rand_rot(k, s)) + 1e-6)
        for s in range(5):                              # local optimality: small rotations do not help
            E = 1e-3 * torch.randn(k, k, dtype=B.dtype, generator=torch.Generator().manual_seed(s))
            self.assertLessEqual(best, obj(O @ torch.linalg.matrix_exp(E - E.T)) + 1e-9)
        self.assertIsNone(q.gram)


# --------------------------------------------------------------------------------------------------------------------------
class TestLossAndSchedule(unittest.TestCase):
    def test_divergences(self):
        g = torch.Generator().manual_seed(0)
        lv, ld = torch.randn(7, 50, generator=g).log_softmax(-1), torch.randn(7, 50, generator=g).log_softmax(-1)
        p, q = lv.exp(), ld.exp()
        self.assertTrue(torch.allclose(L.divergence(lv, ld, "fkl"), (p * (p.log() - q.log())).sum(-1), atol=1e-6))
        self.assertTrue(torch.allclose(L.divergence(lv, ld, "rkl"), (q * (q.log() - p.log())).sum(-1), atol=1e-6))
        tv = L.divergence(lv, ld, "tv")
        self.assertTrue(torch.allclose(tv, (p - q).clamp(min=0).sum(-1), atol=1e-6))   # TV = sum of positive part
        self.assertTrue(((tv >= 0) & (tv <= 1)).all())
        for kind in ("fkl", "rkl", "tv"):
            self.assertTrue((L.divergence(lv, ld, kind) >= -1e-7).all())
            self.assertLess(L.divergence(lv, lv, kind).abs().max().item(), 1e-6)
        self.assertTrue((L.divergence(lv, ld, "fkl") >= 2 * tv ** 2 - 1e-6).all())      # Pinsker

    def test_schedules(self):
        S = 100
        self.assertAlmostEqual(L.lr_factor(0, S), 1 / 8)
        self.assertAlmostEqual(L.lr_factor(7, S), 1.0)
        self.assertAlmostEqual(L.lr_factor(8, S), 1.0)                         # cosine starts at the peak
        self.assertAlmostEqual(L.lr_factor(S - 1, S), 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * 91 / 92)))
        self.assertAlmostEqual(L.lr_factor(8 + 46, S), 0.55)                   # halfway: (1 + floor) / 2
        c = [L.lr_factor(t, S) for t in range(8, S)]
        self.assertTrue(all(a >= b for a, b in zip(c, c[1:])))
        self.assertTrue(all(L.lr_factor(t, S, "constant") == 1.0 for t in range(8, S)))
        self.assertAlmostEqual(L.lr_factor(S - 1, S, "linear", floor=0.0), 1 / 92)   # floor is reached at t = steps, one past
        self.assertAlmostEqual(L.lr_factor(S, S, "linear", floor=0.0), 0.0)          # the last update (historic behaviour)
        self.assertAlmostEqual(L.lr_factor(0, S, warm=0), 1.0)                 # no warmup
        self.assertTrue(all(0 < L.lr_factor(t, S, s) <= 1 for t in range(S) for s in ("cosine", "linear", "constant")))


# --------------------------------------------------------------------------------------------------------------------------
class TestAcceptLen(unittest.TestCase):
    def brute(self, a, g):
        """Average over starts t of E[tokens] = 1 + sum_j prod_{i<j} a[t+i]."""
        T = len(a)
        out = []
        for t in range(T - g + 1):
            e, run = 1.0, 1.0
            for j in range(g):
                run *= a[t + j]; e += run
            out.append(e)
        return sum(out) / len(out)

    def test_matches_brute_force(self):
        a = torch.rand(3, 40, generator=torch.Generator().manual_seed(0))
        for g in (1, 2, 4, 8):
            got = tokens_per_round(a, g)
            for w in range(3):
                self.assertAlmostEqual(got[w].item(), self.brute(a[w].tolist(), g), places=10)

    def test_limits(self):
        self.assertTrue(torch.allclose(tokens_per_round(torch.ones(2, 20), 5), torch.full((2,), 6.0, dtype=torch.float64)))
        self.assertTrue(torch.allclose(tokens_per_round(torch.zeros(2, 20), 5), torch.ones(2, dtype=torch.float64)))
        c = torch.full((1, 50), 0.8)
        self.assertAlmostEqual(tokens_per_round(c, 4).item(), (1 - 0.8 ** 5) / (1 - 0.8), places=6)    # 0.8 stored in fp32   # geometric

    def test_monte_carlo_agreement(self):
        """Simulated accept/reject rounds with per-position acceptance alpha match the formula."""
        g, a = 4, torch.rand(1, 64, generator=torch.Generator().manual_seed(1)) * 0.5 + 0.5
        gen = torch.Generator().manual_seed(2)
        tot, n = 0.0, 0
        for t in range(64 - g + 1):
            u = torch.rand(20000, g, generator=gen)
            acc = (u < a[0, t:t + g]).int().cumprod(1).sum(1)
            tot += (acc + 1).float().sum().item(); n += 20000
        self.assertAlmostEqual(tot / n, tokens_per_round(a, g).item(), delta=0.01)

    def test_boot_diff(self):
        m, lo, hi = boot_diff([3.0] * 10, [1.0] * 10)
        self.assertAlmostEqual(m, 2.0); self.assertAlmostEqual(lo, 2.0); self.assertAlmostEqual(hi, 2.0)
        x = torch.randn(30, generator=torch.Generator().manual_seed(0))
        m, lo, hi = boot_diff(x + 0.5, x * 0.9)
        self.assertLessEqual(lo, m); self.assertLessEqual(m, hi)


# --------------------------------------------------------------------------------------------------------------------------
class TestStorage(unittest.TestCase):
    def test_qsym(self):
        from eval_corr_quant import qsym
        B = rand_orth(256, 16).float()
        for bits, tol in ((8, 1 / 127), (4, 1 / 7)):
            Bq = qsym(B, bits)
            self.assertEqual(Bq.shape, B.shape)
            step = B.reshape(2, 128, 16).abs().amax(1, keepdim=True) / (2 ** (bits - 1) - 1)
            self.assertTrue(((Bq - B).reshape(2, 128, 16).abs() <= step / 2 + 1e-7).all())

    def test_load_corr_sign_fix(self):
        """R_parts re-runs QR on B, which can flip column signs; load_corr must compensate so B O B^T is unchanged."""
        from spec_mc import load_corr
        import tempfile
        torch.manual_seed(0)
        lin = torch.nn.Linear(256, 128, bias=False)
        q = L.QLinear(lin, "rtn_asym", "0.q_proj", True)
        B = rand_orth(128, 16).float() * torch.tensor([1.0, -1.0] * 8)        # orthonormal, mixed signs
        O = rand_rot(16, 3).float()
        dev = "cuda" if GPU else "cpu"
        with tempfile.NamedTemporaryFile(suffix=".pt") as f:
            torch.save({"0.q_proj": (B, O)}, f.name)
            with mock.patch.object(torch.Tensor, "cuda", lambda self, *a, **k: self.to(dev)):
                load_corr({"0.q_proj": q}, f.name)
        B2, O2 = q.R_parts()
        self.assertTrue(torch.allclose((B2 @ O2 @ B2.T).cpu(), B @ O @ B.T, atol=1e-5))


# --------------------------------------------------------------------------------------------------------------------------
@unittest.skipUnless(GPU, "needs CUDA")
class TestTinyModel(unittest.TestCase):
    """End-to-end on a tiny random Qwen3 with the harness's KV-quantizing attention (T > 256 so KV4/KV8 are active)."""

    @classmethod
    def setUpClass(cls):
        from transformers import AttentionInterface, Qwen3Config, Qwen3ForCausalLM
        tfb.ST.update(vq=True, shared=True, kaxis="ch", window="qs", sym=False, kgroup=128, bits=4)
        AttentionInterface.register("kvq", tfb.kv_attention)
        cfg = Qwen3Config(vocab_size=96, hidden_size=128, intermediate_size=256, num_hidden_layers=2, num_attention_heads=4,
                          num_key_value_heads=2, head_dim=32, max_position_embeddings=1024, initializer_range=0.2,
                          tie_word_embeddings=False)
        cfg._attn_implementation = "kvq"
        torch.manual_seed(0)
        cls.model = Qwen3ForCausalLM(cfg).cuda().eval()
        cls.model.requires_grad_(False)
        I = torch.eye(32, device="cuda")
        tfb.ST["R"] = {l: I.expand(2, 32, 32).contiguous() for l in range(2)}
        tfb.ST["RinvT"] = tfb.ST["R"]
        cls.mods = L.wrap(cls.model, "rtn_asym", w8=False)
        g = torch.Generator().manual_seed(0)
        cls.win = [torch.randint(0, 96, (320,), generator=g) for _ in range(4)]
        L.set_mode("fp"); L.WM["collect"] = True
        with torch.no_grad():
            for x in cls.win:
                cls.model(x[None].cuda())
        L.WM["collect"] = False
        L.step1(cls.mods, 8)
        cls.init = {n: (q.Bp.detach().clone(), q.O0.clone()) for n, q in cls.mods.items() if q.Bp is not None}

    def reset(self):
        for n, (B, O) in self.init.items():
            self.mods[n].set_corr(B, O)

    def tearDown(self):
        L.WM.update(mode="w16", corr=True, vw8=False)

    def test_corrections_installed(self):
        names = {n.split(".")[1] for n in self.init}
        self.assertEqual(names, set(L.TARGETS))
        self.assertEqual(len(self.init), 2 * len(L.TARGETS))

    def test_evaluate_consistent(self):
        self.reset()
        r = L.evaluate(self.model, self.win[:2], keep=True)
        self.assertAlmostEqual(r["rejection"], 100 * (1 - r["_alpha"].float().mean().item()), places=1)
        self.assertAlmostEqual(r["rejection"], sum(r["per_window"]) / 2, places=4)          # equal-length windows
        self.assertGreater(r["rejection"], 0)
        r0 = L.evaluate(self.model, self.win[:2], corr=False)
        self.assertTrue(L.WM["corr"])                                                        # flag restored
        self.assertNotAlmostEqual(r0["rejection"], r["rejection"], places=4)

    def test_eval_skip(self):
        self.reset()
        full = L.evaluate(self.model, self.win[:2], keep=True)
        L.WM["skip"] = 100
        try:
            part = L.evaluate(self.model, self.win[:2], keep=True)
        finally:
            L.WM["skip"] = 0
        self.assertEqual(tuple(part["_alpha"].shape), (2, 220))
        self.assertTrue(torch.equal(part["_alpha"], full["_alpha"][:, 100:]))
        self.assertAlmostEqual(part["rejection"], 100 * (1 - full["_alpha"][:, 100:].float().mean().item()), places=1)

    def test_step1_helps_on_calibration(self):
        self.reset()
        r0 = L.evaluate(self.model, self.win, corr=False)
        r1 = L.evaluate(self.model, self.win)
        self.assertLess(r1["vocab_kl"], r0["vocab_kl"])

    def test_sample_draft(self):
        self.reset()
        pre = self.win[0][:300]
        a = L.sample_draft(self.model, pre, 12, torch.Generator(device="cuda").manual_seed(5))
        b = L.sample_draft(self.model, pre, 12, torch.Generator(device="cuda").manual_seed(5))
        self.assertEqual(a.shape[0], 312)
        self.assertTrue(torch.equal(a[:300].cpu(), pre))
        self.assertTrue(torch.equal(a, b))
        self.assertTrue(((a >= 0) & (a < 96)).all())
        self.assertEqual(tfb.ST["mode"], "draft")

    def grads_of(self, run):
        """Run step2 for one update with clip off, capturing the gradients it applies."""
        got = {}
        real = torch.nn.utils.clip_grad_norm_
        def spy(params, max_norm):
            params = list(params)
            got["g"] = [p.grad.detach().clone() for p in params]
            return real(params, max_norm)
        with mock.patch.object(torch.nn.utils, "clip_grad_norm_", spy), open(os.devnull, "w") as log:
            out = run(log)
        return got["g"], out

    def manual_grad(self, x, start, kind):
        params = [p for q in self.mods.values() if q.Bp is not None for p in (q.Bp, q.A)]
        x = x[None].cuda()
        with torch.no_grad():
            L.set_mode("cap"); self.model(x)
            L.set_mode("verify"); lv = self.model(x).logits[0, start:].float().log_softmax(-1)
        L.set_mode("draft")
        ld = self.model(x).logits[0, start:].float().log_softmax(-1)
        loss = L.divergence(lv, ld, kind).mean()
        return torch.autograd.grad(loss, params)

    def test_batch_accumulation_is_mean(self):
        for kind in ("fkl", "rkl", "tv"):
            self.reset()
            ref = [(a + b) / 2 for a, b in zip(self.manual_grad(self.win[0], 0, kind), self.manual_grad(self.win[1], 0, kind))]
            self.reset()
            g, out = self.grads_of(lambda log: L.step2(self.model, self.mods, self.win, 1, 1e-3, log,
                                                       o=dict(batch=2, clip=0, loss=kind)))
            for a, b in zip(g, ref):
                self.assertTrue(torch.allclose(a, b, atol=1e-5, rtol=1e-3), kind)
            self.assertEqual(out["train"][0]["n_onpolicy"], 0)

    def test_onpolicy_scores_only_rollout(self):
        self.reset()
        o = dict(batch=1, clip=0, onpolicy=1.0, op_prefix=290, op_gen=10, seed=0)
        g, out = self.grads_of(lambda log: L.step2(self.model, self.mods, self.win, 1, 1e-3, log, o=o))
        self.assertEqual(out["train"][0]["n_onpolicy"], 1)
        self.reset()                                    # replay the same rollout (same generator seed as step2 uses)
        roll = L.sample_draft(self.model, self.win[0][:290], 10, torch.Generator(device="cuda").manual_seed(1234))
        ref = self.manual_grad(roll, 289, "fkl")
        for a, b in zip(g, ref):
            self.assertTrue(torch.allclose(a, b, atol=1e-5, rtol=1e-3))
        wrong = self.manual_grad(roll, 0, "fkl")        # scoring the whole sequence would give a different gradient
        self.assertFalse(all(torch.allclose(a, b, atol=1e-5, rtol=1e-3) for a, b in zip(g, wrong)))

    def test_onpolicy_fraction(self):
        self.reset()
        o = dict(batch=2, onpolicy=0.5, op_prefix=290, op_gen=2, seed=0)
        with open(os.devnull, "w") as log:
            out = L.step2(self.model, self.mods, self.win, 12, 1e-5, log, o=o)
        n = sum(h["n_onpolicy"] for h in out["train"])
        self.assertTrue(4 <= n <= 20, n)                # 24 draws at p = 0.5

    def test_distillation_reduces_train_loss(self):
        for kind in ("fkl", "rkl", "tv"):
            self.reset()
            x = [self.win[0]]
            before = L.divergence(*self.logps(x[0]), kind).mean().item()
            with open(os.devnull, "w") as log:
                L.step2(self.model, self.mods, x, 30, 3e-3, log, o=dict(loss=kind, warmup=2))
            after = L.divergence(*self.logps(x[0]), kind).mean().item()
            self.assertLess(after, before, kind)
            for q in self.mods.values():                # still a rotation after training
                if q.Bp is not None:
                    B, O = q.R_parts()
                    self.assertTrue(torch.allclose(O.T @ O, torch.eye(O.shape[0], device="cuda"), atol=1e-4))

    @torch.no_grad()
    def logps(self, x):
        x = x[None].cuda()
        L.set_mode("cap"); self.model(x)
        L.set_mode("verify"); lv = self.model(x).logits[0].float().log_softmax(-1)
        L.set_mode("draft"); ld = self.model(x).logits[0].float().log_softmax(-1)
        return lv, ld


if __name__ == "__main__":
    unittest.main()
