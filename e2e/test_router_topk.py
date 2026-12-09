"""End-to-end differential tests for `sglang_tpu/kernels/router_topk.py`."""

from __future__ import annotations

import importlib.util
import sys
import types

import jax.numpy as jnp
import ml_dtypes
import numpy as np
import pytest

from conftest import kernels_dir, load_kernel_module, tpu_interpret_mode

EPS = 1e-20
SCALE = 2.5
VMEM_HELPER_PATH = "sglang_tpu/kernels/vmem_limit.py"


@pytest.fixture(scope="module")
def router_mod():
    # `router_topk.py` lazily imports `sglang_tpu.kernels.vmem_limit` inside `_vmem_limit` at call
    # time. Load the fetched helper module (verified by blob SHA in `scripts/e2e.sh`) and keep it
    # registered in `sys.modules` for the duration of this test module.
    helper_file = kernels_dir() / VMEM_HELPER_PATH
    assert helper_file.is_file(), f"Fetched helper not found: {helper_file}"
    spec = importlib.util.spec_from_file_location("sglang_tpu.kernels.vmem_limit", helper_file)
    assert spec is not None and spec.loader is not None
    vmem_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(vmem_mod)

    pkg_root = types.ModuleType("sglang_tpu")
    pkg_root.__path__ = []
    pkg_kernels = types.ModuleType("sglang_tpu.kernels")
    pkg_kernels.__path__ = []
    injected = {
        "sglang_tpu": pkg_root,
        "sglang_tpu.kernels": pkg_kernels,
        "sglang_tpu.kernels.vmem_limit": vmem_mod,
    }
    saved = {name: sys.modules.get(name) for name in injected}
    try:
        for name, mod in injected.items():
            sys.modules[name] = mod
        yield load_kernel_module(
            "sglang_tpu/kernels/router_topk.py",
            "_tkl_e2e_router_topk",
        )
    finally:
        for name, prev in saved.items():
            if prev is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = prev


def _score_and_choice(logits: np.ndarray, bias: np.ndarray):
    # `score` and `choice` of TpuKernelLean.Examples.RouterTopk, with the opaque `RouterOps`
    # instantiated by the XLA CPU ops the interpreted kernel also runs: f32 sigmoid, rounded to
    # the logits dtype, promoted to f32, plus the f32 bias.
    x = jnp.asarray(logits)
    s = (1.0 / (1.0 + jnp.exp(-x.astype(jnp.float32)))).astype(x.dtype).astype(jnp.float32)
    c = s + jnp.asarray(bias, jnp.float32)[None, :]
    return np.asarray(s), np.asarray(c)


def _math_row_ref(
    s: np.ndarray,
    c: np.ndarray,
    k: int,
    renormalize: bool,
    *,
    use_rank_path: bool,
    eps: float = EPS,
    scale: float = SCALE,
):
    # `mathRow` (`routerTopk_correct`) and `mathRow1tok` (`routerTopk1tok_correct`):
    # rank[e] = #{j : c[j] > c[e] or (c[j] == c[e] and j < e)} (`Before`, `rank`),
    # ids[i] = the expert of rank i (`atRank`), weights = unbiased scores at those ids (`gatherAt`),
    # then:
    # - `_topk_kernel_1tok` (`renormRow1tok`): `weights / (sum(weights) + eps) * scale`;
    # - `_topk_kernel` (`renormRow`): sequential left-fold `total = (((0 + w_0) + w_1) + ...)`,
    #   then `w_i * (scale / (total + eps))` in float32.
    tokens, experts = c.shape
    lane = np.arange(experts)
    ids = np.empty((tokens, k), np.int32)
    weights = np.empty((tokens, k), np.float32)
    for t in range(tokens):
        cj = c[t][:, None]
        ce = c[t][None, :]
        before = (cj > ce) | ((cj == ce) & (lane[:, None] < lane[None, :]))  # [j, e]
        rank = before.sum(axis=0)
        assert np.array_equal(np.sort(rank), lane), "rank is not a permutation"
        by_rank = np.argsort(rank)
        ids[t] = by_rank[:k]
        weights[t] = s[t, by_rank[:k]]
    if renormalize:
        eps32 = np.float32(eps)
        scale32 = np.float32(scale)
        if use_rank_path:
            weights = weights / (weights.sum(axis=-1, keepdims=True) + eps32)
            weights = weights * scale32
        else:
            total = np.zeros((tokens,), np.float32)
            for r in range(k):
                total = total + weights[:, r]
            inv = scale32 / (total + eps32)
            weights = weights * inv[:, None]
    return weights, ids


def _tied_inputs(rng, tokens, experts, np_dtype):
    # Logits on a coarse grid that bf16 and f32 hold exactly, and a bias of three levels, so many
    # biased scores tie exactly and the lowest-id rule decides.
    logits = (rng.integers(-4, 5, size=(tokens, experts)) * 0.5).astype(np.float32)
    bias = rng.choice(np.array([-0.5, 0.0, 0.5], np.float32), size=(experts,))
    return logits.astype(np_dtype), bias


def _run(router_mod, logits, bias, k, renormalize, jnp_dtype, *, eps=EPS, scale=SCALE):
    with tpu_interpret_mode():
        w, ids = router_mod.router_topk_jax(
            jnp.asarray(logits, dtype=jnp_dtype),
            jnp.asarray(bias, dtype=jnp.float32),
            k,
            renormalize,
            eps,
            scale,
        )
    return np.asarray(w), np.asarray(ids)


def _uses_rank_path(tokens, experts, k):
    # router_topk.py:187 (`Supports1tok` / wrapper dispatch).
    return tokens == 1 and experts % 128 == 0 and k <= experts <= 1024


def _expected_block(tokens, experts):
    # `blockTokens` (`router_topk.py:20-23,206-208`).
    return min(tokens, max(128, min(512, 524288 // experts) // 128 * 128))


@pytest.mark.parametrize(
    "tokens, experts, k, dtype, renormalize",
    [
        # one-token rank path (`_topk_kernel_1tok`), Kimi-K3 shape and a two-tile shape
        (1, 896, 16, "bf16", True),
        (1, 256, 8, "bf16", False),
        (1, 384, 5, "f32", True),
        # single-tile round path (`_topk_kernel`), bf16 and f32
        (4, 288, 8, "bf16", True),
        (16, 896, 16, "bf16", False),
        # one token that misses the rank path (experts % 128 != 0): single-tile round path
        (1, 200, 8, "bf16", True),
        (3, 160, 6, "f32", True),
        (2, 128, 4, "f32", False),
        # multi-tile round path with a partial last tile:
        # tokens=700, experts=8 -> block=512, grid=(2,), 188 valid + 324 padded tokens in tile 1
        (700, 8, 4, "f32", True),
        (700, 8, 4, "bf16", False),
        # tokens=200, experts=4096 -> block=128, grid=(2,), 72 valid + 56 padded tokens in tile 1
        (200, 4096, 8, "bf16", True),
    ],
)
def test_router_topk_matches_mathRow(router_mod, tokens, experts, k, dtype, renormalize):
    np_dtype = ml_dtypes.bfloat16 if dtype == "bf16" else np.float32
    jnp_dtype = jnp.bfloat16 if dtype == "bf16" else jnp.float32
    rng = np.random.default_rng(1000 + tokens * 31 + experts + k)
    logits, bias = _tied_inputs(rng, tokens, experts, np_dtype)
    rank_path = _uses_rank_path(tokens, experts, k)

    w, ids = _run(router_mod, logits, bias, k, renormalize, jnp_dtype)
    assert w.shape == (tokens, k) and w.dtype == np.float32
    assert ids.shape == (tokens, k) and ids.dtype == np.int32

    s, c = _score_and_choice(logits.astype(np_dtype), bias)
    ref_w, ref_ids = _math_row_ref(s, c, k, renormalize, use_rank_path=rank_path)
    # Ids and the gathered scores are exact in the proof (compares, max, min over f32 iota <= 2^24,
    # one-term sums), so they must match bit for bit.
    np.testing.assert_array_equal(ids, ref_ids)
    if not renormalize:
        np.testing.assert_array_equal(w, ref_w)
    elif rank_path:
        # `_topk_kernel_1tok`'s `jnp.sum(weights, axis=-1)` (`rowSum`) is opaque: NumPy's f32 sum
        # order may differ from XLA's by an ulp.
        np.testing.assert_allclose(w, ref_w, rtol=2e-6, atol=0)
    else:
        # `_topk_kernel`'s renormalization follows the exact sequential left-fold sum
        # `((0 + w_0) + ...)`, one division `scale / (total + eps)`, and one multiply per weight.
        np.testing.assert_array_equal(w, ref_w)


@pytest.mark.parametrize(
    "tokens, experts, k, expected_block",
    [
        (700, 8, 4, 512),
        (200, 4096, 8, 128),
    ],
)
def test_router_topk_multitile_block_size_and_partial_last_tile(
    router_mod, monkeypatch, tokens, experts, k, expected_block
):
    # Assert the actual `block` chosen by `router_topk_jax` (captured at the `_vmem_limit` call)
    # matches `blockTokens`, exceeds one tile (`tokens > block`), and leaves a partial last tile
    # (`tokens % block != 0`), so TPU interpret mode fills trailing columns with NaN.
    assert _expected_block(tokens, experts) == expected_block
    assert tokens > expected_block and tokens % expected_block != 0

    seen_blocks = []
    real_vmem_limit = router_mod._vmem_limit

    def _spy_vmem_limit(tok, blk, exp, topk, itemsize):
        seen_blocks.append(blk)
        return real_vmem_limit(tok, blk, exp, topk, itemsize)

    monkeypatch.setattr(router_mod, "_vmem_limit", _spy_vmem_limit)

    rng = np.random.default_rng(7777 + tokens + experts)
    logits, bias = _tied_inputs(rng, tokens, experts, np.float32)
    w, ids = _run(router_mod, logits, bias, k, True, jnp.float32)

    assert seen_blocks == [expected_block]
    s, c = _score_and_choice(logits, bias)
    ref_w, ref_ids = _math_row_ref(s, c, k, True, use_rank_path=False)
    np.testing.assert_array_equal(ids, ref_ids)
    np.testing.assert_array_equal(w, ref_w)


@pytest.mark.parametrize("tokens", [1, 2])
def test_router_topk_cutoff_ties_take_lowest_ids(router_mod, tokens):
    # The benchmark's tie case: the first k-1 logits are 1, everything else 0, bias 0. Every other
    # expert ties at the cutoff, so slot k-1 must be expert k-1 (the lowest tied id). T=1 takes
    # the rank path (`_topk_kernel_1tok`), T=2 takes the round path (`_topk_kernel`).
    experts, k = 896, 16
    logits = np.zeros((tokens, experts), np.float32)
    logits[:, : k - 1] = 1.0
    logits = logits.astype(ml_dtypes.bfloat16)
    bias = np.zeros((experts,), np.float32)
    rank_path = _uses_rank_path(tokens, experts, k)
    assert rank_path == (tokens == 1)

    w, ids = _run(router_mod, logits, bias, k, True, jnp.bfloat16)
    np.testing.assert_array_equal(ids, np.tile(np.arange(k, dtype=np.int32), (tokens, 1)))
    s, c = _score_and_choice(logits, bias)
    ref_w, ref_ids = _math_row_ref(s, c, k, True, use_rank_path=rank_path)
    np.testing.assert_array_equal(ids, ref_ids)
    if rank_path:
        np.testing.assert_allclose(w, ref_w, rtol=2e-6, atol=0)
    else:
        np.testing.assert_array_equal(w, ref_w)


def test_router_topk_weights_are_unbiased_scores(router_mod):
    # Selection follows the biased choice, weights the unbiased score: expert 2 has the lowest
    # score but the largest bias, so it is picked first and its weight stays its own score.
    logits = np.array([[2.0, 1.0, -1.0, 0.0]], np.float32)
    bias = np.array([0.0, 0.0, 3.0, 0.0], np.float32)
    w, ids = _run(router_mod, logits, bias, 2, False, jnp.float32)
    np.testing.assert_array_equal(ids, np.array([[2, 0]], np.int32))
    s, _ = _score_and_choice(logits, bias)
    np.testing.assert_array_equal(w, s[:, [2, 0]])
