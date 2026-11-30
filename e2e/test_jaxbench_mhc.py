"""End-to-end differential tests for `JAXBench/benchmark/level2/56p_DeepSeek_V4_MHC/baseline.py`."""

from __future__ import annotations

import jax.numpy as jnp
import ml_dtypes
import numpy as np
import pytest

from conftest import load_kernel_module, tpu_interpret_mode

RMS_EPS = 1e-6
HC_PRE_EPS = 1e-6


@pytest.fixture(scope="module")
def mhc_mod():
    return load_kernel_module(
        "JAXBench/benchmark/level2/56p_DeepSeek_V4_MHC/baseline.py",
        "_tkl_e2e_jaxbench_mhc",
    )


def _mhc_exact_ref(
    x: np.ndarray,
    res: np.ndarray,
    post: np.ndarray,
    comb: np.ndarray,
    fn: np.ndarray,
    hc_scale: np.ndarray,
    hc_base: np.ndarray,
    hc_mult: int,
    rms_eps: float,
    hc_pre_eps: float,
    gemm_precision: str,
    *,
    round_streams_bf16: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """NumPy float64 reference written directly from the `*_exact` Lean theorems.

    - `jaxbenchMhcStream_exact`:
      `g[t, j * h + c] = post[t, j] * x[t, c] + sum_i comb[t, i * m + j] * res[t, i * h + c]`
    - `jaxbenchMhcSqrsum_exact`:
      `sqrsum[t, 0] = sum_k g[t, k]^2`
    - `jaxbenchMhcMix_exact`:
      `mixes[t, n] = sum_k g[t, k] * fn_eff[n, k]`
      where `fn_eff = fn` (`fn_hi + fn_mid + fn_lo`) in `'highest'` mode and `fn_hi` in `'default'`
    - `jaxbenchMhcLayer_exact`:
      `pre_mix[t, i] = sigmoid(mixes[t, i] / sqrt(sqrsum[t, 0] / (m * h) + rms_eps) * sc[0] + hb[i]) + hc_pre_eps`
      `layer[t, c] = sum_i pre_mix[t, i] * g[t, i * h + c]`
    """
    num_tokens, hidden_size = x.shape
    hc_hidden = hc_mult * hidden_size

    x64 = x.astype(np.float64)
    res64 = res.astype(np.float64).reshape(num_tokens, hc_mult, hidden_size)
    post64 = post.astype(np.float64)
    comb64 = comb.astype(np.float64).reshape(num_tokens, hc_mult, hc_mult)

    # Stream recombination: g[t, j, c] = post[t, j] * x[t, c] + sum_i comb[t, i, j] * res[t, i, c]
    streams = post64[:, :, None] * x64[:, None, :] + np.einsum(
        "tij,tih->tjh", comb64, res64
    )
    g = streams.reshape(num_tokens, hc_hidden)
    if round_streams_bf16:
        # Match `_fused_kernel` rounding `new_bf = acc.astype(bf16)` before GEMM / sqrsum / collapse.
        g = g.astype(np.float32).astype(ml_dtypes.bfloat16).astype(np.float64)

    if gemm_precision == "highest":
        fn_eff = fn.astype(np.float64)
    else:
        fn_eff = fn.astype(ml_dtypes.bfloat16).astype(np.float64)

    mixes = g @ fn_eff.T
    sqrsum = np.sum(g * g, axis=-1, keepdims=True)

    inv_rms = 1.0 / np.sqrt(sqrsum / float(hc_hidden) + rms_eps)
    scaled = mixes[:, :hc_mult] * inv_rms
    pre_logits = scaled * float(hc_scale[0]) + hc_base[:hc_mult].astype(np.float64)[None, :]
    pre_mix = 1.0 / (1.0 + np.exp(-pre_logits)) + hc_pre_eps

    g_streams = g.reshape(num_tokens, hc_mult, hidden_size)
    layer = np.einsum("tm,tmh->th", pre_mix, g_streams)
    return g, mixes, sqrsum, layer


def _make_inputs(rng, num_tokens, hc_mult, hidden_size, hc_mult3):
    hc_hidden = hc_mult * hidden_size
    x = rng.standard_normal((num_tokens, hidden_size)).astype(np.float32).astype(ml_dtypes.bfloat16)
    res = rng.standard_normal((num_tokens, hc_hidden)).astype(np.float32).astype(ml_dtypes.bfloat16)
    post = rng.uniform(0.2, 1.2, size=(num_tokens, hc_mult)).astype(np.float32)
    comb = rng.uniform(0.1, 0.5, size=(num_tokens, hc_mult * hc_mult)).astype(np.float32)
    fn = (rng.standard_normal((hc_mult3, hc_hidden)).astype(np.float32) * 0.05).astype(np.float32)
    hc_scale = rng.uniform(0.3, 1.5, size=(3,)).astype(np.float32)
    hc_base = rng.uniform(-0.5, 0.5, size=(hc_mult3,)).astype(np.float32)
    return x, res, post, comb, fn, hc_scale, hc_base


def _run(mhc_mod, x, res, post, comb, fn, hc_scale, hc_base, tb, gemm_precision):
    new_res, mixes, sqrsum, layer = mhc_mod.fused_post_pre_mixes(
        jnp.asarray(x, dtype=jnp.bfloat16),
        jnp.asarray(res, dtype=jnp.bfloat16),
        jnp.asarray(post, dtype=jnp.float32),
        jnp.asarray(comb, dtype=jnp.float32),
        jnp.asarray(fn, dtype=jnp.float32),
        jnp.asarray(hc_scale, dtype=jnp.float32),
        jnp.asarray(hc_base, dtype=jnp.float32),
        RMS_EPS,
        HC_PRE_EPS,
        token_block_size=tb,
        gemm_precision=gemm_precision,
    )
    return (
        np.asarray(new_res),
        np.asarray(mixes),
        np.asarray(sqrsum),
        np.asarray(layer),
    )


@pytest.mark.parametrize(
    "num_tokens, tb, hc_mult, hidden_size, hc_mult3, gemm_precision",
    [
        # Exact multiple of tb: 3 token blocks (grid=(3,)), DeepSeek-V4 hc_mult=4, 3-pass highest
        (48, 16, 4, 32, 24, "highest"),
        # Exact multiple of tb: 3 token blocks, 1-pass default (fn_hi only)
        (48, 16, 4, 32, 24, "default"),
        # Non-multiple of tb (pad_to -> 48, 3 token blocks, trim_to -> 37), hc_mult=4
        (37, 16, 4, 16, 24, "highest"),
        # Smaller stream count hc_mult=2, hc_mult3=8, 2 token blocks
        (32, 16, 2, 32, 8, "highest"),
        (32, 16, 2, 32, 8, "default"),
    ],
)
def test_jaxbench_mhc_matches_exact_spec(
    mhc_mod, num_tokens, tb, hc_mult, hidden_size, hc_mult3, gemm_precision
):
    rng = np.random.default_rng(
        500 + num_tokens * 13 + hc_mult * 7 + hidden_size + (1 if gemm_precision == "highest" else 0)
    )
    x, res, post, comb, fn, hc_scale, hc_base = _make_inputs(
        rng, num_tokens, hc_mult, hidden_size, hc_mult3
    )

    with tpu_interpret_mode():
        new_res, mixes, sqrsum, layer = _run(
            mhc_mod, x, res, post, comb, fn, hc_scale, hc_base, tb, gemm_precision
        )

    hc_hidden = hc_mult * hidden_size
    assert new_res.shape == (num_tokens, hc_hidden) and new_res.dtype == ml_dtypes.bfloat16
    assert mixes.shape == (num_tokens, hc_mult3) and mixes.dtype == np.float32
    assert sqrsum.shape == (num_tokens, 1) and sqrsum.dtype == np.float32
    assert layer.shape == (num_tokens, hidden_size) and layer.dtype == ml_dtypes.bfloat16

    # 1. Compare against the `*_exact` formulas evaluated on bf16-rounded streams `g_bf`
    # (isolates kernel arithmetic from the intentional bf16 stream rounding at baseline.py:281):
    # - new_res (bf16): 7 mantissa bits, 1 ULP = 2^-7 = 7.8125e-3 -> rtol=1e-2, atol=1e-4.
    # - mixes (f32): 3-pass split recovers f32 fn to ~1 f32 ULP (highest) or exact fn_hi (default),
    #   dot accumulates in f32 -> rtol=1e-4, atol=1e-4.
    # - sqrsum (f32): pure f32 sum of squares of bf16 values -> rtol=1e-5, atol=1e-5.
    # - layer2d (bf16): f32 collapse rounded once to bf16 -> rtol=1e-2, atol=1e-3.
    ref_g, ref_mixes, ref_sqr, ref_layer = _mhc_exact_ref(
        x, res, post, comb, fn, hc_scale, hc_base,
        hc_mult, RMS_EPS, HC_PRE_EPS, gemm_precision,
        round_streams_bf16=True,
    )
    np.testing.assert_allclose(new_res.astype(np.float32), ref_g, rtol=1e-2, atol=1e-4)
    np.testing.assert_allclose(mixes, ref_mixes, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(sqrsum, ref_sqr, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(layer.astype(np.float32), ref_layer, rtol=1e-2, atol=1e-3)

    # 2. Compare against pure unrounded exact-arithmetic reference (`*_exact` without intermediate
    # bf16 stream cast): stream rounding injects up to ~0.5 bf16 ULP (~3.9e-3) relative error into
    # g, ~7.8e-3 into sqrsum = sum(g^2), and relative L2 <= 1e-2 into mixes and layer2d.
    exact_g, exact_mixes, exact_sqr, exact_layer = _mhc_exact_ref(
        x, res, post, comb, fn, hc_scale, hc_base,
        hc_mult, RMS_EPS, HC_PRE_EPS, gemm_precision,
        round_streams_bf16=False,
    )
    np.testing.assert_allclose(new_res.astype(np.float32), exact_g, rtol=1e-2, atol=1e-4)
    np.testing.assert_allclose(sqrsum, exact_sqr, rtol=2e-2, atol=1e-3)
    rel_l2_mix = float(
        np.linalg.norm(mixes.astype(np.float64) - exact_mixes)
        / np.linalg.norm(exact_mixes)
    )
    rel_l2_lay = float(
        np.linalg.norm(layer.astype(np.float64) - exact_layer)
        / np.linalg.norm(exact_layer)
    )
    assert rel_l2_mix <= 1e-2, f"mixes rel_l2={rel_l2_mix:.5f}"
    assert rel_l2_lay <= 1e-2, f"layer rel_l2={rel_l2_lay:.5f}"


def test_jaxbench_mhc_exact_integers(mhc_mod):
    # Small integers whose intermediate streams, squared sums, and dot products stay within
    # bf16's exact integer range (<= 256): new_res, sqrsum, and mixes match the exact theorem
    # formulas bit-for-bit.
    num_tokens, tb, hc_mult, hidden_size, hc_mult3 = 32, 16, 2, 8, 6
    hc_hidden = hc_mult * hidden_size
    rng = np.random.default_rng(707)

    x = rng.integers(-2, 3, size=(num_tokens, hidden_size)).astype(np.float32).astype(ml_dtypes.bfloat16)
    res = rng.integers(-2, 3, size=(num_tokens, hc_hidden)).astype(np.float32).astype(ml_dtypes.bfloat16)
    post = rng.integers(-1, 3, size=(num_tokens, hc_mult)).astype(np.float32)
    comb = rng.integers(-1, 2, size=(num_tokens, hc_mult * hc_mult)).astype(np.float32)
    fn = rng.integers(-2, 3, size=(hc_mult3, hc_hidden)).astype(np.float32)
    hc_scale = np.array([1.0, 0.5, 0.25], dtype=np.float32)
    hc_base = np.zeros((hc_mult3,), dtype=np.float32)

    with tpu_interpret_mode():
        new_res, mixes, sqrsum, layer = _run(
            mhc_mod, x, res, post, comb, fn, hc_scale, hc_base, tb, "highest"
        )

    exact_g, exact_mixes, exact_sqr, exact_layer = _mhc_exact_ref(
        x, res, post, comb, fn, hc_scale, hc_base,
        hc_mult, RMS_EPS, HC_PRE_EPS, "highest",
        round_streams_bf16=False,
    )
    np.testing.assert_array_equal(new_res, exact_g.astype(ml_dtypes.bfloat16))
    np.testing.assert_array_equal(mixes, exact_mixes.astype(np.float32))
    np.testing.assert_array_equal(sqrsum, exact_sqr.astype(np.float32))
    np.testing.assert_allclose(layer.astype(np.float32), exact_layer, rtol=1e-2, atol=1e-3)


@pytest.mark.parametrize("gemm_precision", ["highest", "default"])
def test_jaxbench_mhc_token_independent(mhc_mod, gemm_precision):
    # Checks `jaxbenchMhc_token_independent`: mutating other tokens (both in the same token block
    # and in a different token block) and unused resident entries (`hc_scale[1:]`, `hc_base[m:]`)
    # leaves token `target`'s rows of all four outputs bit-for-bit identical.
    num_tokens, tb, hc_mult, hidden_size, hc_mult3 = 48, 16, 4, 16, 24
    rng = np.random.default_rng(909 + (1 if gemm_precision == "highest" else 0))
    x_a, res_a, post_a, comb_a, fn, sc_a, hb_a = _make_inputs(
        rng, num_tokens, hc_mult, hidden_size, hc_mult3
    )

    x_b, res_b, post_b, comb_b = x_a.copy(), res_a.copy(), post_a.copy(), comb_a.copy()
    sc_b, hb_b = sc_a.copy(), hb_a.copy()

    # Keep token `target = 5` (in block 0) unchanged; overwrite token 6 (same block) and
    # token 21 (block 1), plus unused resident entries sc[1:] and hb[hc_mult:].
    target = 5
    for other in (6, 21):
        x_b[other] = rng.standard_normal(hidden_size).astype(np.float32).astype(ml_dtypes.bfloat16)
        res_b[other] = (
            rng.standard_normal(hc_mult * hidden_size).astype(np.float32).astype(ml_dtypes.bfloat16)
        )
        post_b[other] = rng.uniform(-2.0, 2.0, size=hc_mult).astype(np.float32)
        comb_b[other] = rng.uniform(-2.0, 2.0, size=hc_mult * hc_mult).astype(np.float32)
    sc_b[1:] = np.array([123.0, -456.0], dtype=np.float32)
    hb_b[hc_mult:] = np.full((hc_mult3 - hc_mult,), 42.0, dtype=np.float32)

    with tpu_interpret_mode():
        nr_a, mx_a, sq_a, ly_a = _run(
            mhc_mod, x_a, res_a, post_a, comb_a, fn, sc_a, hb_a, tb, gemm_precision
        )
        nr_b, mx_b, sq_b, ly_b = _run(
            mhc_mod, x_b, res_b, post_b, comb_b, fn, sc_b, hb_b, tb, gemm_precision
        )

    np.testing.assert_array_equal(nr_a[target], nr_b[target])
    np.testing.assert_array_equal(mx_a[target], mx_b[target])
    np.testing.assert_array_equal(sq_a[target], sq_b[target])
    np.testing.assert_array_equal(ly_a[target], ly_b[target])
