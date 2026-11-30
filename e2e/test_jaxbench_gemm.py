"""End-to-end differential tests for `JAXBench/benchmark/level1/8p_GEMM/optimized.py`."""

from __future__ import annotations

import jax.numpy as jnp
import ml_dtypes
import numpy as np
import pytest

from conftest import load_kernel_module, tpu_interpret_mode


@pytest.fixture(scope="module")
def gemm_mod():
    return load_kernel_module(
        "JAXBench/benchmark/level1/8p_GEMM/optimized.py",
        "_tkl_e2e_jaxbench_gemm",
    )


def _gemm_exact_ref(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    # Formula from TpuKernelLean.Examples.JaxbenchGemm.jaxbenchGemmElem_exact:
    # out[row, col] = sum_{k=0}^{gk*bk - 1} x[row, k] * y[k, col]  (x [M, K] @ y [K, N]).
    return x.astype(np.float64) @ y.astype(np.float64)


def _dtypes(name: str):
    if name == "bf16":
        return jnp.bfloat16, ml_dtypes.bfloat16
    if name == "f32":
        return jnp.float32, np.float32
    raise ValueError(f"Unexpected dtype name: {name}")


@pytest.mark.parametrize(
    "gm, gn, gk, l, r, bk, in_dtype, out_dtype",
    [
        # Asymmetric block shape (l=8, r=16), grid (2, 3, 2), bf16 -> bf16
        (2, 3, 2, 8, 16, 16, "bf16", None),
        # Multi-step on every axis, grid (3, 2, 3), bf16 -> bf16
        (3, 2, 3, 8, 8, 16, "bf16", None),
        # Float32 inputs and output, grid (2, 2, 3), l != r
        (2, 2, 3, 16, 8, 8, "f32", None),
        # Explicit out_dtype=float32 with bf16 inputs, grid (2, 2, 2)
        (2, 2, 2, 8, 16, 16, "bf16", "f32"),
    ],
)
def test_jaxbench_gemm_exact_integers_matches_jaxbenchGemmElem_exact(
    gemm_mod, gm, gn, gk, l, r, bk, in_dtype, out_dtype
):
    m, n, k = gm * l, gn * r, gk * bk
    in_jnp, in_np = _dtypes(in_dtype)
    if out_dtype is None:
        out_jnp_arg = None
        exp_np_dtype = in_np
    else:
        out_jnp_arg, exp_np_dtype = _dtypes(out_dtype)

    rng = np.random.default_rng(800 + m * 7 + n * 3 + k)
    x_f32 = np.zeros((m, k), dtype=np.float32)
    y_f32 = np.zeros((k, n), dtype=np.float32)
    # At most 8 nonzero entries per row of x and per column of y in {-2, -1, 1, 2}:
    # every product lies in [-4, 4] and every partial sum and final dot product lies
    # in [-32, 32], all exactly representable in both fp32 and bf16 (integers up to
    # 256 are exact in bf16). Therefore the kernel output must equal the reference
    # bit for bit.
    nnz = min(8, k)
    for row in range(m):
        cols = rng.choice(k, size=nnz, replace=False)
        x_f32[row, cols] = rng.choice([-2.0, -1.0, 1.0, 2.0], size=nnz)
    for col in range(n):
        rows = rng.choice(k, size=nnz, replace=False)
        y_f32[rows, col] = rng.choice([-2.0, -1.0, 1.0, 2.0], size=nnz)

    x_in = x_f32.astype(in_np)
    y_in = y_f32.astype(in_np)

    with tpu_interpret_mode():
        out_jax = gemm_mod.matmul(
            jnp.asarray(x_in, dtype=in_jnp),
            jnp.asarray(y_in, dtype=in_jnp),
            block_shape=(l, r),
            block_k=bk,
            out_dtype=out_jnp_arg,
        )

    out_np = np.asarray(out_jax)
    assert out_np.shape == (m, n)
    assert out_np.dtype == exp_np_dtype

    ref = _gemm_exact_ref(x_in, y_in).astype(exp_np_dtype)
    assert np.array_equal(out_np, ref)


def test_jaxbench_gemm_random_bf16_matches_jaxbenchGemmElem_exact(gemm_mod):
    # Random bf16 inputs on grid (3, 2, 4) with block_shape=(8, 16), block_k=32.
    rng = np.random.default_rng(850)
    l, r, bk = 8, 16, 32
    m, n, k = 3 * l, 2 * r, 4 * bk
    x_np = rng.standard_normal((m, k)).astype(np.float32).astype(ml_dtypes.bfloat16)
    y_np = rng.standard_normal((k, n)).astype(np.float32).astype(ml_dtypes.bfloat16)

    with tpu_interpret_mode():
        out_jax = gemm_mod.matmul(
            jnp.asarray(x_np, dtype=jnp.bfloat16),
            jnp.asarray(y_np, dtype=jnp.bfloat16),
            block_shape=(l, r),
            block_k=bk,
        )

    out_np = np.asarray(out_jax)
    assert out_np.shape == (m, n)
    assert out_np.dtype == ml_dtypes.bfloat16

    ref = _gemm_exact_ref(x_np, y_np)
    # Accumulation runs in fp32 over K=128 bf16 products and rounds once to bf16
    # (7 mantissa bits, 1 ULP = 2^-7 = 7.8125e-3). rtol=1e-2 covers 1 bf16 ULP;
    # atol=1e-3 covers cancellation near 0.
    np.testing.assert_allclose(out_np.astype(np.float32), ref, rtol=1e-2, atol=1e-3)


def test_jaxbench_gemm_non_multiple_k_truncates(gemm_mod):
    # Documents why `jaxbenchGemm_correct` requires `K = gk * bk` (D-JBG-DIVISIBLE):
    # `optimized.py:95` computes the K grid with floor division `x.shape[1] // block_k`
    # and never checks divisibility. When K is not a multiple of block_k, the kernel
    # silently drops the trailing `K % block_k` columns of x and rows of y.
    l, r, bk = 8, 8, 16
    m, n, k = 16, 16, 40  # 40 // 16 == 2 -> only the first 32 contraction indices run
    k_covered = (k // bk) * bk
    assert k_covered == 32 < k

    rng = np.random.default_rng(899)
    x_f32 = np.zeros((m, k), dtype=np.float32)
    y_f32 = np.zeros((k, n), dtype=np.float32)
    # Sparse exact integers inside the covered prefix [0, 32)...
    for row in range(m):
        cols = rng.choice(k_covered, size=6, replace=False)
        x_f32[row, cols] = rng.choice([-2.0, -1.0, 1.0, 2.0], size=6)
    for col in range(n):
        rows = rng.choice(k_covered, size=6, replace=False)
        y_f32[rows, col] = rng.choice([-2.0, -1.0, 1.0, 2.0], size=6)
    # ...and non-zero entries in the uncovered tail [32, 40) so the full matmul differs.
    x_f32[:, k_covered:] = 1.0
    y_f32[k_covered:, :] = 2.0

    x_bf16 = x_f32.astype(ml_dtypes.bfloat16)
    y_bf16 = y_f32.astype(ml_dtypes.bfloat16)

    with tpu_interpret_mode():
        out_jax = gemm_mod.matmul(
            jnp.asarray(x_bf16, dtype=jnp.bfloat16),
            jnp.asarray(y_bf16, dtype=jnp.bfloat16),
            block_shape=(l, r),
            block_k=bk,
        )

    out_np = np.asarray(out_jax)
    assert out_np.shape == (m, n)
    assert out_np.dtype == ml_dtypes.bfloat16

    ref_truncated = _gemm_exact_ref(x_bf16[:, :k_covered], y_bf16[:k_covered, :]).astype(
        ml_dtypes.bfloat16
    )
    ref_full = _gemm_exact_ref(x_bf16, y_bf16).astype(ml_dtypes.bfloat16)
    assert np.array_equal(out_np, ref_truncated)
    assert not np.array_equal(out_np, ref_full)
