"""End-to-end differential tests for `JAXBench/benchmark/level1/11p_Megablox_GMM/optimized.py`."""

from __future__ import annotations

import jax.numpy as jnp
import ml_dtypes
import numpy as np
import pytest

from conftest import load_kernel_module, tpu_interpret_mode


@pytest.fixture(scope="module")
def gmm_mod():
    return load_kernel_module(
        "JAXBench/benchmark/level1/11p_Megablox_GMM/optimized.py",
        "_tkl_e2e_jaxbench_gmm",
    )


def _dtypes(name: str):
    if name == "bf16":
        return jnp.bfloat16, ml_dtypes.bfloat16
    if name == "f32":
        return jnp.float32, np.float32
    raise ValueError(f"Unexpected dtype name: {name}")


def _gmm_exact_ref(
    lhs: np.ndarray,
    rhs: np.ndarray,
    group_sizes: np.ndarray,
    *,
    group_offset: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Reference implementing `TpuKernelLean.Examples.JaxbenchGmm.jaxbenchGmmElem_exact`.

    Returns `(ref, active_row_mask)` where for every active group `g` in
    `[group_offset, group_offset + rhs.shape[0])` and every row `r` in
    `[group_offsets[g], group_offsets[g + 1])`:
        ref[r, c] = sum_{k=0}^{tilesK*tk - 1} lhs[r, k] * rhs[g - group_offset, k, c].
    """
    m, _ = lhs.shape
    g_cur, _, n = rhs.shape
    group_offsets = np.concatenate(([0], np.cumsum(group_sizes, dtype=np.int64)))
    ref = np.zeros((m, n), dtype=np.float64)
    active_mask = np.zeros((m,), dtype=bool)
    lhs_f64 = lhs.astype(np.float64)
    rhs_f64 = rhs.astype(np.float64)
    for local_g in range(g_cur):
        g = group_offset + local_g
        r0 = int(group_offsets[g])
        r1 = int(group_offsets[g + 1])
        if r0 < r1:
            ref[r0:r1, :] = lhs_f64[r0:r1, :] @ rhs_f64[local_g, :, :]
            active_mask[r0:r1] = True
    return ref, active_mask


def _assert_valid_schedule(
    gmm_mod,
    *,
    group_sizes: np.ndarray,
    m: int,
    tm: int,
    group_offset: int,
    g_cur: int,
) -> None:
    """Call the real `make_group_metadata` and assert every field of Lean `ValidSchedule`."""
    assert m % tm == 0
    tiles_m = m // tm
    (go_j, gid_j, mt_j), num_active_j = gmm_mod.make_group_metadata(
        group_sizes=jnp.asarray(group_sizes, dtype=jnp.int32),
        m=m,
        tm=tm,
        start_group=jnp.array(group_offset, dtype=jnp.int32),
        num_nonzero_groups=g_cur,
        visit_empty_groups=False,
    )
    go = np.asarray(go_j, dtype=np.int64)
    gid = np.asarray(gid_j, dtype=np.int64)
    mt = np.asarray(mt_j, dtype=np.int64)
    v_count = int(np.asarray(num_active_j))

    # 1. `ValidSchedule.v_pos`: 0 < V
    assert v_count > 0
    assert v_count <= len(gid) and v_count <= len(mt)

    # 2. `ValidSchedule.go_mono`: non-decreasing on [groupOffset, groupOffset + gCur]
    active_go = go[group_offset : group_offset + g_cur + 1]
    assert np.all(active_go >= 0)
    assert np.all(active_go[:-1] <= active_go[1:])

    # 3-4. `ValidSchedule.gid_ge` and `ValidSchedule.gid_lt`
    active_gid = gid[:v_count]
    assert np.all(active_gid >= group_offset)
    assert np.all(active_gid < group_offset + g_cur)

    # 5-6. `ValidSchedule.mt_lt` and `ValidSchedule.mt_mono`
    active_mt = mt[:v_count]
    assert np.all(active_mt >= 0)
    assert np.all(active_mt < tiles_m)
    assert np.all(active_mt[:-1] <= active_mt[1:])

    # 7. `ValidSchedule.covered`: every row of every active group is covered by a visit
    # of that group to tile `r // tm`.
    visits = set(zip(active_gid.tolist(), active_mt.tolist()))
    for g in range(group_offset, group_offset + g_cur):
        for r in range(int(go[g]), int(go[g + 1])):
            assert (g, r // tm) in visits, (
                f"Active row {r} of group {g} (M tile {r // tm}) missing from visits {visits}"
            )


def _assert_n_tiling_bounds(n: int, tn: int) -> None:
    tiles_n = (n + tn - 1) // tn
    assert n > 0
    assert n <= tiles_n * tn
    assert tiles_n * tn < n + tn


@pytest.mark.parametrize(
    "m, k, n, tiling, group_sizes, group_offset, g_cur, in_dtype, out_dtype",
    [
        # Non-divisible N (20 % 16 != 0), 3 M tiles, shared M tiles, empty group 1, bf16 -> bf16
        (24, 32, 20, (8, 16, 16), [5, 0, 6, 13], 0, 4, "bf16", "bf16"),
        # Non-divisible N (25 % 16 != 0), 4 M tiles, multiple revisited M tiles, empty group 2, f32 -> f32
        (32, 32, 25, (8, 16, 16), [3, 7, 0, 10, 12], 0, 5, "f32", "f32"),
        # Sharded rhs (group_offset=1, g_cur=3 < G_total=5), non-divisible N (13 % 8 != 0),
        # empty active group 2, active groups share tiles with inactive/active neighbours, bf16 -> f32
        (24, 16, 13, (8, 8, 8), [5, 6, 0, 7, 6], 1, 3, "bf16", "f32"),
        # Divisible N (16 % 8 == 0), leading empty group 0, shared M tile 0, bf16 -> bf16
        (16, 16, 16, (8, 8, 8), [0, 3, 5, 8], 0, 4, "bf16", "bf16"),
    ],
)
def test_jaxbench_gmm_exact_integers_matches_jaxbenchGmmElem_exact(
    gmm_mod, m, k, n, tiling, group_sizes, group_offset, g_cur, in_dtype, out_dtype
):
    tm, tk, tn = tiling
    assert k % tk == 0
    _assert_n_tiling_bounds(n, tn)

    group_sizes_np = np.asarray(group_sizes, dtype=np.int32)
    _assert_valid_schedule(
        gmm_mod,
        group_sizes=group_sizes_np,
        m=m,
        tm=tm,
        group_offset=group_offset,
        g_cur=g_cur,
    )

    in_jnp, in_np = _dtypes(in_dtype)
    out_jnp, out_np_dtype = _dtypes(out_dtype)

    rng = np.random.default_rng(1100 + m * 13 + n * 7 + k + group_offset)
    lhs_f32 = np.zeros((m, k), dtype=np.float32)
    rhs_f32 = np.zeros((g_cur, k, n), dtype=np.float32)
    # Sparse small integers: at most 8 nonzeros per row/column in {-2, -1, 1, 2}, so every
    # product lies in [-4, 4] and every partial/final sum lies in [-32, 32], exact in both
    # fp32 and bf16.
    nnz = min(8, k)
    for row in range(m):
        cols = rng.choice(k, size=nnz, replace=False)
        lhs_f32[row, cols] = rng.choice([-2.0, -1.0, 1.0, 2.0], size=nnz)
    for g in range(g_cur):
        for col in range(n):
            rows = rng.choice(k, size=nnz, replace=False)
            rhs_f32[g, rows, col] = rng.choice([-2.0, -1.0, 1.0, 2.0], size=nnz)

    lhs_in = lhs_f32.astype(in_np)
    rhs_in = rhs_f32.astype(in_np)
    group_offset_arg = (
        None if group_offset == 0 and g_cur == len(group_sizes) else jnp.array(group_offset, dtype=jnp.int32)
    )

    with tpu_interpret_mode() as params:
        out_jax = gmm_mod.gmm(
            jnp.asarray(lhs_in, dtype=in_jnp),
            jnp.asarray(rhs_in, dtype=in_jnp),
            jnp.asarray(group_sizes_np, dtype=jnp.int32),
            preferred_element_type=out_jnp,
            tiling=tiling,
            group_offset=group_offset_arg,
            interpret=params,
        )

    out_np = np.asarray(out_jax)
    assert out_np.shape == (m, n)
    assert out_np.dtype == out_np_dtype

    ref_f64, active_mask = _gmm_exact_ref(
        lhs_in, rhs_in, group_sizes_np, group_offset=group_offset
    )
    ref = ref_f64.astype(out_np_dtype)
    assert np.any(active_mask)
    assert np.array_equal(out_np[active_mask], ref[active_mask])
    if g_cur < len(group_sizes):
        # Outside the pallas_call, gmm zeroes non-shard rows via `_zero_uninitialized_memory`.
        assert np.array_equal(out_np[~active_mask], np.zeros_like(out_np[~active_mask]))


def test_jaxbench_gmm_random_bf16_matches_jaxbenchGmmElem_exact(gmm_mod):
    # Random bf16 inputs with non-divisible N (27 % 16 != 0), 4 M tiles, 4 K tiles,
    # groups starting/ending mid-tile, and an empty group.
    m, k, n = 32, 64, 27
    tm, tk, tn = 8, 16, 16
    group_sizes_np = np.asarray([5, 0, 11, 7, 9], dtype=np.int32)
    g_cur = len(group_sizes_np)

    _assert_n_tiling_bounds(n, tn)
    _assert_valid_schedule(
        gmm_mod,
        group_sizes=group_sizes_np,
        m=m,
        tm=tm,
        group_offset=0,
        g_cur=g_cur,
    )

    rng = np.random.default_rng(1150)
    lhs_np = rng.standard_normal((m, k)).astype(np.float32).astype(ml_dtypes.bfloat16)
    rhs_np = rng.standard_normal((g_cur, k, n)).astype(np.float32).astype(ml_dtypes.bfloat16)

    with tpu_interpret_mode() as params:
        out_jax = gmm_mod.gmm(
            jnp.asarray(lhs_np, dtype=jnp.bfloat16),
            jnp.asarray(rhs_np, dtype=jnp.bfloat16),
            jnp.asarray(group_sizes_np, dtype=jnp.int32),
            preferred_element_type=jnp.bfloat16,
            tiling=(tm, tk, tn),
            interpret=params,
        )

    out_np = np.asarray(out_jax)
    assert out_np.shape == (m, n)
    assert out_np.dtype == ml_dtypes.bfloat16

    ref_f64, active_mask = _gmm_exact_ref(lhs_np, rhs_np, group_sizes_np, group_offset=0)
    assert np.all(active_mask)
    # fp32 accumulation over K=64 bf16 products, rounded once to bf16 (1 ULP = 2^-7 = 7.8125e-3).
    np.testing.assert_allclose(out_np.astype(np.float32), ref_f64, rtol=1e-2, atol=1e-3)


def test_jaxbench_gmm_sum_group_sizes_less_than_m(gmm_mod):
    # Documents behaviour when `sum(group_sizes) < m` (with no theorem claimed for rows
    # >= sum(group_sizes)):
    # - `make_group_metadata` still satisfies `ValidSchedule` on the active groups;
    # - rows in `[0, sum(group_sizes))` are computed accurately (matching `jaxbenchGmmElem_exact`);
    # - on the tail of a visited M tile (rows 10..15 of tile 1), `mask` is False so `_store_accum`
    #   keeps whatever the output VMEM slot held: in TPU interpret mode the single VMEM slot is
    #   reused across M tiles without re-poisoning (`PAL-OUT-NO-LOAD`), leaking stale rows `2..7`
    #   from M tile 0 into rows `10..15` (whereas on tile 0 with no prior tile it leaks NaN);
    # - trailing unvisited M tiles (rows 16..23) are never written; because
    #   `num_current_groups == num_total_groups`, `_zero_uninitialized_memory` does not run, so
    #   they remain uninitialized (NaN under `uninitialized_memory="nan"`).
    m, k, n = 24, 16, 13
    tm, tk, tn = 8, 8, 8
    group_sizes_np = np.asarray([3, 7], dtype=np.int32)  # sum = 10 < 24
    g_cur = len(group_sizes_np)

    _assert_n_tiling_bounds(n, tn)
    _assert_valid_schedule(
        gmm_mod,
        group_sizes=group_sizes_np,
        m=m,
        tm=tm,
        group_offset=0,
        g_cur=g_cur,
    )

    rng = np.random.default_rng(1199)
    lhs_f32 = np.zeros((m, k), dtype=np.float32)
    rhs_f32 = np.zeros((g_cur, k, n), dtype=np.float32)
    for row in range(m):
        cols = rng.choice(k, size=6, replace=False)
        lhs_f32[row, cols] = rng.choice([-2.0, -1.0, 1.0, 2.0], size=6)
    for g in range(g_cur):
        for col in range(n):
            rows = rng.choice(k, size=6, replace=False)
            rhs_f32[g, rows, col] = rng.choice([-2.0, -1.0, 1.0, 2.0], size=6)

    with tpu_interpret_mode(uninitialized_memory="nan") as params:
        out_jax = gmm_mod.gmm(
            jnp.asarray(lhs_f32, dtype=jnp.float32),
            jnp.asarray(rhs_f32, dtype=jnp.float32),
            jnp.asarray(group_sizes_np, dtype=jnp.int32),
            preferred_element_type=jnp.float32,
            tiling=(tm, tk, tn),
            interpret=params,
        )

    out_np = np.asarray(out_jax)
    assert out_np.shape == (m, n)
    assert out_np.dtype == np.float32

    ref_f64, active_mask = _gmm_exact_ref(lhs_f32, rhs_f32, group_sizes_np, group_offset=0)
    assert np.array_equal(active_mask, np.arange(m) < 10)
    # Active rows [0, 10) are computed exactly.
    assert np.array_equal(out_np[:10], ref_f64[:10].astype(np.float32))
    # Unclaimed tail [10, 16) of visited M tile 1 inherits stale VMEM from M tile 0 (rows 2..7)
    # under TPU interpret mode's single-slot VMEM reuse.
    assert np.array_equal(out_np[10:16], out_np[2:8])
    # Unvisited M tile 2 (rows [16, 24)) is never written and stays uninitialized (NaN).
    assert np.all(np.isnan(out_np[16:]))

    # Also check when the only visited tile is M tile 0 (sum = 3 < tm = 8): there is no prior
    # tile in VMEM, so both the unclaimed tail [3, 8) and unvisited tiles [8, 24) are NaN.
    single_group_sizes = np.asarray([3, 0], dtype=np.int32)
    _assert_valid_schedule(
        gmm_mod,
        group_sizes=single_group_sizes,
        m=m,
        tm=tm,
        group_offset=0,
        g_cur=g_cur,
    )
    with tpu_interpret_mode(uninitialized_memory="nan") as params:
        out_single = np.asarray(
            gmm_mod.gmm(
                jnp.asarray(lhs_f32, dtype=jnp.float32),
                jnp.asarray(rhs_f32, dtype=jnp.float32),
                jnp.asarray(single_group_sizes, dtype=jnp.int32),
                preferred_element_type=jnp.float32,
                tiling=(tm, tk, tn),
                interpret=params,
            )
        )
    ref_single, _ = _gmm_exact_ref(lhs_f32, rhs_f32, single_group_sizes, group_offset=0)
    assert np.array_equal(out_single[:3], ref_single[:3].astype(np.float32))
    assert np.all(np.isnan(out_single[3:]))
