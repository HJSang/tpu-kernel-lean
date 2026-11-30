import TpuKernelLean.Pallas.ReductionKernel

/-!
Verification of the JAXBench Megablox grouped matmul (`gmm`) Pallas kernel
(`AI-Hypercomputer/accelerator-agents`, `JAXBench/benchmark/level1/11p_Megablox_GMM/optimized.py`,
`gmm` at lines 320-567, nested `kernel` at lines 399-480, index maps at lines 482-505,
`pallas_call` at lines 507-551, and `_get_store_mask` at lines 275-289).

Modelled scope: `existing_out is None`, `transpose_rhs = False`, and `k_rem == 0` (the path run
by the benchmark `workload`, `optimized.py:846-847`).

Each active group `g` (`groupOffset ≤ g < groupOffset + gCur`) owns rows
`[go g, go (g + 1))` of `lhs [tilesM * tm, tilesK * tk]` and multiplies them by slice
`g - groupOffset` of `rhs [gCur, tilesK * tk, N]`, storing into `out [tilesM * tm, N]`. Here `N`
need not be a multiple of `tn` (`_calculate_irregular_num_tiles`, `optimized.py:75-79,386`): the
last N tile's `rhs` and `out` blocks overrun the column edge `N`, reading unspecified padding on
input (`PAL-EDGE-READ`) and discarding out-of-bounds elements on write-back (`PAL-EDGE-WRITE`).

The grid is `(tilesN, V, tilesK)` with `dimension_semantics = ("parallel", "arbitrary",
"arbitrary")` (`optimized.py:543,547-548`), where `V` models the dynamic grid dimension
`num_active_tiles` for one call. Scalar prefetch passes two Python arguments — the 3-tuple
`group_metadata = (group_offsets, group_ids, m_tile_ids)` and `group_offset [1]`
(`num_scalar_prefetch = 2`, `optimized.py:536,554-555`) — which Pallas flattens into four int32
SMEM buffers in that order (`jax/_src/pallas/core.py:1438-1454`). Consecutive visits to the same M
tile keep the output VMEM block (`PAL-OUT-PERSIST`); at the final K tile each visit merges its own
rows into the output block with `select(mask, acc, out.astype(f32)).astype(out_dtype)`.

The host-side schedule builder `make_group_metadata` (`optimized.py:85-261`) is not modelled; the
first `V` entries of the scalar-prefetch tables are constrained by `ValidSchedule` instead. No
claim is made for rows belonging to no active group (for example when `sum(group_sizes) < m` or
for rows owned by another shard before `_zero_uninitialized_memory` runs outside the call).

- `jaxbenchGmm_correct`: under `Requires`, the call is defined; for every active group `g`, every
  row `r` with `go g ≤ r < go (g + 1)` and every column `c < N`, output element `(r, c)` is
  `jaxbenchGmmElem` (cast of the in-order fp32 accumulation starting with `add 0 ...` over K tiles
  of the `tk`-wide dot products of row `r` of `lhs` and column `c` of `rhs[g - groupOffset]`); and
  nothing outside the output buffer changes.
- `jaxbenchGmmElem_exact`: with exact arithmetic (`GmmOps.exact`), the element equals
  `∑ k ∈ Finset.range (tilesK * tk), lhs[r, k] * rhs[g - groupOffset, k, c]`.
- `jaxbenchGmm_elem_independent`: at one compiled shape `d`, output element `(r, c)` depends only
  on row `r` of `lhs` and column `c` of `rhs[g - groupOffset]` (bit for bit under `GmmOps`,
  independent of other rows, columns, groups, visit schedules, and junk).
-/

namespace TpuKernelLean.Examples.JaxbenchGmm

open TpuKernelLean.Pallas

/-- Opaque TPU float operations of `gmm`'s `kernel` (`optimized.py:399-480`).

Hardware assumptions for the bit-for-bit theorems (`jaxbenchGmm_correct`,
`jaxbenchGmm_elem_independent`):
- Each op (`dot`, `add`, `cast`, `up`) is a deterministic function of its arguments, lowered
  identically at every element of the tile and at every grid step.
- For a fixed compiled tile shape `(tm, tn, tk)`, `dot tm tn tk` (one output element of
  `lax.dot_general(loaded_lhs.astype(input_dtype), loaded_rhs.astype(input_dtype),
  preferred_element_type=jnp.float32, dimension_numbers=(((1,), (0,)), ((), ())))`,
  `optimized.py:466-471`) depends only on its length-`tk` row of the `lhs` tile and length-`tk`
  column of the `rhs` tile, not on other rows/columns (including out-of-bounds edge-block padding
  columns `≥ N` on the last N tile). Nothing is assumed across different `(tm, tn, tk)`.
- `cast_up_cast`: reading back an already-stored output element (`out[...].astype(jnp.float32)`,
  `optimized.py:448`) and casting it back to `preferred_element_type` (`optimized.py:449`) does not
  change it. Every row written by an earlier visit to an M tile passes through this round trip on
  each subsequent visit to the same M tile (there is no whole-tile fast path). It holds for
  `bfloat16 → float32 → bfloat16` (exact widening) and trivially for `float32`. -/
structure GmmOps where
  /-- One output element of the `tk`-wide `dot_general` (including input casts to `input_dtype`)
  at compiled tile shape `(tm, tn, tk)` (`optimized.py:466-471`). -/
  dot : (tm tn tk : ℕ) → (Fin tk → ℝ) → (Fin tk → ℝ) → ℝ
  /-- fp32 `acc_scratch + partial` (`optimized.py:466`). -/
  add : ℝ → ℝ → ℝ
  /-- Cast of the fp32 `select` result to `preferred_element_type` (`optimized.py:449`). -/
  cast : ℝ → ℝ
  /-- Cast of the previous output VMEM block to `float32` (`optimized.py:448`). -/
  up : ℝ → ℝ
  /-- Round-tripping an output element through `float32` and back leaves it unchanged. -/
  cast_up_cast : ∀ x, cast (up (cast x)) = cast x

noncomputable section

/-- Exact real arithmetic, for functional correctness. -/
def GmmOps.exact : GmmOps where
  dot := fun _ _ _ a b => ∑ u, a u * b u
  add := (· + ·)
  cast := id
  up := id
  cast_up_cast := fun _ => rfl

/-! ### Element spec -/

section Elem

variable (ops : GmmOps) (tilesK tm tn tk : ℕ)

/-- Partial product of K tile `t` for one output element: the `tk`-wide dot product of columns
`t * tk ..< (t + 1) * tk` of `lhsRow` and `rhsCol`. -/
def dotTile (t : ℕ) (lhsRow rhsCol : ℕ → ℝ) : ℝ :=
  ops.dot tm tn tk (fun u => lhsRow (t * tk + u.val)) (fun u => rhsCol (t * tk + u.val))

/-- Accumulator after the first `n` K tiles: in-order accumulation starting from `0`, so step `0`
evaluates `ops.add 0 (dotTile ... 0 ...)` (`optimized.py:414-416,466-471`). -/
def accFold (lhsRow rhsCol : ℕ → ℝ) (n : ℕ) : ℝ :=
  (List.range n).foldl (fun acc t => ops.add acc (dotTile ops tm tn tk t lhsRow rhsCol)) 0

/-- Output element contract for an active group's row: `cast` of the accumulator after all
`tilesK` K tiles (`optimized.py:446-449`). -/
def jaxbenchGmmElem (lhsRow rhsCol : ℕ → ℝ) : ℝ :=
  ops.cast (accFold ops tm tn tk lhsRow rhsCol tilesK)

end Elem

private theorem accFold_exact (tm tn tk : ℕ) (lhsRow rhsCol : ℕ → ℝ) (n : ℕ) :
    accFold GmmOps.exact tm tn tk lhsRow rhsCol n =
      ∑ k ∈ Finset.range (n * tk), lhsRow k * rhsCol k := by
  induction n with
  | zero => simp [accFold]
  | succ n ih =>
    have hdot : dotTile GmmOps.exact tm tn tk n lhsRow rhsCol =
        ∑ x ∈ Finset.range tk, lhsRow (n * tk + x) * rhsCol (n * tk + x) :=
      Fin.sum_univ_eq_sum_range (fun u => lhsRow (n * tk + u) * rhsCol (n * tk + u)) tk
    unfold accFold at ih ⊢
    rw [List.range_succ, List.foldl_append, ih, List.foldl_cons, List.foldl_nil,
      show GmmOps.exact.add = (· + ·) from rfl, hdot, Nat.succ_mul, Finset.sum_range_add]

/-- With exact arithmetic, `jaxbenchGmmElem` is the dot product of `lhsRow` and `rhsCol` over all
`tilesK * tk` contraction elements. -/
theorem jaxbenchGmmElem_exact (tilesK tm tn tk : ℕ) (lhsRow rhsCol : ℕ → ℝ) :
    jaxbenchGmmElem GmmOps.exact tilesK tm tn tk lhsRow rhsCol =
      ∑ k ∈ Finset.range (tilesK * tk), lhsRow k * rhsCol k :=
  accFold_exact tm tn tk lhsRow rhsCol tilesK

/-! ### The visit schedule -/

/-- Weakest schedule predicate on the first `V` entries of the scalar-prefetch tables under which
`jaxbenchGmm_correct` holds. `go` is `group_offsets`, `gid` is `group_ids`, `mt` is `m_tile_ids`,
for active shard `[groupOffset, groupOffset + gCur)`, `tilesM` M tiles of `tm` rows, and `V`
active visits.

`make_group_metadata` (`optimized.py:85-261`) is not modelled. Each field records the Python lines
that establish it on well-formed inputs and the cases where `make_group_metadata` does not
guarantee it. -/
structure ValidSchedule (go gid mt : ℕ → ℕ) (groupOffset gCur tilesM tm V : ℕ) : Prop where
  /-- At least one active visit (`num_active_tiles > 0`, `optimized.py:260,543`), required by
  `PAL-GRID-EMPTY`. Not guaranteed by `make_group_metadata` when every active group in the shard is
  empty (`num_active_tiles == 0`). -/
  v_pos : 0 < V
  /-- `group_offsets` is non-decreasing across `[groupOffset, groupOffset + gCur]`
  (`optimized.py:132-133`, `cumsum` of non-negative `group_sizes`; not guaranteed if `group_sizes`
  has negative entries or overflows int32). -/
  go_mono : ∀ j, j ≤ groupOffset + gCur → ∀ i, groupOffset ≤ i → i ≤ j → go i ≤ go j
  /-- Every active visit names a group at or above `groupOffset` (`optimized.py:193-197,250-260`;
  not guaranteed if `sum(group_sizes) > m` or `group_sizes` has negative entries). -/
  gid_ge : ∀ v < V, groupOffset ≤ gid v
  /-- Every active visit names a group strictly below `groupOffset + gCur`
  (`optimized.py:193-197,250-260`; not guaranteed if `sum(group_sizes) > m`, `group_sizes` has
  negative entries, or `groupOffset + gCur > G_total`). -/
  gid_lt : ∀ v < V, gid v < groupOffset + gCur
  /-- Every active visit names an in-bounds M tile `< tilesM` (`optimized.py:238-242`; not
  guaranteed if `V > tilesM + G_total - 1`, which can happen when `sum(group_sizes) > m`). -/
  mt_lt : ∀ v < V, mt v < tilesM
  /-- M tile ids are non-decreasing over the `V` active visits, so visits to one M tile are
  consecutive (`optimized.py:238-242,250-252`; not guaranteed if `jnp.roll` wraps around when
  `sum(group_sizes) > m`). -/
  mt_mono : ∀ v < V, ∀ u ≤ v, mt u ≤ mt v
  /-- Every row `r` of every active group `g` (`go g ≤ r < go (g + 1)`) is covered by a visit of
  group `g` to M tile `r / tm` (`optimized.py:146-197,218-261`; not guaranteed if
  `sum(group_sizes) > m` or `group_sizes` has negative entries). Note that together with `mt_lt`
  this also implies every active row satisfies `r < tilesM * tm`. -/
  covered : ∀ g, groupOffset ≤ g → g < groupOffset + gCur →
    ∀ r, go g ≤ r → r < go (g + 1) →
      ∃ v < V, gid v = g ∧ mt v = r / tm

/-- Within the active shard, a row belongs to at most one group. -/
private theorem owner_unique {go gid mt : ℕ → ℕ} {groupOffset gCur tilesM tm V : ℕ}
    (hs : ValidSchedule go gid mt groupOffset gCur tilesM tm V) {g₁ g₂ r : ℕ}
    (h₁lo : groupOffset ≤ g₁) (h₁hi : g₁ < groupOffset + gCur)
    (h₂lo : groupOffset ≤ g₂) (h₂hi : g₂ < groupOffset + gCur)
    (o₁ : go g₁ ≤ r ∧ r < go (g₁ + 1)) (o₂ : go g₂ ≤ r ∧ r < go (g₂ + 1)) : g₁ = g₂ := by
  by_contra hne
  rcases Nat.lt_or_gt_of_ne hne with h | h
  · have := hs.go_mono g₂ (by omega) (g₁ + 1) (by omega) (by omega)
    omega
  · have := hs.go_mono g₁ (by omega) (g₂ + 1) (by omega) (by omega)
    omega

/-! ### The `pallas_call` -/

/-- Shape parameters of one `gmm` call (`optimized.py:365-397,532-551`). `V` models the dynamic
grid dimension `num_active_tiles` for that call; `N` need not be a multiple of `tn`. -/
structure Dims where
  /-- Number of groups in the local `rhs` shard (`num_current_groups = rhs.shape[0]`,
  `optimized.py:365`). -/
  gCur : ℕ
  /-- Number of N tiles (`tiles_n = ceil(N / tn)`, `optimized.py:386`). -/
  tilesN : ℕ
  /-- Number of M tiles (`tiles_m = m // tm`, `optimized.py:192`). -/
  tilesM : ℕ
  /-- Number of active visits (`num_active_tiles`, dynamic grid dim 1, `optimized.py:390,543`). -/
  V : ℕ
  /-- Number of K tiles (`tiles_k = k // tk` with `k_rem == 0`, `optimized.py:385`). -/
  tilesK : ℕ
  /-- Number of output / `rhs` columns (`n = rhs.shape[2]`, need not divide `tn`,
  `optimized.py:372`). -/
  N : ℕ
  /-- Rows per M tile (`tm`, `optimized.py:384`). -/
  tm : ℕ
  /-- Contraction width per K tile (`tk`, `optimized.py:384`). -/
  tk : ℕ
  /-- Columns per N tile (`tn`, `optimized.py:384`). -/
  tn : ℕ

/-- HBM buffers of the flattened `pallas_call` arguments (`optimized.py:536,553-559`) and output
(`optimized.py:534`), on the `existing_out is None` path.

`num_scalar_prefetch = 2` passes `(group_metadata, group_offset)` where `group_metadata` is the
3-tuple `(group_offsets, group_ids, m_tile_ids)` (`optimized.py:261`); Pallas flattens these into
4 leading int32 SMEM buffers (`jax/_src/pallas/core.py:1438-1454`). -/
structure Bufs where
  /-- `group_offsets [G_total + 1]` int32 (scalar prefetch 0, `optimized.py:133,554`). -/
  goBuf : BufId
  /-- `group_ids [tiles_m + G_total - 1]` int32 (scalar prefetch 1, `optimized.py:193,554`). -/
  gidBuf : BufId
  /-- `m_tile_ids [tiles_m + G_total - 1]` int32 (scalar prefetch 2, `optimized.py:238,554`). -/
  mtBuf : BufId
  /-- `group_offset [1]` int32 (scalar prefetch 3, `optimized.py:358,364,555`). -/
  groupOffsetBuf : BufId
  /-- `lhs [tilesM * tm, tilesK * tk]` (`optimized.py:334,556`). -/
  lhsBuf : BufId
  /-- `rhs [gCur, tilesK * tk, N]` (`optimized.py:335,557`). -/
  rhsBuf : BufId
  /-- `out [tilesM * tm, N]` (`optimized.py:534`). -/
  outBuf : BufId

/-- Scalar-prefetch table: `Nat.pair 0 i` is `group_offsets[i]`, `Nat.pair 1 v` is `group_ids[v]`,
`Nat.pair 2 v` is `m_tile_ids[v]`, and `Nat.pair 3 0` is `group_offset[0]`. Any entry failing
checked int32 decoding maps to `-1`. -/
def scalarTable : List (ℕ → Option ℤ) → ℕ → ℤ := fun bufs key =>
  ((bufs.getD (Nat.unpair key).1 fun _ => none) (Nat.unpair key).2).getD (-1)

/-- `lhs_block_spec` (`optimized.py:482-486,515`): `pl.BlockSpec((tm, tk), lhs_transform_indices)`
returning `(m_tile_ids[grid_id], k_i)` for grid point `[n_i, grid_id, k_i]`. -/
def lhsSpec (d : Dims) : BlockSpec :=
  { blockShape := [d.tm, d.tk]
    indexMap := fun g sc => [sc (Nat.pair 2 (g.getD 1 0)), ((g.getD 2 0 : ℕ) : ℤ)] }

/-- `rhs_block_spec` (`optimized.py:488-499,519`, `transpose_rhs = False`):
`pl.BlockSpec((None, tk, tn), rhs_transform_indices)` returning
`(group_ids[grid_id] - group_offset[0], k_i, n_i)`. The `None` dimension is modelled as size `1`.
Subtraction is on `ℤ`, so a negative shard index is rejected by `WellDefined.blocks_ok`. -/
def rhsSpec (d : Dims) : BlockSpec :=
  { blockShape := [1, d.tk, d.tn]
    indexMap := fun g sc =>
      [sc (Nat.pair 1 (g.getD 1 0)) - sc (Nat.pair 3 0), ((g.getD 2 0 : ℕ) : ℤ),
        ((g.getD 0 0 : ℕ) : ℤ)] }

/-- `out_block_spec` (`optimized.py:501-507`): `pl.BlockSpec((tm, tn), out_transform_indices)`
returning `(m_tile_ids[grid_id], n_i)`. -/
def outSpec (d : Dims) : BlockSpec :=
  { blockShape := [d.tm, d.tn]
    indexMap := fun g sc => [sc (Nat.pair 2 (g.getD 1 0)), ((g.getD 0 0 : ℕ) : ℤ)] }

/-- Output array descriptor `[tilesM * tm, N]` (`optimized.py:534`). -/
def outArr (d : Dims) (bf : Bufs) : ArrayDesc :=
  ⟨bf.outBuf, [d.tilesM * d.tm, d.N]⟩

/-- Output array paired with its block spec. -/
def outPair (d : Dims) (bf : Bufs) : ArrayDesc × BlockSpec :=
  (outArr d bf, outSpec d)

/-- The `pallas_call` of `gmm` (`optimized.py:532-551`) on the `existing_out is None`,
`transpose_rhs = False`, `k_rem == 0` path: grid `(tilesN, V, tilesK)`, four flattened
scalar-prefetch buffers, `lhs` and `rhs` inputs, one output, one `(tm, tn)` fp32 scratch
accumulator, no aliases, and `dimension_semantics = ("parallel", "arbitrary", "arbitrary")`. -/
def gridSpec (d : Dims) (bf : Bufs) : GridSpec :=
  { grid := [d.tilesN, d.V, d.tilesK]
    scalarPrefetchBufs := [bf.goBuf, bf.gidBuf, bf.mtBuf, bf.groupOffsetBuf]
    scalarPrefetchFn := scalarTable
    inSpecs := [(⟨bf.lhsBuf, [d.tilesM * d.tm, d.tilesK * d.tk]⟩, lhsSpec d),
      (⟨bf.rhsBuf, [d.gCur, d.tilesK * d.tk, d.N]⟩, rhsSpec d)]
    outSpecs := [outPair d bf]
    scratch := [[d.tm, d.tn]]
    dimSemantics := [.parallel, .arbitrary, .arbitrary] }

/-- One output element of `lax.dot_general(loaded_lhs.astype(input_dtype),
loaded_rhs.astype(input_dtype), preferred_element_type=jnp.float32,
dimension_numbers=(((1,), (0,)), ((), ())))` (`optimized.py:462-471`) at `loc = [rl, cl]`. -/
def dotElem (ops : GmmOps) (d : Dims) (ins : List (List ℕ → ℝ)) (loc : List ℕ) : ℝ :=
  ops.dot d.tm d.tn d.tk (fun u => (ins.getD 0 fun _ => 0) [loc.getD 0 0, u.val])
    (fun u => (ins.getD 1 fun _ => 0) [0, u.val, loc.getD 1 0])

/-- Scratch accumulator after grid step `g = [n_i, grid_id, k_i]` (`optimized.py:414-416,464-471`):
at `k_i == 0` zero `acc_scratch`, then on every step add `dot_general(lhs_tile, rhs_tile)`. -/
def accNext (ops : GmmOps) (d : Dims) (g : List ℕ) (ins : List (List ℕ → ℝ))
    (accPrev : List ℕ → ℝ) : List ℕ → ℝ := fun loc =>
  ops.add (if g.getD 2 0 = 0 then 0 else accPrev loc) (dotElem ops d ins loc)

/-- Output block after grid step `g = [n_i, grid_id, k_i]` (`optimized.py:275-289,439-449,473-480`):
unchanged before the last K tile; at `k_i == tiles_k - 1`, `select(mask, acc,
out.astype(f32)).astype(preferred_element_type)` where `mask[rl]` tests
`group_start ≤ m_tile_ids[grid_id] * tm + rl < group_end`. -/
def outNext (ops : GmmOps) (d : Dims) (g : List ℕ) (sc : ℕ → ℤ)
    (acc outPrev : List ℕ → ℝ) : List ℕ → ℝ := fun loc =>
  let group := sc (Nat.pair 1 (g.getD 1 0))
  let groupStart := sc (Nat.pair 0 group.toNat)
  let groupEnd := sc (Nat.pair 0 (group + 1).toNat)
  let row0 := sc (Nat.pair 2 (g.getD 1 0)) * (d.tm : ℤ)
  if g.getD 2 0 = d.tilesK - 1 then
    ops.cast (if groupStart ≤ row0 + ((loc.getD 0 0 : ℕ) : ℤ) ∧
        row0 + ((loc.getD 0 0 : ℕ) : ℤ) < groupEnd then
      acc loc
    else ops.up (outPrev loc))
  else outPrev loc

/-- Nested `kernel` of `gmm` (`optimized.py:399-480`) on the `existing_out is None`,
`transpose_rhs = False`, `k_rem == 0` path. `prev` is `[out, acc_scratch]`. -/
def body (ops : GmmOps) (d : Dims) : Body := fun g sc ins prev =>
  let acc := accNext ops d g ins (prev.getD 1 fun _ => 0)
  [outNext ops d g sc acc (prev.getD 0 fun _ => 0), acc]

/-- Preconditions of `jaxbenchGmm_correct` on the initial memory `m0`: the first `d.V` entries of
the scalar-prefetch buffers decode as a `ValidSchedule` with shard start `groupOffset`, `d.N > 0`
and `d.tilesN = ⌈d.N / d.tn⌉` (stated without natural subtraction as `d.N ≤ d.tilesN * d.tn` and
`d.tilesN * d.tn < d.N + d.tn`), tile and K-grid sizes are positive, and `outBuf` is distinct from
every scalar-prefetch and input buffer. -/
structure Requires (d : Dims) (bf : Bufs) (go gid mt : ℕ → ℕ) (groupOffset : ℕ) (m0 : Mem) : Prop where
  /-- The visit tables form a valid schedule for the active shard `[groupOffset, groupOffset + gCur)`. -/
  sched : ValidSchedule go gid mt groupOffset d.gCur d.tilesM d.tm d.V
  /-- Output/RHS has at least one column (`N > 0`, required by `PAL-GRID-EMPTY`). -/
  n_pos : 0 < d.N
  /-- `N ≤ tilesN * tn` (`optimized.py:75-79,386`: `tiles_n = ceil(N / tn)` covers all `N` columns). -/
  n_le : d.N ≤ d.tilesN * d.tn
  /-- `(tilesN - 1) * tn < N` written without natural subtraction (`optimized.py:75-79,386`: the
  last N tile has at least one in-bounds column, required by `PAL-EDGE-LEGAL`). -/
  tilesN_tight : d.tilesN * d.tn < d.N + d.tn
  /-- At least one K tile (`k > 0` and `k_rem == 0`, `optimized.py:385`). -/
  tilesK_pos : 0 < d.tilesK
  /-- M tiles are non-empty (`tm > 0`). -/
  tm_pos : 0 < d.tm
  /-- K tiles are non-empty (`tk > 0`). -/
  tk_pos : 0 < d.tk
  /-- N tiles are non-empty (`tn > 0`). -/
  tn_pos : 0 < d.tn
  /-- `goBuf` holds `group_offsets` as int32 on `[groupOffset, groupOffset + gCur]`. -/
  read_go : ∀ i, groupOffset ≤ i → i ≤ groupOffset + d.gCur →
    readInt32 m0 bf.goBuf i = some (go i : ℤ)
  /-- `gidBuf` holds `group_ids` as int32 for each active visit `v < V`. -/
  read_gid : ∀ v < d.V, readInt32 m0 bf.gidBuf v = some (gid v : ℤ)
  /-- `mtBuf` holds `m_tile_ids` as int32 for each active visit `v < V`. -/
  read_mt : ∀ v < d.V, readInt32 m0 bf.mtBuf v = some (mt v : ℤ)
  /-- `groupOffsetBuf[0]` holds `groupOffset` as int32. -/
  read_groupOffset : readInt32 m0 bf.groupOffsetBuf 0 = some (groupOffset : ℤ)
  /-- The output buffer is distinct from every scalar-prefetch and input buffer. -/
  out_ne : ∀ b ∈ [bf.goBuf, bf.gidBuf, bf.mtBuf, bf.groupOffsetBuf, bf.lhsBuf, bf.rhsBuf],
    bf.outBuf ≠ b

/-! ### Helpers -/

private theorem tile_lt {g t i l : ℕ} (hi : i < g) (hl : l < t) : i * t + l < g * t := by
  have h := Nat.mul_le_mul_right t hi
  rw [Nat.succ_mul] at h
  omega

private theorem mul_tile_lt {g t i : ℕ} (hi : i < g) (ht : 0 < t) : i * t < g * t := by
  have h := Nat.mul_le_mul_right t hi
  rw [Nat.succ_mul] at h
  omega

private theorem blockOk_nil : blockOk [] [] [] = true := by simp [blockOk]

private theorem blockOk_cons {d b i : ℕ} {ds bl : List ℕ} {is : List ℤ} (hb : 0 < b)
    (h : i * b < d) (hrest : blockOk ds bl is = true) :
    blockOk (d :: ds) (b :: bl) ((i : ℤ) :: is) = true := by
  have h' : (i : ℤ) * b < d := by exact_mod_cast h
  simp [blockOk, hb, h', hrest]

private theorem inBounds_nil : inBounds [] [] = true := by simp [inBounds]

private theorem inBounds_cons {d x : ℕ} {ds xs : List ℕ} (h : x < d)
    (hrest : inBounds ds xs = true) : inBounds (d :: ds) (x :: xs) = true := by
  simp [inBounds, h, hrest]

private theorem loadIns_read (gs : GridSpec) (junk : ℕ → ℝ) (m0 : Mem) (g : List ℕ) (i : ℕ)
    (arr : ArrayDesc) (spec : BlockSpec) (hp : gs.inSpecs[i]? = some (arr, spec))
    (idx loc : List ℕ) (hidx : spec.blockIdx g (gs.scalarPrefetch m0) = idx)
    (hloc : inBounds spec.blockShape loc = true)
    (hgc : inBounds arr.shape (globalCoord spec.blockShape idx loc) = true) :
    (loadIns gs junk m0 g).getD i (fun _ => 0) loc =
      m0.read arr.buf (flatCoord arr.shape (globalCoord spec.blockShape idx loc)) := by
  subst hidx
  rw [loadIns_getD gs junk m0 g i (arr, spec) hp]
  exact loadBlock_eq_of_inBounds _ _ _ _ _ _ hloc hgc

private theorem div_tile {i t l : ℕ} (hl : l < t) : (i * t + l) / t = i := by
  rw [Nat.mul_comm, Nat.mul_add_div (by omega), Nat.div_eq_of_lt hl, Nat.add_zero]

private theorem tile_key_inj {t i i' a a' : ℕ} (ha : a < t) (ha' : a' < t)
    (h : i * t + a = i' * t + a') : i = i' ∧ a = a' := by
  have h1 := div_tile (i := i) ha
  have h2 := div_tile (i := i') ha'
  rw [h, h2] at h1
  subst h1
  exact ⟨rfl, by omega⟩

private theorem mem_grid3 {a b c : ℕ} {g : List ℕ} :
    g ∈ gridPoints [a, b, c] ↔ ∃ i j k, g = [i, j, k] ∧ i < a ∧ j < b ∧ k < c := by
  rw [mem_gridPoints]
  rcases g with _ | ⟨i, _ | ⟨j, _ | ⟨k, _ | ⟨u, g⟩⟩⟩⟩ <;> simp [inBounds]

private theorem gridPoints_three (a b c : ℕ) :
    gridPoints [a, b, c] =
      (List.range a).flatMap fun i => (List.range b).flatMap fun j =>
        (List.range c).map fun k => [i, j, k] := by
  have h1 := gridPoints_append_singleton [a, b] c
  have h2 := gridPoints_append_singleton [a] b
  simp only [List.cons_append, List.nil_append] at h1 h2
  rw [h1, h2, gridPoints_one]
  simp only [List.flatMap_map, List.flatMap_assoc, List.cons_append, List.nil_append]

private theorem pairwise_grid3 {a b c : ℕ} {R : List ℕ → List ℕ → Prop}
    (h : ∀ i j k i' j' k', i < a → j < b → k < c → i' < a → j' < b → k' < c →
      (i < i' ∨ (i = i' ∧ (j < j' ∨ (j = j' ∧ k < k')))) → R [i, j, k] [i', j', k']) :
    (gridPoints [a, b, c]).Pairwise R := by
  rw [gridPoints_three, List.pairwise_flatMap]
  refine ⟨fun i hi => ?_, ?_⟩
  · rw [List.mem_range] at hi
    rw [List.pairwise_flatMap]
    refine ⟨fun j hj => ?_, ?_⟩
    · rw [List.mem_range] at hj
      rw [List.pairwise_map]
      refine (List.pairwise_lt_range (n := c)).imp_of_mem ?_
      intro k k' hk hk' hlt
      rw [List.mem_range] at hk hk'
      exact h i j k i j k' hi hj hk hi hj hk' (Or.inr ⟨rfl, Or.inr ⟨rfl, hlt⟩⟩)
    · refine (List.pairwise_lt_range (n := b)).imp_of_mem ?_
      intro j j' hj hj' hlt x hx y hy
      rw [List.mem_range] at hj hj'
      simp only [List.mem_map, List.mem_range] at hx hy
      obtain ⟨k, hk, rfl⟩ := hx
      obtain ⟨k', hk', rfl⟩ := hy
      exact h i j k i j' k' hi hj hk hi hj' hk' (Or.inr ⟨rfl, Or.inl hlt⟩)
  · refine (List.pairwise_lt_range (n := a)).imp_of_mem ?_
    intro i i' hi hi' hlt x hx y hy
    rw [List.mem_range] at hi hi'
    simp only [List.mem_flatMap, List.mem_map, List.mem_range] at hx hy
    obtain ⟨j, hj, k, hk, rfl⟩ := hx
    obtain ⟨j', hj', k', hk', rfl⟩ := hy
    exact h i j k i' j' k' hi hj hk hi' hj' hk' (Or.inl hlt)

private theorem not_mem_dropWhile_of_sorted {α : Type*} [DecidableEq α] (key : α → ℕ) (x : α) :
    ∀ (xs : List α), (∀ y ∈ xs, key x ≤ key y) → (∀ y ∈ xs, key y = key x → y = x) →
      xs.Pairwise (fun a b => key a ≤ key b) → x ∉ xs.dropWhile fun y => decide (y = x)
  | [], _, _, _ => by simp
  | y :: ys, hle, hinj, hsort => by
    rw [List.pairwise_cons] at hsort
    by_cases hy : y = x
    · rw [List.dropWhile_cons_of_pos (by simpa using hy)]
      exact not_mem_dropWhile_of_sorted key x ys (fun z hz => hle z (List.mem_cons_of_mem _ hz))
        (fun z hz => hinj z (List.mem_cons_of_mem _ hz)) hsort.2
    · rw [List.dropWhile_cons_of_neg (by simpa using hy)]
      intro hmem
      rcases List.mem_cons.mp hmem with h | h
      · exact hy h.symm
      · exact hy (hinj y (by simp) (Nat.le_antisymm (hsort.1 x h) (hle y (by simp))))

private theorem noRevisit_of_sorted {α : Type*} [DecidableEq α] (key : α → ℕ) :
    ∀ (l : List α), (∀ a ∈ l, ∀ b ∈ l, key a = key b → a = b) →
      l.Pairwise (fun a b => key a ≤ key b) → noRevisit l = true
  | [], _, _ => rfl
  | x :: xs, hinj, hsort => by
    rw [List.pairwise_cons] at hsort
    simp only [noRevisit, Bool.and_eq_true, decide_eq_true_eq]
    exact ⟨not_mem_dropWhile_of_sorted key x xs hsort.1
        (fun y hy h => hinj y (List.mem_cons_of_mem _ hy) x (by simp) h) hsort.2,
      noRevisit_of_sorted key xs
        (fun a ha b hb => hinj a (List.mem_cons_of_mem _ ha) b (List.mem_cons_of_mem _ hb))
        hsort.2⟩

/-- Row `r` of `lhs [tilesM * tm, tilesK * tk]`. -/
private def rowLhs (d : Dims) (bf : Bufs) (m0 : Mem) (r : ℕ) : ℕ → ℝ := fun k =>
  m0.read bf.lhsBuf (r * (d.tilesK * d.tk) + k)

/-- Column `c` of `rhs[w]` (`rhs [gCur, tilesK * tk, N]`). -/
private def colRhs (d : Dims) (bf : Bufs) (m0 : Mem) (w c : ℕ) : ℕ → ℝ := fun k =>
  m0.read bf.rhsBuf (w * (d.tilesK * d.tk * d.N) + (k * d.N + c))

/-- Specified output element `(r, c)` when row `r` belongs to active group `g`. -/
private def rowVal (ops : GmmOps) (d : Dims) (bf : Bufs) (groupOffset : ℕ) (m0 : Mem)
    (g r c : ℕ) : ℝ :=
  jaxbenchGmmElem ops d.tilesK d.tm d.tn d.tk (rowLhs d bf m0 r)
    (colRhs d bf m0 (g - groupOffset) c)

private theorem rowVal_fix (ops : GmmOps) (d : Dims) (bf : Bufs) (groupOffset : ℕ) (m0 : Mem)
    (g r c : ℕ) :
    ops.cast (ops.up (rowVal ops d bf groupOffset m0 g r c)) =
      rowVal ops d bf groupOffset m0 g r c :=
  ops.cast_up_cast _

/-! ### The run is well defined -/

section Proof

variable {d : Dims} {bf : Bufs} {go gid mt : ℕ → ℕ} {groupOffset : ℕ} {m0 : Mem}

private theorem tilesN_pos (hr : Requires d bf go gid mt groupOffset m0) : 0 < d.tilesN := by
  by_contra h
  have h0 : d.tilesN = 0 := by omega
  have hle := hr.n_le
  rw [h0, zero_mul] at hle
  have := hr.n_pos
  omega

private theorem mul_tn_lt_N (hr : Requires d bf go gid mt groupOffset m0) {ni : ℕ}
    (hni : ni < d.tilesN) : ni * d.tn < d.N := by
  have hle : (ni + 1) * d.tn ≤ d.tilesN * d.tn := Nat.mul_le_mul_right d.tn hni
  rw [Nat.succ_mul] at hle
  have htight := hr.tilesN_tight
  omega

private theorem sc_go (hr : Requires d bf go gid mt groupOffset m0) {i : ℕ}
    (hlo : groupOffset ≤ i) (hhi : i ≤ groupOffset + d.gCur) :
    (GridSpec.scalarPrefetch (gridSpec d bf) m0) (Nat.pair 0 i) = (go i : ℤ) := by
  simp [GridSpec.scalarPrefetch, gridSpec, scalarTable, hr.read_go i hlo hhi]

private theorem sc_gid (hr : Requires d bf go gid mt groupOffset m0) {v : ℕ} (hv : v < d.V) :
    (GridSpec.scalarPrefetch (gridSpec d bf) m0) (Nat.pair 1 v) = (gid v : ℤ) := by
  simp [GridSpec.scalarPrefetch, gridSpec, scalarTable, hr.read_gid v hv]

private theorem sc_mt (hr : Requires d bf go gid mt groupOffset m0) {v : ℕ} (hv : v < d.V) :
    (GridSpec.scalarPrefetch (gridSpec d bf) m0) (Nat.pair 2 v) = (mt v : ℤ) := by
  simp [GridSpec.scalarPrefetch, gridSpec, scalarTable, hr.read_mt v hv]

private theorem sc_groupOffset (hr : Requires d bf go gid mt groupOffset m0) :
    (GridSpec.scalarPrefetch (gridSpec d bf) m0) (Nat.pair 3 0) = (groupOffset : ℤ) := by
  simp [GridSpec.scalarPrefetch, gridSpec, scalarTable, hr.read_groupOffset]

private theorem sc_rhsGroup (hr : Requires d bf go gid mt groupOffset m0) {v : ℕ} (hv : v < d.V) :
    (GridSpec.scalarPrefetch (gridSpec d bf) m0) (Nat.pair 1 v) -
      (GridSpec.scalarPrefetch (gridSpec d bf) m0) (Nat.pair 3 0) =
      ((gid v - groupOffset : ℕ) : ℤ) := by
  have hge := hr.sched.gid_ge v hv
  rw [sc_gid hr hv, sc_groupOffset hr]
  omega

private theorem ins_ne (hr : Requires d bf go gid mt groupOffset m0) :
    ∀ p ∈ (gridSpec d bf).inSpecs, p.1.buf ≠ bf.outBuf := by
  intro p hp
  simp only [gridSpec, List.mem_cons, List.not_mem_nil, or_false] at hp
  rcases hp with rfl | rfl
  · exact (hr.out_ne bf.lhsBuf (by simp)).symm
  · exact (hr.out_ne bf.rhsBuf (by simp)).symm

private theorem blockOk_at (hr : Requires d bf go gid mt groupOffset m0) {ni v ki : ℕ}
    (hni : ni < d.tilesN) (hv : v < d.V) (hki : ki < d.tilesK) (p : ArrayDesc × BlockSpec)
    (hp : p ∈ (gridSpec d bf).inSpecs ++ (gridSpec d bf).outSpecs) :
    blockOk p.1.shape p.2.blockShape
      (p.2.indexMap [ni, v, ki] (GridSpec.scalarPrefetch (gridSpec d bf) m0)) = true := by
  have hmt := hr.sched.mt_lt v hv
  have hge := hr.sched.gid_ge v hv
  have hlt := hr.sched.gid_lt v hv
  have hnt := mul_tn_lt_N hr hni
  simp only [gridSpec, List.cons_append, List.nil_append, List.mem_cons, List.not_mem_nil,
    or_false] at hp
  rcases hp with rfl | rfl | rfl
  · show blockOk [d.tilesM * d.tm, d.tilesK * d.tk] [d.tm, d.tk]
      [(GridSpec.scalarPrefetch (gridSpec d bf) m0) (Nat.pair 2 v), ((ki : ℕ) : ℤ)] = true
    rw [sc_mt hr hv]
    exact blockOk_cons hr.tm_pos (mul_tile_lt hmt hr.tm_pos)
      (blockOk_cons hr.tk_pos (mul_tile_lt hki hr.tk_pos) blockOk_nil)
  · show blockOk [d.gCur, d.tilesK * d.tk, d.N] [1, d.tk, d.tn]
      [(GridSpec.scalarPrefetch (gridSpec d bf) m0) (Nat.pair 1 v) -
          (GridSpec.scalarPrefetch (gridSpec d bf) m0) (Nat.pair 3 0),
        ((ki : ℕ) : ℤ), ((ni : ℕ) : ℤ)] = true
    rw [sc_rhsGroup hr hv]
    exact blockOk_cons Nat.one_pos (by omega)
      (blockOk_cons hr.tk_pos (mul_tile_lt hki hr.tk_pos)
        (blockOk_cons hr.tn_pos hnt blockOk_nil))
  · show blockOk [d.tilesM * d.tm, d.N] [d.tm, d.tn]
      [(GridSpec.scalarPrefetch (gridSpec d bf) m0) (Nat.pair 2 v), ((ni : ℕ) : ℤ)] = true
    rw [sc_mt hr hv]
    exact blockOk_cons hr.tm_pos (mul_tile_lt hmt hr.tm_pos)
      (blockOk_cons hr.tn_pos hnt blockOk_nil)

/-- The output block index `(mt v, ni)` is never revisited: it is sorted by `ni * tilesM + mt v`
along the grid because `mt` is non-decreasing. -/
private theorem out_noRevisit (hr : Requires d bf go gid mt groupOffset m0) :
    noRevisit ((gridPoints [d.tilesN, d.V, d.tilesK]).map
      fun g => (outSpec d).indexMap g (GridSpec.scalarPrefetch (gridSpec d bf) m0)) = true := by
  refine noRevisit_of_sorted
    (fun z : List ℤ => (z.getD 1 0).toNat * d.tilesM + (z.getD 0 0).toNat) _ ?_ ?_
  · intro x hx y hy hxy
    simp only [List.mem_map] at hx hy
    obtain ⟨g, hg, rfl⟩ := hx
    obtain ⟨g', hg', rfl⟩ := hy
    obtain ⟨ni, v, _, rfl, _, hv, _⟩ := mem_grid3.mp hg
    obtain ⟨ni', v', _, rfl, _, hv', _⟩ := mem_grid3.mp hg'
    simp only [outSpec, List.getD_cons_zero, List.getD_cons_succ, sc_mt hr hv, sc_mt hr hv',
      Int.toNat_natCast] at hxy ⊢
    obtain ⟨h1, h2⟩ := tile_key_inj (hr.sched.mt_lt v hv) (hr.sched.mt_lt v' hv') hxy
    rw [h1, h2]
  · rw [List.pairwise_map]
    apply pairwise_grid3
    intro ni v _ ni' v' _ _ hv _ _ hv' _ hlex
    simp only [outSpec, List.getD_cons_zero, List.getD_cons_succ, sc_mt hr hv, sc_mt hr hv',
      Int.toNat_natCast]
    have hm := hr.sched.mt_lt v hv
    rcases hlex with h | ⟨rfl, h | ⟨rfl, _⟩⟩
    · have h' := Nat.mul_le_mul_right d.tilesM h
      rw [Nat.succ_mul] at h'
      omega
    · have := hr.sched.mt_mono v' hv' v (by omega)
      omega
    · exact le_rfl

/-- Under `Requires`, the call is a well-defined `pallas_call` run (including when `N` is not a
multiple of `tn` and under multi-core splits of the parallel N-tile axis). -/
theorem gridSpec_wellDefined (ops : GmmOps) (hr : Requires d bf go gid mt groupOffset m0) :
    (gridSpec d bf).WellDefined (body ops d) m0 := by
  have hpar : (gridSpec d bf).parGrid = [d.tilesN] := rfl
  constructor
  · intro x hx
    simp only [gridSpec, List.mem_cons, List.not_mem_nil, or_false] at hx
    rcases hx with rfl | rfl | rfl
    · exact tilesN_pos hr
    · exact hr.sched.v_pos
    · exact hr.tilesK_pos
  · intro p hp
    simp only [gridSpec, List.cons_append, List.nil_append, List.mem_cons, List.not_mem_nil,
      or_false] at hp
    rcases hp with rfl | rfl | rfl <;>
      simp [lhsSpec, rhsSpec, outSpec, outPair, outArr, hr.tm_pos, hr.tk_pos, hr.tn_pos]
  · intro k hk p hp
    have hmem : (gridPoints (gridSpec d bf).grid).getD k [] ∈
        gridPoints [d.tilesN, d.V, d.tilesK] := by
      rw [List.getD_eq_getElem _ _ hk]
      exact List.getElem_mem hk
    obtain ⟨ni, v, ki, hg, hni, hv, hki⟩ := mem_grid3.mp hmem
    simp only [GridSpec.idxAt, hg]
    exact blockOk_at hr hni hv hki p hp
  · intro p hp
    simp only [gridSpec, List.mem_singleton] at hp
    subst hp
    exact (congrArg noRevisit (range_map_getD (gridPoints (gridSpec d bf).grid) []
      (fun g => (outSpec d).indexMap g ((gridSpec d bf).scalarPrefetch m0)))).trans
      (out_noRevisit hr)
  · intro _ _ _ _
    rfl
  · intro s t _ _ i hi o ho hov
    simp only [gridSpec, List.mem_singleton] at ho
    subst ho
    exact ins_ne hr i hi hov.1
  · refine GridSpec.AliasesValid.of_empty rfl (by simp [gridSpec]) ?_ ?_
    · intro inp hinp outp houtp
      simp only [gridSpec, List.mem_singleton] at houtp
      subst houtp
      exact ins_ne hr inp hinp
    · intro b hb outp houtp
      simp only [gridSpec, List.mem_singleton] at houtp
      subst houtp
      refine hr.out_ne b ?_
      simp only [gridSpec, List.mem_cons, List.not_mem_nil, or_false] at hb ⊢
      tauto
  · rfl
  · rfl
  · intro pg₁ hpg₁ pg₂ hpg₂ hne ag₁ _ ag₂ _ o₁ ho₁ o₂ ho₂ hov
    simp only [gridSpec, List.mem_singleton] at ho₁ ho₂
    subst ho₁ ho₂
    rw [hpar, gridPoints_one] at hpg₁ hpg₂
    simp only [List.mem_map, List.mem_range] at hpg₁ hpg₂
    obtain ⟨n₁, _, rfl⟩ := hpg₁
    obtain ⟨n₂, _, rfl⟩ := hpg₂
    obtain ⟨_, a, ha₁, ha₂⟩ := hov
    have hbi := addrInBlock_unique ha₁ ha₂
    simp only [outPair, outSpec, BlockSpec.blockIdx, List.cons_append, List.nil_append,
      List.getD_cons_zero, List.map_cons, List.map_nil, Int.toNat_natCast, List.cons.injEq,
      and_true] at hbi
    exact hne (by rw [hbi.2])
  · intro _ _ _ _ _ _ _ _ _ i hi o ho hov
    simp only [gridSpec, List.mem_singleton] at ho
    subst ho
    exact ins_ne hr i hi hov.1
  · intro _ pg hpg ag₀ hag₀ ins outs sc₁ sc₂ houts _ _
    rw [hpar, gridPoints_one] at hpg
    simp only [List.mem_map, List.mem_range] at hpg
    obtain ⟨ni, _, rfl⟩ := hpg
    have hag := ReductionKernel.head_gridPoints_eq_replicate_zero (gridSpec d bf).arbGrid ag₀ hag₀
    subst hag
    have houts' : outs.length = 1 := houts
    obtain ⟨o0, rfl⟩ := List.length_eq_one_iff.mp houts'
    show body ops d [ni, 0, 0] _ ins (o0 :: sc₁) = body ops d [ni, 0, 0] _ ins (o0 :: sc₂)
    have hacc : accNext ops d [ni, 0, 0] ins (sc₁.getD 0 fun _ => 0) =
        accNext ops d [ni, 0, 0] ins (sc₂.getD 0 fun _ => 0) := by
      funext loc
      simp [accNext]
    simp only [body, List.getD_cons_zero, List.getD_cons_succ, hacc]

/-! ### One grid step -/

private def rawIns (d : Dims) (bf : Bufs) (sc : ℕ → ℤ) (junk : ℕ → ℝ) (m : Mem) (g : List ℕ) :
    List (List ℕ → ℝ) :=
  (gridSpec d bf).inSpecs.mapIdx fun i p =>
    loadBlock p.1 p.2.blockShape (p.2.blockIdx g sc)
      (junkAt junk (Nat.pair (flatCoord (gridSpec d bf).grid g + 1) (i + 1))) m

private theorem step_raw (ops : GmmOps) (d : Dims) (bf : Bufs) (sc : ℕ → ℤ) (junk : ℕ → ℝ)
    (m : Mem) (s0 s1 : OutSlot) (g : List ℕ) :
    ∃ P S : List ℕ → ℝ,
      stepGrid (gridSpec d bf) (body ops d) sc junk (m, [s0, s1]) g =
        (flushOne (outPair d bf) ((outSpec d).blockIdx g sc) s0 m,
          [some ((outSpec d).blockIdx g sc,
              outNext ops d g sc
                (accNext ops d g
                  (rawIns d bf sc junk (flushOne (outPair d bf) ((outSpec d).blockIdx g sc) s0 m) g)
                  S) P),
            some ([], accNext ops d g
              (rawIns d bf sc junk (flushOne (outPair d bf) ((outSpec d).blockIdx g sc) s0 m) g)
              S)]) ∧
      (∀ O0, s0 = some ((outSpec d).blockIdx g sc, O0) →
        ∀ loc, inBounds [d.tm, d.tn] loc = true → P loc = O0 loc) ∧
      (∀ i A0, s1 = some (i, A0) →
        ∀ loc, inBounds [d.tm, d.tn] loc = true → S loc = A0 loc) := by
  rcases s0 with _ | ⟨oi, ov⟩ <;> rcases s1 with _ | ⟨si, sv⟩
  · exact ⟨_, _, rfl, (fun _ h => by cases h), (fun _ _ h => by cases h)⟩
  · refine ⟨_, _, rfl, (fun _ h => by cases h), ?_⟩
    intro i A0 h loc hloc
    simp only [Option.some.injEq, Prod.mk.injEq] at h
    obtain ⟨rfl, rfl⟩ := h
    simp [flushAndPrep, gridSpec, outPair, hloc]
  · refine ⟨_, _, rfl, ?_, (fun _ _ h => by cases h)⟩
    intro O0 h loc hloc
    simp only [Option.some.injEq, Prod.mk.injEq] at h
    obtain ⟨rfl, rfl⟩ := h
    simp [flushAndPrep, gridSpec, outPair, outSpec, hloc]
  · refine ⟨_, _, rfl, ?_, ?_⟩
    · intro O0 h loc hloc
      simp only [Option.some.injEq, Prod.mk.injEq] at h
      obtain ⟨rfl, rfl⟩ := h
      simp [flushAndPrep, gridSpec, outPair, outSpec, hloc]
    · intro i A0 h loc hloc
      simp only [Option.some.injEq, Prod.mk.injEq] at h
      obtain ⟨rfl, rfl⟩ := h
      simp [flushAndPrep, gridSpec, outPair, hloc]

private theorem inb {tm tn rl cl : ℕ} (hrl : rl < tm) (hcl : cl < tn) :
    inBounds [tm, tn] [rl, cl] = true :=
  inBounds_cons hrl (inBounds_cons hcl inBounds_nil)

private theorem step_eq (ops : GmmOps) (hr : Requires d bf go gid mt groupOffset m0)
    (junk : ℕ → ℝ) (m : Mem) (hm : ∀ b, b ≠ bf.outBuf → ∀ a, m.read b a = m0.read b a)
    (s0 s1 : OutSlot) {ni v k : ℕ} (hv : v < d.V) :
    ∃ P S : List ℕ → ℝ,
      stepGrid (gridSpec d bf) (body ops d) (GridSpec.scalarPrefetch (gridSpec d bf) m0) junk
          (m, [s0, s1]) [ni, v, k] =
        (flushOne (outPair d bf) [mt v, ni] s0 m,
          [some ([mt v, ni],
              outNext ops d [ni, v, k] (GridSpec.scalarPrefetch (gridSpec d bf) m0)
                (accNext ops d [ni, v, k] (loadIns (gridSpec d bf) junk m0 [ni, v, k]) S) P),
            some ([], accNext ops d [ni, v, k]
              (loadIns (gridSpec d bf) junk m0 [ni, v, k]) S)]) ∧
      (∀ O0, s0 = some ([mt v, ni], O0) →
        ∀ loc, inBounds [d.tm, d.tn] loc = true → P loc = O0 loc) ∧
      (∀ i A0, s1 = some (i, A0) →
        ∀ loc, inBounds [d.tm, d.tn] loc = true → S loc = A0 loc) := by
  obtain ⟨P, S, hstep, hP, hS⟩ :=
    step_raw ops d bf (GridSpec.scalarPrefetch (gridSpec d bf) m0) junk m s0 s1 [ni, v, k]
  have hidx : (outSpec d).blockIdx [ni, v, k] (GridSpec.scalarPrefetch (gridSpec d bf) m0) =
      [mt v, ni] := by
    simp only [outSpec, BlockSpec.blockIdx, List.getD_cons_zero, List.getD_cons_succ,
      List.map_cons, List.map_nil, Int.toNat_natCast, sc_mt hr hv]
  have hins : rawIns d bf (GridSpec.scalarPrefetch (gridSpec d bf) m0) junk
      (flushOne (outPair d bf)
        ((outSpec d).blockIdx [ni, v, k] (GridSpec.scalarPrefetch (gridSpec d bf) m0)) s0 m)
      [ni, v, k] =
      loadIns (gridSpec d bf) junk m0 [ni, v, k] := by
    apply loadIns_congr (gridSpec d bf) junk (GridSpec.scalarPrefetch (gridSpec d bf) m0) _ m0
      [ni, v, k]
    intro p hp a
    rw [flushOne_read_other_buf (outPair d bf) _ _ _ _ a (ins_ne hr p hp)]
    exact hm _ (ins_ne hr p hp) a
  rw [hins, hidx] at hstep
  rw [hidx] at hP
  exact ⟨P, S, hstep, hP, hS⟩

/-- At grid step `(ni, v, k)` and any in-bounds local coordinate `(rl, cl)` whose global column
`ni * tn + cl < N`, the VMEM input blocks hold row `mt v * tm + rl` of `lhs` and column
`ni * tn + cl` of `rhs[gid v - groupOffset]`, independently of `junk` and of out-of-bounds edge
columns `≥ N`. -/
private theorem reads (hr : Requires d bf go gid mt groupOffset m0) (junk : ℕ → ℝ)
    {ni v k rl cl : ℕ} (hv : v < d.V) (hk : k < d.tilesK) (hrl : rl < d.tm) (hcl : cl < d.tn)
    (hcol : ni * d.tn + cl < d.N) :
    (∀ u < d.tk, (loadIns (gridSpec d bf) junk m0 [ni, v, k]).getD 0 (fun _ => 0) [rl, u] =
      rowLhs d bf m0 (mt v * d.tm + rl) (k * d.tk + u)) ∧
    (∀ u < d.tk, (loadIns (gridSpec d bf) junk m0 [ni, v, k]).getD 1 (fun _ => 0) [0, u, cl] =
      colRhs d bf m0 (gid v - groupOffset) (ni * d.tn + cl) (k * d.tk + u)) := by
  have hmt := hr.sched.mt_lt v hv
  have hge := hr.sched.gid_ge v hv
  have hlt := hr.sched.gid_lt v hv
  have hrow : mt v * d.tm + rl < d.tilesM * d.tm := tile_lt hmt hrl
  have hkk : ∀ u < d.tk, k * d.tk + u < d.tilesK * d.tk := fun u hu => tile_lt hk hu
  refine ⟨?_, ?_⟩
  · intro u hu
    refine (loadIns_read _ junk m0 _ 0 ⟨bf.lhsBuf, [d.tilesM * d.tm, d.tilesK * d.tk]⟩
      (lhsSpec d) rfl [mt v, k] [rl, u] ?_ ?_ ?_).trans ?_
    · simp only [lhsSpec, BlockSpec.blockIdx, List.getD_cons_zero, List.getD_cons_succ,
        List.map_cons, List.map_nil, Int.toNat_natCast, sc_mt hr hv]
    · exact inBounds_cons hrl (inBounds_cons hu inBounds_nil)
    · exact inBounds_cons hrow (inBounds_cons (hkk u hu) inBounds_nil)
    · simp only [lhsSpec, rowLhs, globalCoord, flatCoord, List.prod_cons, List.prod_nil]
      congr 1
      ring
  · intro u hu
    refine (loadIns_read _ junk m0 _ 1 ⟨bf.rhsBuf, [d.gCur, d.tilesK * d.tk, d.N]⟩
      (rhsSpec d) rfl [gid v - groupOffset, k, ni] [0, u, cl] ?_ ?_ ?_).trans ?_
    · simp only [rhsSpec, BlockSpec.blockIdx, List.getD_cons_zero, List.getD_cons_succ,
        List.map_cons, List.map_nil, Int.toNat_natCast, sc_rhsGroup hr hv]
    · exact inBounds_cons Nat.one_pos (inBounds_cons hu (inBounds_cons hcl inBounds_nil))
    · exact inBounds_cons (by omega) (inBounds_cons (hkk u hu) (inBounds_cons hcol inBounds_nil))
    · simp only [rhsSpec, colRhs, globalCoord, flatCoord, List.prod_cons, List.prod_nil]
      congr 1
      ring

private theorem accNext_eq (ops : GmmOps) (hr : Requires d bf go gid mt groupOffset m0)
    (junk : ℕ → ℝ) {ni v k rl cl : ℕ} (hv : v < d.V) (hk : k < d.tilesK) (hrl : rl < d.tm)
    (hcl : cl < d.tn) (hcol : ni * d.tn + cl < d.N) (S : List ℕ → ℝ) :
    accNext ops d [ni, v, k] (loadIns (gridSpec d bf) junk m0 [ni, v, k]) S [rl, cl] =
      ops.add (if k = 0 then 0 else S [rl, cl])
        (dotTile ops d.tm d.tn d.tk k (rowLhs d bf m0 (mt v * d.tm + rl))
          (colRhs d bf m0 (gid v - groupOffset) (ni * d.tn + cl))) := by
  obtain ⟨hL, hR⟩ := reads hr junk hv hk hrl hcl hcol
  have hdot : dotElem ops d (loadIns (gridSpec d bf) junk m0 [ni, v, k]) [rl, cl] =
      dotTile ops d.tm d.tn d.tk k (rowLhs d bf m0 (mt v * d.tm + rl))
        (colRhs d bf m0 (gid v - groupOffset) (ni * d.tn + cl)) :=
    congrArg₂ (ops.dot d.tm d.tn d.tk) (funext fun u => hL u.val u.isLt)
      (funext fun u => hR u.val u.isLt)
  simp only [accNext, List.getD_cons_zero, List.getD_cons_succ, hdot]

private theorem outNext_mid (ops : GmmOps) {k : ℕ} (hk : k + 1 < d.tilesK) (ni v : ℕ)
    (sc : ℕ → ℤ) (A P : List ℕ → ℝ) (loc : List ℕ) :
    outNext ops d [ni, v, k] sc A P loc = P loc := by
  have h : ¬ k = d.tilesK - 1 := by omega
  simp [outNext, h]

private theorem outNext_last (ops : GmmOps) (hr : Requires d bf go gid mt groupOffset m0)
    {ni v k rl cl : ℕ} (hv : v < d.V) (hk : k + 1 = d.tilesK) (A P : List ℕ → ℝ) :
    ((go (gid v) ≤ mt v * d.tm + rl ∧ mt v * d.tm + rl < go (gid v + 1)) →
      outNext ops d [ni, v, k] (GridSpec.scalarPrefetch (gridSpec d bf) m0) A P [rl, cl] =
        ops.cast (A [rl, cl])) ∧
    (¬ (go (gid v) ≤ mt v * d.tm + rl ∧ mt v * d.tm + rl < go (gid v + 1)) →
      outNext ops d [ni, v, k] (GridSpec.scalarPrefetch (gridSpec d bf) m0) A P [rl, cl] =
        ops.cast (ops.up (P [rl, cl]))) := by
  have hge := hr.sched.gid_ge v hv
  have hlt := hr.sched.gid_lt v hv
  have hk' : k = d.tilesK - 1 := by omega
  have hgs : (GridSpec.scalarPrefetch (gridSpec d bf) m0)
      (Nat.pair 0 ((GridSpec.scalarPrefetch (gridSpec d bf) m0) (Nat.pair 1 v)).toNat) =
      (go (gid v) : ℤ) := by
    rw [sc_gid hr hv, Int.toNat_natCast, sc_go hr hge (by omega)]
  have hge' : (GridSpec.scalarPrefetch (gridSpec d bf) m0)
      (Nat.pair 0 ((GridSpec.scalarPrefetch (gridSpec d bf) m0) (Nat.pair 1 v) + 1).toNat) =
      (go (gid v + 1) : ℤ) := by
    rw [sc_gid hr hv, show ((gid v : ℤ) + 1).toNat = gid v + 1 by omega,
      sc_go hr (by omega) (by omega)]
  have hrow : (GridSpec.scalarPrefetch (gridSpec d bf) m0) (Nat.pair 2 v) * (d.tm : ℤ) =
      ((mt v * d.tm : ℕ) : ℤ) := by
    rw [sc_mt hr hv, Nat.cast_mul]
  constructor
  · intro hown
    simp only [outNext, List.getD_cons_zero, List.getD_cons_succ, hgs, hge', hrow, ite_eq_left hk']
    split_ifs with hcond
    · rfl
    · exfalso
      omega
  · intro hnot
    simp only [outNext, List.getD_cons_zero, List.getD_cons_succ, hgs, hge', hrow, ite_eq_left hk']
    split_ifs with hcond
    · exfalso
      omega
    · rfl

private theorem step_spec (ops : GmmOps) (hr : Requires d bf go gid mt groupOffset m0)
    (junk : ℕ → ℝ) (m : Mem) (hm : ∀ b, b ≠ bf.outBuf → ∀ a, m.read b a = m0.read b a)
    (s0 s1 : OutSlot) {ni v k : ℕ} (hv : v < d.V) (hk : k < d.tilesK) :
    ∃ O A P S : List ℕ → ℝ,
      stepGrid (gridSpec d bf) (body ops d) (GridSpec.scalarPrefetch (gridSpec d bf) m0) junk
          (m, [s0, s1]) [ni, v, k] =
        (flushOne (outPair d bf) [mt v, ni] s0 m, [some ([mt v, ni], O), some ([], A)]) ∧
      (∀ O0, s0 = some ([mt v, ni], O0) →
        ∀ rl < d.tm, ∀ cl < d.tn, P [rl, cl] = O0 [rl, cl]) ∧
      (∀ i A0, s1 = some (i, A0) → ∀ rl < d.tm, ∀ cl < d.tn, S [rl, cl] = A0 [rl, cl]) ∧
      ∀ rl < d.tm, ∀ cl < d.tn, ni * d.tn + cl < d.N →
        A [rl, cl] = ops.add (if k = 0 then 0 else S [rl, cl])
          (dotTile ops d.tm d.tn d.tk k (rowLhs d bf m0 (mt v * d.tm + rl))
            (colRhs d bf m0 (gid v - groupOffset) (ni * d.tn + cl))) ∧
        (k + 1 < d.tilesK → O [rl, cl] = P [rl, cl]) ∧
        (k + 1 = d.tilesK →
          ((go (gid v) ≤ mt v * d.tm + rl ∧ mt v * d.tm + rl < go (gid v + 1)) →
            O [rl, cl] = ops.cast (A [rl, cl])) ∧
          (¬ (go (gid v) ≤ mt v * d.tm + rl ∧ mt v * d.tm + rl < go (gid v + 1)) →
            O [rl, cl] = ops.cast (ops.up (P [rl, cl])))) := by
  obtain ⟨P, S, hst, hP, hS⟩ := step_eq ops hr junk m hm s0 s1 (ni := ni) (k := k) hv
  refine ⟨_, _, P, S, hst, fun O0 h0 rl hrl cl hcl => hP O0 h0 _ (inb hrl hcl),
    fun i A0 h1 rl hrl cl hcl => hS i A0 h1 _ (inb hrl hcl), ?_⟩
  intro rl hrl cl hcl hcol
  refine ⟨accNext_eq ops hr junk hv hk hrl hcl hcol S,
    fun hlt => outNext_mid ops hlt _ _ _ _ _ _,
    fun heq => outNext_last ops hr (ni := ni) (cl := cl) hv heq _ P⟩

/-! ### One visit: the fold over K tiles -/

private theorem visit_run (ops : GmmOps) (hr : Requires d bf go gid mt groupOffset m0)
    (junk : ℕ → ℝ) (m : Mem) (hm : ∀ b, b ≠ bf.outBuf → ∀ a, m.read b a = m0.read b a)
    (s0 s1 : OutSlot) {ni v : ℕ} (hv : v < d.V) (n : ℕ) (hn : 0 < n) (hle : n ≤ d.tilesK) :
    ∃ O A : List ℕ → ℝ,
      ((List.range n).map fun k => [ni, v, k]).foldl
          (stepGrid (gridSpec d bf) (body ops d) (GridSpec.scalarPrefetch (gridSpec d bf) m0) junk)
          (m, [s0, s1]) =
        (flushOne (outPair d bf) [mt v, ni] s0 m, [some ([mt v, ni], O), some ([], A)]) ∧
      (∀ rl < d.tm, ∀ cl < d.tn, ni * d.tn + cl < d.N →
        A [rl, cl] = accFold ops d.tm d.tn d.tk (rowLhs d bf m0 (mt v * d.tm + rl))
          (colRhs d bf m0 (gid v - groupOffset) (ni * d.tn + cl)) n) ∧
      (n < d.tilesK → ∀ O0, s0 = some ([mt v, ni], O0) →
        ∀ rl < d.tm, ∀ cl < d.tn, ni * d.tn + cl < d.N → O [rl, cl] = O0 [rl, cl]) ∧
      (n = d.tilesK → ∀ rl < d.tm, ∀ cl < d.tn, ni * d.tn + cl < d.N →
        ((go (gid v) ≤ mt v * d.tm + rl ∧ mt v * d.tm + rl < go (gid v + 1)) →
          O [rl, cl] = rowVal ops d bf groupOffset m0 (gid v) (mt v * d.tm + rl)
            (ni * d.tn + cl)) ∧
        (¬ (go (gid v) ≤ mt v * d.tm + rl ∧ mt v * d.tm + rl < go (gid v + 1)) →
          ∀ O0, s0 = some ([mt v, ni], O0) → O [rl, cl] = ops.cast (ops.up (O0 [rl, cl])))) := by
  induction n with
  | zero => omega
  | succ n ih =>
    rw [List.range_succ, List.map_append, List.foldl_append]
    simp only [List.map_cons, List.map_nil, List.foldl_cons, List.foldl_nil]
    rcases Nat.eq_zero_or_pos n with rfl | hpos
    · simp only [List.range_zero, List.map_nil, List.foldl_nil]
      obtain ⟨O, A, P, _, hst, hP, -, hsem⟩ :=
        step_spec ops hr junk m hm s0 s1 (ni := ni) hv (k := 0) (by omega)
      refine ⟨O, A, hst, ?_, ?_, ?_⟩
      · intro rl hrl cl hcl hcol
        rw [(hsem rl hrl cl hcl hcol).1]
        simp [accFold]
      · intro hlt O0 h0 rl hrl cl hcl hcol
        rw [(hsem rl hrl cl hcl hcol).2.1 (by omega)]
        exact hP O0 h0 rl hrl cl hcl
      · intro heq rl hrl cl hcl hcol
        obtain ⟨hA, -, hlast⟩ := hsem rl hrl cl hcl hcol
        obtain ⟨h1, h2⟩ := hlast (by omega)
        refine ⟨fun hown => ?_, fun hnot O0 h0 => ?_⟩
        · rw [h1 hown, hA, rowVal, jaxbenchGmmElem, ← heq]
          simp [accFold]
        · rw [h2 hnot, hP O0 h0 rl hrl cl hcl]
    · obtain ⟨O, A, hst, hA, hO, -⟩ := ih hpos (by omega)
      rw [hst]
      have hm1 : ∀ b, b ≠ bf.outBuf → ∀ a,
          (flushOne (outPair d bf) [mt v, ni] s0 m).read b a = m0.read b a := fun b hb a => by
        rw [flushOne_read_other_buf (outPair d bf) _ _ _ _ a hb]
        exact hm b hb a
      obtain ⟨O', A', P, S, hst', hP, hS, hsem⟩ := step_spec ops hr junk _ hm1
        (some ([mt v, ni], O)) (some ([], A)) (ni := ni) hv (k := n) (by omega)
      have hfl : flushOne (outPair d bf) [mt v, ni] (some ([mt v, ni], O))
          (flushOne (outPair d bf) [mt v, ni] s0 m) = flushOne (outPair d bf) [mt v, ni] s0 m := by
        simp [flushOne]
      rw [hfl] at hst'
      have hne0 : n ≠ 0 := by omega
      refine ⟨O', A', hst', ?_, ?_, ?_⟩
      · intro rl hrl cl hcl hcol
        rw [(hsem rl hrl cl hcl hcol).1, ite_eq_right hne0, hS _ _ rfl rl hrl cl hcl,
          hA rl hrl cl hcl hcol]
        simp [accFold, List.range_succ]
      · intro hlt O0 h0 rl hrl cl hcl hcol
        rw [(hsem rl hrl cl hcl hcol).2.1 (by omega), hP _ rfl rl hrl cl hcl]
        exact hO (by omega) O0 h0 rl hrl cl hcl hcol
      · intro heq rl hrl cl hcl hcol
        obtain ⟨hA', -, hlast⟩ := hsem rl hrl cl hcl hcol
        obtain ⟨h1, h2⟩ := hlast heq
        refine ⟨fun hown => ?_, fun hnot O0 h0 => ?_⟩
        · rw [h1 hown, hA', ite_eq_right hne0, hS _ _ rfl rl hrl cl hcl, hA rl hrl cl hcl hcol,
            rowVal, jaxbenchGmmElem, ← heq]
          simp [accFold, List.range_succ]
        · rw [h2 hnot, hP _ rfl rl hrl cl hcl, hO (by omega) O0 h0 rl hrl cl hcl hcol]

/-! ### Reading the output buffer (including edge N tiles) -/

private theorem addr_in_tile (hr : Requires d bf go gid mt groupOffset m0) {t t' ni ni' rl cl : ℕ}
    (ht : t < d.tilesM) (hrl : rl < d.tm) (hcl : cl < d.tn) (hcol : ni * d.tn + cl < d.N) :
    addrInBlock (outArr d bf) [d.tm, d.tn] [t', ni']
      ((t * d.tm + rl) * d.N + (ni * d.tn + cl)) =
      decide (t' = t ∧ ni' = ni) := by
  have h := addrInBlock_two (buf := bf.outBuf) (i := t') (j := ni') hr.tm_pos hr.tn_pos
    (tile_lt ht hrl) hcol
  rw [div_tile hrl, div_tile hcl] at h
  exact h

private theorem read_tile (hr : Requires d bf go gid mt groupOffset m0) {t ni rl cl : ℕ}
    (ht : t < d.tilesM) (hrl : rl < d.tm) (hcl : cl < d.tn) (hcol : ni * d.tn + cl < d.N)
    (O : List ℕ → ℝ) (m : Mem) :
    (storeBlock (outArr d bf) [d.tm, d.tn] [t, ni] O m).read bf.outBuf
      ((t * d.tm + rl) * d.N + (ni * d.tn + cl)) = O [rl, cl] := by
  have hin : addrInBlock (outArr d bf) [d.tm, d.tn] [t, ni]
      ((t * d.tm + rl) * d.N + (ni * d.tn + cl)) = true := by
    rw [addr_in_tile hr ht hrl hcl hcol, decide_eq_true_eq]
    exact ⟨rfl, rfl⟩
  refine (storeBlock_read_inside (outArr d bf) _ _ O m _ hin).trans ?_
  show O (localCoord [d.tm, d.tn] [t, ni]
    (unflatCoord [d.tilesM * d.tm, d.N]
      ((t * d.tm + rl) * d.N + (ni * d.tn + cl)))) = O [rl, cl]
  rw [unflatCoord_two _ _ _ _ hcol]
  simp [localCoord]

private theorem visit_view (ops : GmmOps) (hr : Requires d bf go gid mt groupOffset m0)
    (junk : ℕ → ℝ) {ni v : ℕ} (hv : v < d.V) (m : Mem)
    (hm : ∀ b, b ≠ bf.outBuf → ∀ a, m.read b a = m0.read b a) (s0 s1 : OutSlot) :
    ∃ O A : List ℕ → ℝ,
      ((List.range d.tilesK).map fun k => [ni, v, k]).foldl
          (stepGrid (gridSpec d bf) (body ops d) (GridSpec.scalarPrefetch (gridSpec d bf) m0) junk)
          (m, [s0, s1]) =
        (flushOne (outPair d bf) [mt v, ni] s0 m, [some ([mt v, ni], O), some ([], A)]) ∧
      (∀ a, addrInBlock (outArr d bf) [d.tm, d.tn] [mt v, ni] a = false →
        (storeBlock (outArr d bf) [d.tm, d.tn] [mt v, ni] O
          (flushOne (outPair d bf) [mt v, ni] s0 m)).read bf.outBuf a =
          (flushFinal (outPair d bf) s0 m).read bf.outBuf a) ∧
      ∀ rl < d.tm, ∀ cl < d.tn, ni * d.tn + cl < d.N →
        ((go (gid v) ≤ mt v * d.tm + rl ∧ mt v * d.tm + rl < go (gid v + 1)) →
          (storeBlock (outArr d bf) [d.tm, d.tn] [mt v, ni] O
            (flushOne (outPair d bf) [mt v, ni] s0 m)).read bf.outBuf
              ((mt v * d.tm + rl) * d.N + (ni * d.tn + cl)) =
            rowVal ops d bf groupOffset m0 (gid v) (mt v * d.tm + rl) (ni * d.tn + cl)) ∧
        (¬ (go (gid v) ≤ mt v * d.tm + rl ∧ mt v * d.tm + rl < go (gid v + 1)) →
          ∀ O0, s0 = some ([mt v, ni], O0) →
            (storeBlock (outArr d bf) [d.tm, d.tn] [mt v, ni] O
              (flushOne (outPair d bf) [mt v, ni] s0 m)).read bf.outBuf
                ((mt v * d.tm + rl) * d.N + (ni * d.tn + cl)) =
              ops.cast (ops.up (O0 [rl, cl]))) := by
  obtain ⟨O, A, hst, -, -, hlast⟩ :=
    visit_run ops hr junk m hm s0 s1 (ni := ni) hv d.tilesK hr.tilesK_pos le_rfl
  have hmt := hr.sched.mt_lt v hv
  refine ⟨O, A, hst, ?_, ?_⟩
  · intro a ha
    exact (storeBlock_read_outside _ _ _ _ _ _ _ (Or.inr ha)).trans
      (flushOne_read_eq_flushFinal (outPair d bf) _ _ _ _ ha)
  · intro rl hrl cl hcl hcol
    rw [read_tile hr hmt hrl hcl hcol]
    exact hlast rfl rl hrl cl hcl hcol

/-! ### One column tile: the fold over visits -/

private theorem col_run (ops : GmmOps) (hr : Requires d bf go gid mt groupOffset m0)
    (junk : ℕ → ℝ) (ni : ℕ) (m : Mem)
    (hm : ∀ b, b ≠ bf.outBuf → ∀ a, m.read b a = m0.read b a) (s0 s1 : OutSlot) (j : ℕ)
    (hj : 0 < j) (hjV : j ≤ d.V) :
    ∃ (m' : Mem) (O A : List ℕ → ℝ),
      (List.range j).foldl (fun st v =>
          ((List.range d.tilesK).map fun k => [ni, v, k]).foldl
            (stepGrid (gridSpec d bf) (body ops d) (GridSpec.scalarPrefetch (gridSpec d bf) m0)
              junk) st) (m, [s0, s1]) =
        (m', [some ([mt (j - 1), ni], O), some ([], A)]) ∧
      (∀ b, b ≠ bf.outBuf → ∀ a, m'.read b a = m0.read b a) ∧
      (∀ a, (∀ t, addrInBlock (outArr d bf) [d.tm, d.tn] [t, ni] a = false) →
        (storeBlock (outArr d bf) [d.tm, d.tn] [mt (j - 1), ni] O m').read bf.outBuf a =
          (flushFinal (outPair d bf) s0 m).read bf.outBuf a) ∧
      (∀ u < j, ∀ rl < d.tm, ∀ cl < d.tn, ni * d.tn + cl < d.N →
        (go (gid u) ≤ mt u * d.tm + rl ∧ mt u * d.tm + rl < go (gid u + 1)) →
        (storeBlock (outArr d bf) [d.tm, d.tn] [mt (j - 1), ni] O m').read bf.outBuf
            ((mt u * d.tm + rl) * d.N + (ni * d.tn + cl)) =
          rowVal ops d bf groupOffset m0 (gid u) (mt u * d.tm + rl) (ni * d.tn + cl)) := by
  induction j with
  | zero => omega
  | succ j ih =>
    rw [List.range_succ, List.foldl_append]
    simp only [List.foldl_cons, List.foldl_nil, Nat.add_sub_cancel]
    rcases Nat.eq_zero_or_pos j with rfl | hpos
    · simp only [List.range_zero, List.foldl_nil]
      obtain ⟨O, A, hst, hout, hin⟩ :=
        visit_view ops hr junk (ni := ni) (v := 0) (by omega) m hm s0 s1
      refine ⟨_, O, A, hst, ?_, ?_, ?_⟩
      · intro b hb a
        rw [flushOne_read_other_buf (outPair d bf) _ _ _ _ a hb]
        exact hm b hb a
      · intro a ha
        exact hout a (ha _)
      · intro u hu rl hrl cl hcl hcol hown
        obtain rfl : u = 0 := by omega
        exact (hin rl hrl cl hcl hcol).1 hown
    · obtain ⟨m', O, A, hst, hm', hpres, hvals⟩ := ih hpos (by omega)
      rw [hst]
      obtain ⟨O', A', hst', hout, hin⟩ := visit_view ops hr junk (ni := ni) (v := j) (by omega)
        m' hm' (some ([mt (j - 1), ni], O)) (some ([], A))
      refine ⟨_, O', A', hst', ?_, ?_, ?_⟩
      · intro b hb a
        rw [flushOne_read_other_buf (outPair d bf) _ _ _ _ a hb]
        exact hm' b hb a
      · intro a ha
        exact (hout a (ha _)).trans (hpres a ha)
      · intro u hu rl hrl cl hcl hcol hown
        have hmtj := hr.sched.mt_lt j (by omega)
        have hmtu := hr.sched.mt_lt u (by omega)
        by_cases hsame : mt u = mt j
        · have hown' : go (gid u) ≤ mt j * d.tm + rl ∧
              mt j * d.tm + rl < go (gid u + 1) := by
            rw [← hsame]
            exact hown
          by_cases hownj : go (gid j) ≤ mt j * d.tm + rl ∧
              mt j * d.tm + rl < go (gid j + 1)
          · have hg : gid u = gid j := owner_unique hr.sched
              (hr.sched.gid_ge u (by omega)) (hr.sched.gid_lt u (by omega))
              (hr.sched.gid_ge j (by omega)) (hr.sched.gid_lt j (by omega)) hown' hownj
            rw [hsame, hg]
            exact (hin rl hrl cl hcl hcol).1 hownj
          · have hu' : u < j := by
              by_contra hge
              have huj : u = j := by omega
              rw [huj] at hown'
              exact hownj hown'
            have hprev : mt (j - 1) = mt j := by
              have h1 := hr.sched.mt_mono (j - 1) (by omega) u (by omega)
              have h2 := hr.sched.mt_mono j (by omega) (j - 1) (by omega)
              omega
            have hold := hvals u hu' rl hrl cl hcl hcol hown
            rw [hprev, hsame, read_tile hr hmtj hrl hcl hcol] at hold
            rw [hsame, (hin rl hrl cl hcl hcol).2 hownj O (by rw [hprev]), hold]
            exact rowVal_fix ops d bf groupOffset m0 _ _ _
        · have hne : addrInBlock (outArr d bf) [d.tm, d.tn] [mt j, ni]
              ((mt u * d.tm + rl) * d.N + (ni * d.tn + cl)) = false := by
            rw [addr_in_tile hr hmtu hrl hcl hcol, decide_eq_false_iff_not]
            rintro ⟨h, -⟩
            exact hsame h.symm
          have hu' : u < j := by
            by_contra hge
            have huj : u = j := by omega
            exact hsame (by rw [huj])
          exact (hout _ hne).trans (hvals u hu' rl hrl cl hcl hcol hown)

/-! ### The whole grid -/

private theorem grid_run (ops : GmmOps) (hr : Requires d bf go gid mt groupOffset m0)
    (junk : ℕ → ℝ) (m : Mem) (hm : ∀ b, b ≠ bf.outBuf → ∀ a, m.read b a = m0.read b a)
    (s0 s1 : OutSlot) (n : ℕ) :
    ∃ (m' : Mem) (t0 t1 : OutSlot),
      (List.range n).foldl (fun st ni =>
          (List.range d.V).foldl (fun st v =>
            ((List.range d.tilesK).map fun k => [ni, v, k]).foldl
              (stepGrid (gridSpec d bf) (body ops d) (GridSpec.scalarPrefetch (gridSpec d bf) m0)
                junk) st) st) (m, [s0, s1]) = (m', [t0, t1]) ∧
      (∀ b, b ≠ bf.outBuf → ∀ a, m'.read b a = m0.read b a) ∧
      ∀ ni < n, ∀ u < d.V, ∀ rl < d.tm, ∀ cl < d.tn, ni * d.tn + cl < d.N →
        (go (gid u) ≤ mt u * d.tm + rl ∧ mt u * d.tm + rl < go (gid u + 1)) →
        (flushFinal (outPair d bf) t0 m').read bf.outBuf
            ((mt u * d.tm + rl) * d.N + (ni * d.tn + cl)) =
          rowVal ops d bf groupOffset m0 (gid u) (mt u * d.tm + rl) (ni * d.tn + cl) := by
  induction n with
  | zero => exact ⟨m, s0, s1, rfl, hm, fun ni hni => absurd hni (Nat.not_lt_zero _)⟩
  | succ n ih =>
    obtain ⟨m', t0, t1, hst, hm', hvals⟩ := ih
    rw [List.range_succ, List.foldl_append, hst]
    simp only [List.foldl_cons, List.foldl_nil]
    obtain ⟨m'', O, A, hst', hm'', hpres, hnew⟩ :=
      col_run ops hr junk n m' hm' t0 t1 d.V hr.sched.v_pos le_rfl
    refine ⟨m'', _, _, hst', hm'', ?_⟩
    intro ni hni u hu rl hrl cl hcl hcol hown
    by_cases hlt : ni < n
    · have hout : ∀ t, addrInBlock (outArr d bf) [d.tm, d.tn] [t, n]
          ((mt u * d.tm + rl) * d.N + (ni * d.tn + cl)) = false := by
        intro t
        rw [addr_in_tile hr (hr.sched.mt_lt u hu) hrl hcl hcol, decide_eq_false_iff_not]
        rintro ⟨-, h⟩
        omega
      exact (hpres _ hout).trans (hvals ni hlt u hu rl hrl cl hcl hcol hown)
    · obtain rfl : ni = n := by omega
      exact hnew u hu rl hrl cl hcl hcol hown

/-! ### Headline theorems -/

/-- Correctness of `gmm`'s `pallas_call` (`optimized.py:399-551`) on the `existing_out is None`,
`transpose_rhs = False`, `k_rem == 0` path, including non-divisible `N` (`N` need not divide `tn`):
under `Requires`, the call is defined; for every active group `g`
(`groupOffset ≤ g < groupOffset + gCur`), every row `r` with `go g ≤ r < go (g + 1)` and every
column `c < N`, output element `(r, c)` is `jaxbenchGmmElem` of row `r` of `lhs` and column `c` of
`rhs[g - groupOffset]`; and nothing outside `bf.outBuf` changes. No claim is made for rows
belonging to no active group. -/
theorem jaxbenchGmm_correct (ops : GmmOps)
    (hr : Requires d bf go gid mt groupOffset m0) (junk : ℕ → ℝ) :
    ∃ m', pallasCall (gridSpec d bf) (body ops d) junk m0 = some m' ∧
      (∀ g, groupOffset ≤ g → g < groupOffset + d.gCur →
        ∀ r, go g ≤ r → r < go (g + 1) →
          ∀ c < d.N,
            m'.read bf.outBuf (r * d.N + c) =
              jaxbenchGmmElem ops d.tilesK d.tm d.tn d.tk
                (fun k => m0.read bf.lhsBuf (r * (d.tilesK * d.tk) + k))
                (fun k => m0.read bf.rhsBuf
                  ((g - groupOffset) * (d.tilesK * d.tk * d.N) + (k * d.N + c)))) ∧
      Mem.agreeOutside (Mem.bufFootprint bf.outBuf) m0 m' := by
  refine ⟨pallasExec (gridSpec d bf) (body ops d) junk m0,
    pallasCall_of_wellDefined _ (gridSpec_wellDefined ops hr), ?_, ?_⟩
  · intro g hglo hghi r hlo hhi c hc
    obtain ⟨v, hv, hgv, hmv⟩ := hr.sched.covered g hglo hghi r hlo hhi
    have hinit : ∀ b, b ≠ bf.outBuf → ∀ a,
        (initOutMem (gridSpec d bf) (junkAt junk (Nat.pair 0 0)) m0).read b a = m0.read b a := by
      intro b hb a
      refine initOutMemAux_read_other_buf _ _ b a 0 _ m0 ?_
      intro x hx
      simp only [gridSpec, List.mem_singleton] at hx
      subst hx
      exact Ne.symm hb
    obtain ⟨m', t0, t1, hrun, -, hvals⟩ := grid_run ops hr junk _ hinit none none d.tilesN
    have hfold : (gridPoints [d.tilesN, d.V, d.tilesK]).foldl
        (stepGrid (gridSpec d bf) (body ops d) ((gridSpec d bf).scalarPrefetch m0) junk)
        (initOutMem (gridSpec d bf) (junkAt junk (Nat.pair 0 0)) m0, [none, none]) =
        (m', [t0, t1]) := by
      rw [← hrun, gridPoints_three]
      simp only [List.foldl_flatMap]
    have hexec : pallasExec (gridSpec d bf) (body ops d) junk m0 =
        flushAll (gridSpec d bf).outSpecs [t0, t1] m' := by
      show flushAll (gridSpec d bf).outSpecs
        ((gridPoints [d.tilesN, d.V, d.tilesK]).foldl
          (stepGrid (gridSpec d bf) (body ops d) ((gridSpec d bf).scalarPrefetch m0) junk)
          (initOutMem (gridSpec d bf) (junkAt junk (Nat.pair 0 0)) m0, [none, none])).2
        ((gridPoints [d.tilesN, d.V, d.tilesK]).foldl
          (stepGrid (gridSpec d bf) (body ops d) ((gridSpec d bf).scalarPrefetch m0) junk)
          (initOutMem (gridSpec d bf) (junkAt junk (Nat.pair 0 0)) m0, [none, none])).1 = _
      rw [hfold]
    have hread : (pallasExec (gridSpec d bf) (body ops d) junk m0).read bf.outBuf
        (r * d.N + c) =
        (flushFinal (outPair d bf) t0 m').read bf.outBuf (r * d.N + c) := by
      rw [hexec]
      exact flushAll_read_at (gridSpec d bf).outSpecs [t0, t1] m' 0 (outPair d bf) rfl
        (by simp [gridSpec]) _
    have hrl : r % d.tm < d.tm := Nat.mod_lt _ hr.tm_pos
    have hcl : c % d.tn < d.tn := Nat.mod_lt _ hr.tn_pos
    have hni : c / d.tn < d.tilesN :=
      Nat.div_lt_of_lt_mul (lt_of_lt_of_eq (lt_of_lt_of_le hc hr.n_le) (Nat.mul_comm _ _))
    have hre : mt v * d.tm + r % d.tm = r := by
      rw [hmv]
      exact Nat.div_add_mod' r d.tm
    have hce : c / d.tn * d.tn + c % d.tn = c := Nat.div_add_mod' c d.tn
    have hcol : c / d.tn * d.tn + c % d.tn < d.N := by rw [hce]; exact hc
    have h := hvals (c / d.tn) hni v hv (r % d.tm) hrl (c % d.tn) hcl hcol
      (by rw [hgv, hre]; exact ⟨hlo, hhi⟩)
    rw [hre, hce, hgv] at h
    rw [hread, h]
    rfl
  · refine Mem.agreeOutside_mono ?_
      (pallasExec_agreeOutside_outBufs (gridSpec d bf) (body ops d) junk m0)
    rintro ⟨b, a⟩ ⟨x, hx, hbuf⟩
    simp only [gridSpec, List.mem_singleton] at hx
    subst hx
    simpa [Mem.bufFootprint, outPair, outArr] using hbuf.symm

/-- Element (and row) independence at one compiled shape `d`, bit for bit under the `GmmOps`
assumptions: two runs at the same compiled shape `d` (possibly with different visit schedules,
group offsets, other rows/columns/groups, and junk) produce the exact same output element
`(r, c)` / `(r', c')` whenever row `r` of `lhs` agrees with row `r'` of `lhs'` and column `c` of
`rhs[g - groupOffset]` agrees with column `c'` of `rhs'[g' - groupOffset']`. -/
theorem jaxbenchGmm_elem_independent (ops : GmmOps)
    {go' gid' mt' : ℕ → ℕ} {groupOffset' : ℕ} {junk junk' : ℕ → ℝ} {m0' m₁ m₂ : Mem}
    (hr₁ : Requires d bf go gid mt groupOffset m0)
    (hr₂ : Requires d bf go' gid' mt' groupOffset' m0')
    (h₁ : pallasCall (gridSpec d bf) (body ops d) junk m0 = some m₁)
    (h₂ : pallasCall (gridSpec d bf) (body ops d) junk' m0' = some m₂)
    {g g' r r' c c' : ℕ}
    (hg₁ : groupOffset ≤ g ∧ g < groupOffset + d.gCur)
    (hg₂ : groupOffset' ≤ g' ∧ g' < groupOffset' + d.gCur)
    (hrw₁ : go g ≤ r ∧ r < go (g + 1))
    (hrw₂ : go' g' ≤ r' ∧ r' < go' (g' + 1))
    (hc₁ : c < d.N) (hc₂ : c' < d.N)
    (hlhs : ∀ k < d.tilesK * d.tk,
      m0.read bf.lhsBuf (r * (d.tilesK * d.tk) + k) =
        m0'.read bf.lhsBuf (r' * (d.tilesK * d.tk) + k))
    (hrhs : ∀ k < d.tilesK * d.tk,
      m0.read bf.rhsBuf ((g - groupOffset) * (d.tilesK * d.tk * d.N) + (k * d.N + c)) =
        m0'.read bf.rhsBuf ((g' - groupOffset') * (d.tilesK * d.tk * d.N) + (k * d.N + c'))) :
    m₁.read bf.outBuf (r * d.N + c) = m₂.read bf.outBuf (r' * d.N + c') := by
  obtain ⟨n₁, e₁, v₁, -⟩ := jaxbenchGmm_correct ops hr₁ junk
  obtain ⟨n₂, e₂, v₂, -⟩ := jaxbenchGmm_correct ops hr₂ junk'
  rw [e₁, Option.some.injEq] at h₁
  rw [e₂, Option.some.injEq] at h₂
  subst h₁ h₂
  rw [v₁ g hg₁.1 hg₁.2 r hrw₁.1 hrw₁.2 c hc₁, v₂ g' hg₂.1 hg₂.2 r' hrw₂.1 hrw₂.2 c' hc₂,
    jaxbenchGmmElem, jaxbenchGmmElem, accFold, accFold]
  congr 1
  apply List.foldl_ext
  intro acc t ht
  rw [List.mem_range] at ht
  have hk : ∀ u : Fin d.tk, t * d.tk + u.val < d.tilesK * d.tk := fun u => tile_lt ht u.isLt
  simp only [dotTile]
  congr 2 <;> funext u
  · exact hlhs _ (hk u)
  · exact hrhs _ (hk u)

end Proof

end

end TpuKernelLean.Examples.JaxbenchGmm
