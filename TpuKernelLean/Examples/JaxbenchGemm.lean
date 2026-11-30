import TpuKernelLean.Pallas.ReductionKernel

/-!
Verification of the JAXBench GEMM Pallas kernel (`JAXBench/benchmark/level1/8p_GEMM/optimized.py`,
the upstream JAX example TPU matmul kernel): `x [M, K] @ y [K, N]` on the float32 accumulator path
(`optimized.py:45-57,80,84-101`).

The Python `pallas_call` runs a 3-D grid `(M // l, N // r, K // block_k)` with
`dimension_semantics=("parallel", "parallel", "arbitrary")` (`optimized.py:95,98-99`), tiling `x`
by `(l, block_k)` at `(i, k)`, `y` by `(block_k, r)` at `(k, j)`, the output by `(l, r)` at
`(i, j)`, and one fp32 VMEM scratch accumulator `(l, r)` (`optimized.py:91-96`). On every K step,
`matmul_kernel` zeroes `acc_ref` when `k == 0`, computes `acc_ref = acc_ref + jnp.dot(x_tile,
y_tile, preferred_element_type=acc_ref.dtype)` (so the `k == 0` partial goes through `0 + dot`),
and unconditionally writes `o_tile_ref = acc_ref.astype(o_tile_ref.dtype)` (`optimized.py:46-57`).
Because the output block index `(i, j)` stays constant along the K axis, intermediate writes remain
in VMEM and are overwritten before HBM write-back; only the final K step's value reaches HBM.

Because `optimized.py:95` uses floor division without checking divisibility (and without checking
`x.shape[1] == y.shape[0]`), this verification covers exact-multiple shapes `M = gm * l`,
`N = gn * r`, `K = gk * bk` (a caller obligation recorded in `DECISIONS.md`). The integer
accumulation branch (`acc_dtype = int32` for `int8`/`int4`/`uint8`/`uint4`, `optimized.py:81-82`)
is out of scope.

The float operations are opaque (`GemmOps`), with `(l, r, bk)` carried in `dot`'s type because
Mosaic's MXU lowering and accumulation order may vary across compiled block shapes:
- `jaxbenchGemm_correct` instantiates `ReductionKernel.correct` (with `writeEveryStep := true`):
  for all positive `gm`, `gn`, `gk`, `l`, `r`, `bk` and a distinct output buffer, the call is
  defined, every output element `(row, col)` is `cast` of the in-order fp32 accumulation over the
  `gk` K tiles of width `bk` (starting from `0`), and nothing outside the output buffer changes;
- `jaxbenchGemm_elem_independent`: at one compiled shape, output element `(row, col)` depends only
  on row `row` of `x` and column `col` of `y` (not on other rows/columns or junk);
- `jaxbenchGemmElem_exact`: with exact arithmetic (`GemmOps.exact`), the element equals
  `∑ k ∈ Finset.range (gk * bk), x[row, k] * y[k, col]`.

`dimension_semantics=("parallel", "parallel", "arbitrary")` is modelled on `gridSpec`: every
`(i, j)` writes its own output block, reads no output buffer, and resets the scratch accumulator at
`k == 0`, so any multi-core split or reordering agrees with sequential execution
(`Pallas.pallasExecPar_eq_pallasExec`).
-/

namespace TpuKernelLean.Examples.JaxbenchGemm

open TpuKernelLean.Pallas

/-- Opaque TPU float operations of `matmul_kernel` (`optimized.py:45-57`).

Hardware assumptions for the bit-for-bit theorems (`jaxbenchGemm_correct`,
`jaxbenchGemm_elem_independent`):
- Each op (`dot`, `add`, `cast`) is a deterministic function of its arguments, lowered identically at
  every element of the tile and at every grid step.
- For a fixed compiled block shape `(l, r, bk)`, `dot l r bk` (one output element of
  `jnp.dot(x_tile_ref[...], y_tile_ref[...], preferred_element_type=float32)`,
  `optimized.py:50-54`) depends only on its length-`bk` row of `x_tile` and length-`bk` column of
  `y_tile`, not on the other rows or columns of the tile.

Nothing is assumed across different `(l, r, bk)`: changing the compiled block shape can change
Mosaic's MXU tiling and fp32 accumulation order. -/
structure GemmOps where
  /-- One output element of `jnp.dot(x_tile, y_tile, preferred_element_type=float32)` on an
  `(l, bk) @ (bk, r)` block (`optimized.py:50-54`), at compiled block shape `(l, r, bk)`. -/
  dot : (l r bk : ℕ) → (Fin bk → ℝ) → (Fin bk → ℝ) → ℝ
  /-- fp32 `acc_ref + partial` (`optimized.py:50`). -/
  add : ℝ → ℝ → ℝ
  /-- `acc_ref.astype(o_tile_ref.dtype)` (`optimized.py:57`). -/
  cast : ℝ → ℝ

/-- Exact real arithmetic, for functional correctness. -/
noncomputable def GemmOps.exact : GemmOps where
  dot := fun _ _ _ a b => ∑ u, a u * b u
  add := (· + ·)
  cast := id

/-- One output element of `matmul`: `cast` of the in-order fp32 accumulation over the `gk` K tiles
of width `bk`, starting from `0` (so step `0` computes `add 0 (dot ...)`, matching
`optimized.py:46-54`). `xr` is row `row` of `x` and `yc` is column `col` of `y`. -/
def jaxbenchGemmElem (ops : GemmOps) (gk l r bk : ℕ) (xr yc : ℕ → ℝ) : ℝ :=
  ops.cast ((List.range gk).foldl (fun acc t =>
    ops.add acc (ops.dot l r bk (fun u => xr (t * bk + u.val)) (fun u => yc (t * bk + u.val)))) 0)

/-! ### Block specs, `GridSpec`, and `Body` -/

/-- `x`: `pl.BlockSpec((l, block_k), lambda i, _, k: (i, k))` (`optimized.py:91`). -/
def xSpec (l bk : ℕ) : BlockSpec :=
  { blockShape := [l, bk]
    indexMap := fun g _ => [((g.getD 0 0 : ℕ) : ℤ), ((g.getD 2 0 : ℕ) : ℤ)] }

/-- `y`: `pl.BlockSpec((block_k, r), lambda _, j, k: (k, j))` (`optimized.py:92`). -/
def ySpec (bk r : ℕ) : BlockSpec :=
  { blockShape := [bk, r]
    indexMap := fun g _ => [((g.getD 2 0 : ℕ) : ℤ), ((g.getD 1 0 : ℕ) : ℤ)] }

/-- Output: `pl.BlockSpec((l, r), lambda i, j, k: (i, j))` (`optimized.py:94`). -/
def oSpec (l r : ℕ) : BlockSpec :=
  { blockShape := [l, r]
    indexMap := fun g _ => [((g.getD 0 0 : ℕ) : ℤ), ((g.getD 1 0 : ℕ) : ℤ)] }

/-- The `pallas_call` of `matmul` (`optimized.py:84-101`) on exact-multiple shapes `M = gm * l`,
`N = gn * r`, `K = gk * bk`, float32 accumulator path (`optimized.py:80`). -/
def gridSpec (gm gn gk l r bk : ℕ) (xBuf yBuf oBuf : BufId) : GridSpec :=
  { grid := [gm, gn, gk]
    inSpecs := [(⟨xBuf, [gm * l, gk * bk]⟩, xSpec l bk),
      (⟨yBuf, [gk * bk, gn * r]⟩, ySpec bk r)]
    outSpecs := [(⟨oBuf, [gm * l, gn * r]⟩, oSpec l r)]
    scratch := [[l, r]]
    dimSemantics := [.parallel, .parallel, .arbitrary] }

/-- `matmul_kernel` (`optimized.py:45-57`): zero `acc_ref` at `k == 0`, add this step's fp32
`jnp.dot`, and unconditionally write `acc_ref.astype(o_tile_ref.dtype)` to `o_tile_ref` on every
step. `prev` is `[o_tile_ref, acc_ref]`; the result is `[o_tile_ref, acc_ref]` after the step. -/
noncomputable def body (ops : GemmOps) (l r bk : ℕ) : Body := fun g _ ins prev =>
  let kk := g.getD 2 0
  let acc : List ℕ → ℝ := fun loc =>
    ops.add (if kk = 0 then 0 else (prev.getD 1 fun _ => 0) loc)
      (ops.dot l r bk (fun u => (ins.getD 0 fun _ => 0) [loc.getD 0 0, u.val])
        (fun u => (ins.getD 1 fun _ => 0) [u.val, loc.getD 1 0]))
  [fun loc => ops.cast (acc loc), acc]

/-! ### Instantiation as a `ReductionKernel` -/

/-- `matmul_kernel` packaged as a `ReductionKernel` over the 2-D outer tile grid and reduction axis
`gk`, with `writeEveryStep := true` (`optimized.py:45-57,84-101`). -/
noncomputable def gemmKernel (ops : GemmOps) (gm gn gk l r bk : ℕ)
    (xBuf yBuf oBuf : BufId) : ReductionKernel 1 where
  outerGrid := [gm, gn]
  nk := gk
  inSpecs := [(⟨xBuf, [gm * l, gk * bk]⟩, xSpec l bk),
    (⟨yBuf, [gk * bk, gn * r]⟩, ySpec bk r)]
  outArr := ⟨oBuf, [gm * l, gn * r]⟩
  outBlockShape := [l, r]
  outIndexMap := fun og _ => [((og.getD 0 0 : ℕ) : ℤ), ((og.getD 1 0 : ℕ) : ℤ)]
  init := fun _ => 0
  step := fun _ _ _ ins loc prevAcc _ =>
    ops.add (prevAcc 0)
      (ops.dot l r bk (fun u => (ins.getD 0 fun _ => 0) [loc.getD 0 0, u.val])
        (fun u => (ins.getD 1 fun _ => 0) [u.val, loc.getD 1 0]))
  finalize := fun _ _ _ _ acc => ops.cast (acc 0)
  outerDimSemantics := [.parallel, .parallel]
  writeEveryStep := true

private theorem gemmKernel_gridSpec (ops : GemmOps) (gm gn gk l r bk : ℕ)
    (xBuf yBuf oBuf : BufId) :
    (gemmKernel ops gm gn gk l r bk xBuf yBuf oBuf).gridSpec =
      gridSpec gm gn gk l r bk xBuf yBuf oBuf := by
  simp only [ReductionKernel.gridSpec, ReductionKernel.outPair, ReductionKernel.outSpec,
    gemmKernel, gridSpec, oSpec, List.cons_append, List.nil_append, List.replicate_succ,
    List.replicate_zero]
  congr 1
  simp only [List.cons.injEq, Prod.mk.injEq, and_true, true_and]
  congr 1
  funext g _
  rcases g with _ | ⟨a, _ | ⟨b, g'⟩⟩ <;> rfl

private theorem gemmKernel_body (ops : GemmOps) (gm gn gk l r bk : ℕ)
    (xBuf yBuf oBuf : BufId) :
    (gemmKernel ops gm gn gk l r bk xBuf yBuf oBuf).body = body ops l r bk := by
  funext g sc ins prev
  simp [ReductionKernel.body, gemmKernel, body, List.ofFn_succ]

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

private theorem mem_outerGrid_iff {a b : ℕ} {og : List ℕ} :
    og ∈ gridPoints [a, b] ↔ ∃ i j, og = [i, j] ∧ i < a ∧ j < b := by
  rw [mem_gridPoints]
  rcases og with _ | ⟨i, _ | ⟨j, _ | ⟨u, g⟩⟩⟩ <;> simp [inBounds]

private theorem gemmKernel_valid (ops : GemmOps) (gm gn gk l r bk : ℕ)
    (hgm : 0 < gm) (hgn : 0 < gn) (hgk : 0 < gk) (hl : 0 < l) (hr : 0 < r) (hbk : 0 < bk)
    (xBuf yBuf oBuf : BufId) (hx : oBuf ≠ xBuf) (hy : oBuf ≠ yBuf) (m0 : Mem) :
    (gemmKernel ops gm gn gk l r bk xBuf yBuf oBuf).Valid m0 where
  outer_grid_pos := by
    intro d hd
    simp only [gemmKernel, List.mem_cons, List.not_mem_nil, or_false] at hd
    rcases hd with rfl | rfl
    · exact hgm
    · exact hgn
  nk_pos := hgk
  in_blocks_ok := by
    intro og hog t ht p hp
    obtain ⟨i, j, rfl, hi, hj⟩ := mem_outerGrid_iff.mp hog
    have ht' : t < gk := ht
    simp only [gemmKernel, List.mem_cons, List.not_mem_nil, or_false] at hp
    rcases hp with rfl | rfl
    · show blockOk [gm * l, gk * bk] [l, bk] [((i : ℕ) : ℤ), ((t : ℕ) : ℤ)] = true
      exact blockOk_cons hl (mul_tile_lt hi hl) (blockOk_cons hbk (mul_tile_lt ht' hbk) blockOk_nil)
    · show blockOk [gk * bk, gn * r] [bk, r] [((t : ℕ) : ℤ), ((j : ℕ) : ℤ)] = true
      exact blockOk_cons hbk (mul_tile_lt ht' hbk) (blockOk_cons hr (mul_tile_lt hj hr) blockOk_nil)
  out_blocks_ok := by
    intro og hog
    obtain ⟨i, j, rfl, hi, hj⟩ := mem_outerGrid_iff.mp hog
    show blockOk [gm * l, gn * r] [l, r] [((i : ℕ) : ℤ), ((j : ℕ) : ℤ)] = true
    exact blockOk_cons hl (mul_tile_lt hi hl) (blockOk_cons hr (mul_tile_lt hj hr) blockOk_nil)
  out_inj := by
    intro og₁ h₁ og₂ h₂ heq
    obtain ⟨i₁, j₁, rfl, _, _⟩ := mem_outerGrid_iff.mp h₁
    obtain ⟨i₂, j₂, rfl, _, _⟩ := mem_outerGrid_iff.mp h₂
    simp only [gemmKernel, List.getD_cons_zero, List.getD_cons_succ, List.cons.injEq,
      Nat.cast_inj, and_true] at heq
    simp [heq]
  ins_disjoint := by
    intro p hp
    simp only [gemmKernel, List.mem_cons, List.not_mem_nil, or_false] at hp
    rcases hp with rfl | rfl
    · exact hx.symm
    · exact hy.symm

/-! ### Headline theorems -/

/-- Correctness of `matmul` (`optimized.py:45-57,84-101`): for all positive grid and block sizes
`gm`, `gn`, `gk`, `l`, `r`, `bk` and an output buffer distinct from both inputs, `pallasCall` is
defined, every element `(row, col)` is `cast` of the in-order accumulation over the `gk` K tiles
of width `bk` of row `row` of `x` and column `col` of `y` (starting from `0`), and nothing outside
the output buffer changes. -/
theorem jaxbenchGemm_correct (ops : GemmOps) (gm gn gk l r bk : ℕ) (xBuf yBuf oBuf : BufId)
    (hgm : 0 < gm) (hgn : 0 < gn) (hgk : 0 < gk) (hl : 0 < l) (hr : 0 < r) (hbk : 0 < bk)
    (hx : oBuf ≠ xBuf) (hy : oBuf ≠ yBuf) (junk : ℕ → ℝ) (m0 : Mem) :
    ∃ m', pallasCall (gridSpec gm gn gk l r bk xBuf yBuf oBuf) (body ops l r bk) junk m0 =
        some m' ∧
      (∀ (row : Fin (gm * l)) (col : Fin (gn * r)),
        m'.read oBuf (row.val * (gn * r) + col.val) =
          jaxbenchGemmElem ops gk l r bk
            (fun k => m0.read xBuf (row.val * (gk * bk) + k))
            (fun k => m0.read yBuf (k * (gn * r) + col.val))) ∧
      Mem.agreeOutside (Mem.bufFootprint oBuf) m0 m' := by
  set rk := gemmKernel ops gm gn gk l r bk xBuf yBuf oBuf
  have hv := gemmKernel_valid ops gm gn gk l r bk hgm hgn hgk hl hr hbk xBuf yBuf oBuf hx hy m0
  obtain ⟨m', hcall, hval, hframe⟩ := rk.correct hv junk
  rw [gemmKernel_gridSpec, gemmKernel_body] at hcall
  refine ⟨m', hcall, ?_, hframe⟩
  intro row col
  have hi0 : row.val / l < gm :=
    Nat.div_lt_of_lt_mul (lt_of_lt_of_eq row.isLt (Nat.mul_comm gm l))
  have hj0 : col.val / r < gn :=
    Nat.div_lt_of_lt_mul (lt_of_lt_of_eq col.isLt (Nat.mul_comm gn r))
  have hog : [row.val / l, col.val / r] ∈ gridPoints rk.outerGrid :=
    mem_outerGrid_iff.mpr ⟨_, _, rfl, hi0, hj0⟩
  have hin : addrInBlock rk.outArr rk.outBlockShape
      (rk.outBlockIdx [row.val / l, col.val / r] (rk.scalarPrefetch m0))
      (row.val * (gn * r) + col.val) = true := by
    simp only [rk, gemmKernel, ReductionKernel.outBlockIdx, List.getD_cons_zero,
      List.getD_cons_succ, List.map_cons, List.map_nil, Int.toNat_natCast]
    rw [addrInBlock_two hl hr row.isLt col.isLt]
    simp
  refine (hval [row.val / l, col.val / r] hog (row.val * (gn * r) + col.val) hin).trans ?_
  have hrow' : row.val / l * l + (row.val - row.val / l * l) = row.val := by
    have := Nat.div_mul_le_self row.val l; omega
  have hcol' : col.val / r * r + (col.val - col.val / r * r) = col.val := by
    have := Nat.div_mul_le_self col.val r; omega
  have hrl : row.val - row.val / l * l < l := by
    have := Nat.lt_div_mul_add (a := row.val) hl; omega
  have hcl : col.val - col.val / r * r < r := by
    have := Nat.lt_div_mul_add (a := col.val) hr; omega
  have hloc : localCoord rk.outBlockShape
      (rk.outBlockIdx [row.val / l, col.val / r] (rk.scalarPrefetch m0))
      (unflatCoord rk.outArr.shape (row.val * (gn * r) + col.val)) =
      [row.val - row.val / l * l, col.val - col.val / r * r] := by
    simp only [rk, gemmKernel, ReductionKernel.outBlockIdx, List.getD_cons_zero,
      List.getD_cons_succ, List.map_cons, List.map_nil, Int.toNat_natCast,
      unflatCoord_two (gm * l) (gn * r) row.val col.val col.isLt, localCoord]
  rw [hloc]
  simp only [jaxbenchGemmElem]
  change ops.cast (((gemmKernel ops gm gn gk l r bk xBuf yBuf oBuf).accFold junk m0
    [row.val / l, col.val / r] [row.val - row.val / l * l, col.val - col.val / r * r] gk) 0) = _
  congr 1
  suffices ∀ n ≤ gk,
      ((gemmKernel ops gm gn gk l r bk xBuf yBuf oBuf).accFold junk m0
        [row.val / l, col.val / r] [row.val - row.val / l * l, col.val - col.val / r * r] n) 0 =
      (List.range n).foldl (fun acc t =>
        ops.add acc (ops.dot l r bk
          (fun u => m0.read xBuf (row.val * (gk * bk) + (t * bk + u.val)))
          (fun u => m0.read yBuf ((t * bk + u.val) * (gn * r) + col.val)))) 0 from
    this gk le_rfl
  intro n hn
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [ReductionKernel.accFold_succ, List.range_succ, List.foldl_append, List.foldl_cons,
      List.foldl_nil]
    have hstep : (gemmKernel ops gm gn gk l r bk xBuf yBuf oBuf).step
        [row.val / l, col.val / r] n
        ((gemmKernel ops gm gn gk l r bk xBuf yBuf oBuf).scalarPrefetch m0)
        (loadIns (gemmKernel ops gm gn gk l r bk xBuf yBuf oBuf).gridSpec junk m0
          ([row.val / l, col.val / r] ++ [n]))
        [row.val - row.val / l * l, col.val - col.val / r * r]
        ((gemmKernel ops gm gn gk l r bk xBuf yBuf oBuf).accFold junk m0
          [row.val / l, col.val / r]
          [row.val - row.val / l * l, col.val - col.val / r * r] n) 0 =
        ops.add (((gemmKernel ops gm gn gk l r bk xBuf yBuf oBuf).accFold junk m0
            [row.val / l, col.val / r]
            [row.val - row.val / l * l, col.val - col.val / r * r] n) 0)
          (ops.dot l r bk
            (fun u => ((loadIns (gemmKernel ops gm gn gk l r bk xBuf yBuf oBuf).gridSpec junk m0
              ([row.val / l, col.val / r] ++ [n])).getD 0 fun _ => 0)
              [row.val - row.val / l * l, u.val])
            (fun u => ((loadIns (gemmKernel ops gm gn gk l r bk xBuf yBuf oBuf).gridSpec junk m0
              ([row.val / l, col.val / r] ++ [n])).getD 1 fun _ => 0)
              [u.val, col.val - col.val / r * r])) := rfl
    rw [hstep, ih (by omega)]
    have hnt : n < gk := by omega
    have hk : ∀ u : Fin bk, n * bk + u.val < gk * bk := fun u => by nlinarith [u.isLt]
    congr 2 <;> funext u
    · have hx_idx : (xSpec l bk).blockIdx ([row.val / l, col.val / r] ++ [n])
          ((gemmKernel ops gm gn gk l r bk xBuf yBuf oBuf).gridSpec.scalarPrefetch m0) =
          [row.val / l, n] := by
        simp only [xSpec, BlockSpec.blockIdx, List.cons_append, List.nil_append, List.getD_cons_zero,
          List.getD_cons_succ, List.map_cons, List.map_nil, Int.toNat_natCast]
      rw [loadIns_getD (gemmKernel ops gm gn gk l r bk xBuf yBuf oBuf).gridSpec junk m0 _ 0
        (⟨xBuf, [gm * l, gk * bk]⟩, xSpec l bk) (by simp [ReductionKernel.gridSpec, gemmKernel]),
        hx_idx, loadBlock_eq_of_inBounds]
      · simp [xSpec, globalCoord, flatCoord, hrow']
      · simp [xSpec, inBounds, hrl, u.isLt]
      · simp [xSpec, globalCoord, inBounds, hrow', row.isLt, hk u]
    · have hy_idx : (ySpec bk r).blockIdx ([row.val / l, col.val / r] ++ [n])
          ((gemmKernel ops gm gn gk l r bk xBuf yBuf oBuf).gridSpec.scalarPrefetch m0) =
          [n, col.val / r] := by
        simp only [ySpec, BlockSpec.blockIdx, List.cons_append, List.nil_append, List.getD_cons_zero,
          List.getD_cons_succ, List.map_cons, List.map_nil, Int.toNat_natCast]
      rw [loadIns_getD (gemmKernel ops gm gn gk l r bk xBuf yBuf oBuf).gridSpec junk m0 _ 1
        (⟨yBuf, [gk * bk, gn * r]⟩, ySpec bk r) (by simp [ReductionKernel.gridSpec, gemmKernel]),
        hy_idx, loadBlock_eq_of_inBounds]
      · simp [ySpec, globalCoord, flatCoord, hcol']
      · simp [ySpec, inBounds, hcl, u.isLt]
      · simp [ySpec, globalCoord, inBounds, hcol', col.isLt, hk u]

/-- Element independence at one compiled shape, bit for bit under the `GemmOps` assumptions: two
runs at the same compiled shape `(gm, gn, gk, l, r, bk)` whose initial memories agree on row `row`
of `x` and column `col` of `y` produce the same output element `(row, col)`, whatever the other
rows, columns, and junk. No claim is made across different compiled block shapes. -/
theorem jaxbenchGemm_elem_independent (ops : GemmOps) (gm gn gk l r bk : ℕ)
    {xBuf yBuf oBuf : BufId}
    (hgm : 0 < gm) (hgn : 0 < gn) (hgk : 0 < gk) (hl : 0 < l) (hr : 0 < r) (hbk : 0 < bk)
    (hx : oBuf ≠ xBuf) (hy : oBuf ≠ yBuf)
    {junk junk' : ℕ → ℝ} {m0 m0' m₁ m₂ : Mem}
    (h₁ : pallasCall (gridSpec gm gn gk l r bk xBuf yBuf oBuf) (body ops l r bk) junk m0 =
      some m₁)
    (h₂ : pallasCall (gridSpec gm gn gk l r bk xBuf yBuf oBuf) (body ops l r bk) junk' m0' =
      some m₂)
    (row : Fin (gm * l)) (col : Fin (gn * r))
    (hxr : ∀ k < gk * bk, m0.read xBuf (row.val * (gk * bk) + k) =
      m0'.read xBuf (row.val * (gk * bk) + k))
    (hyc : ∀ k < gk * bk, m0.read yBuf (k * (gn * r) + col.val) =
      m0'.read yBuf (k * (gn * r) + col.val)) :
    m₁.read oBuf (row.val * (gn * r) + col.val) =
      m₂.read oBuf (row.val * (gn * r) + col.val) := by
  obtain ⟨n₁, e₁, v₁, -⟩ :=
    jaxbenchGemm_correct ops gm gn gk l r bk xBuf yBuf oBuf hgm hgn hgk hl hr hbk hx hy junk m0
  obtain ⟨n₂, e₂, v₂, -⟩ :=
    jaxbenchGemm_correct ops gm gn gk l r bk xBuf yBuf oBuf hgm hgn hgk hl hr hbk hx hy junk' m0'
  rw [e₁, Option.some.injEq] at h₁
  rw [e₂, Option.some.injEq] at h₂
  subst h₁ h₂
  rw [v₁, v₂, jaxbenchGemmElem, jaxbenchGemmElem]
  congr 1
  apply List.foldl_ext
  intro acc t ht
  rw [List.mem_range] at ht
  have hk : ∀ u : Fin bk, t * bk + u.val < gk * bk := fun u => by nlinarith [u.isLt]
  congr 2 <;> funext u
  · exact hxr _ (hk u)
  · exact hyc _ (hk u)

/-- With exact arithmetic, `jaxbenchGemmElem` is the dot product of row `row` of `x` and column
`col` of `y` over all `gk * bk` contraction elements. -/
theorem jaxbenchGemmElem_exact (gk l r bk : ℕ) (xr yc : ℕ → ℝ) :
    jaxbenchGemmElem GemmOps.exact gk l r bk xr yc =
      ∑ k ∈ Finset.range (gk * bk), xr k * yc k := by
  simp only [jaxbenchGemmElem, GemmOps.exact, id]
  induction gk with
  | zero => simp
  | succ n ih =>
    rw [List.range_succ, List.foldl_append, ih, Nat.succ_mul, Finset.sum_range_add]
    simp [Fin.sum_univ_eq_sum_range (fun u => xr (n * bk + u) * yc (n * bk + u))]

end TpuKernelLean.Examples.JaxbenchGemm
