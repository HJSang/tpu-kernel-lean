import TpuKernelLean.Dtype
import TpuKernelLean.Pallas.RowKernel

/-!
Specification and end-to-end verification of `JAXBench/benchmark/level2/56p_DeepSeek_V4_MHC/baseline.py`
(`_fused_kernel`, lines 236–322, and the `pallas_call` in `fused_post_pre_mixes`, lines 335–448):
DeepSeek-V4 Multi-Head Concatenation (MHC) fused post-recombine + pre-mix GEMM + squared sum +
in-block pre-gate stream collapse.

**Grid and memory layout (`baseline.py:406-445`).**
A one-dimensional parallel token grid `(padded_tokens // tb,)` (`dimension_semantics=("parallel",)`),
nine inputs, four outputs, no scratch, no scalar prefetch, and no aliases:
- Per-token inputs (`(tb, W)` at `(i, 0)`): `x2d [padded_tokens, hidden_size]`,
  `res2d [padded_tokens, hc_hidden]`, `post2d [padded_tokens, hc_mult]`,
  `comb2d [padded_tokens, hc_mult * hc_mult]` (with `hc_hidden = hc_mult * hidden_size`).
- Resident inputs (whole array at `(0, 0)`): `fn_hi`, `fn_mid`, `fn_lo [hc_mult3, hc_hidden]`,
  `sc2d [1, 3]`, `hb2d [1, hc_mult3]`.
- Per-token outputs (`(tb, W)` at `(i, 0)`): `new_res [padded_tokens, hc_hidden]`,
  `mixes [padded_tokens, hc_mult3]`, `sqrsum [padded_tokens, 1]`,
  `layer2d [padded_tokens, hidden_size]`.

Wrapper steps outside the `pallas_call` (`select_token_block`, `pad_to`, `trim_to`, `split_fn3`,
`hc_scale`/`hc_base` reshapes and f32 casts, and the XLA `mhc_pre_gates` epilogue in
`mhc_fused_post_pre`) are not modelled; theorems are stated on the padded arrays the `pallas_call`
receives.

**Theorems.**
- `jaxbenchMhc_correct`: for all valid dimensions (positive sizes, `tb ∣ padded_tokens`,
  `hc_mult ≤ hc_mult3`) and output buffers distinct from each other and from every input, the run
  is defined; every token row `t < padded_tokens` of all four outputs matches its per-token spec
  over opaque `MhcOps`; nothing outside the four output buffers changes.
- `jaxbenchMhc_token_independent`: at one compiled shape `d`, all four output rows of token `t`
  depend only on token `t`'s rows of the per-token inputs and the resident inputs (bit for bit
  under the hardware assumptions on `MhcOps`).
- `jaxbenchMhcStream_exact`, `jaxbenchMhcSqrsum_exact`, `jaxbenchMhcMix_exact`,
  `jaxbenchMhcLayer_exact`: closed-form exact real-arithmetic formulas under `MhcOps.exact`.
-/

namespace TpuKernelLean.Examples.JaxbenchMhc

open TpuKernelLean.Pallas

/-! ### Dimensions, buffers, and helpers -/

private theorem pos_of_lt_mul_right {a b x : ℕ} (h : x < a * b) : 0 < b := by
  rcases Nat.eq_zero_or_pos b with rfl | hb
  · simp at h
  · exact hb

private theorem tile_lt {a b i j : ℕ} (hi : i < a) (hj : j < b) : i * b + j < a * b := by
  have h := Nat.mul_le_mul_right b hi
  rw [Nat.succ_mul] at h
  omega

/-- Static array and block dimensions seen by the `pallas_call` in `fused_post_pre_mixes`
(`baseline.py:387-445`). -/
structure Dims where
  /-- Token dimension after wrapper padding (`padded_tokens`, `baseline.py:397-400`). -/
  paddedTokens : ℕ
  /-- Token block size per grid step (`tb`, `baseline.py:397`). -/
  tb : ℕ
  /-- Number of residual streams (`hc_mult`, `baseline.py:389`). -/
  hcMult : ℕ
  /-- Per-stream hidden dimension (`hidden_size`, `baseline.py:387`). -/
  hiddenSize : ℕ
  /-- Gate projection output width (`hc_mult3 = fn.shape[0]`, `baseline.py:390`). -/
  hcMult3 : ℕ

/-- Total flattened stream width `hc_hidden = hc_mult * hidden_size` (`baseline.py:388,391`). -/
def Dims.hcHidden (d : Dims) : ℕ := d.hcMult * d.hiddenSize

/-- Preconditions on `Dims`: every dimension is positive, `tb` divides `paddedTokens` (ensured by
`select_token_block` / `pad_to`, `baseline.py:48-52,397-400`, and required so `grid=(padded_tokens // tb,)`
covers every token row with `disable_bounds_checks=True`), and `hcMult ≤ hcMult3` (caller
obligation required by `acc[:, :m]` and `hb_ref[:, :m]` at `baseline.py:317-318`). -/
structure Dims.Valid (d : Dims) : Prop where
  paddedTokens_pos : 0 < d.paddedTokens
  tb_pos : 0 < d.tb
  tb_dvd : d.paddedTokens % d.tb = 0
  hcMult_pos : 0 < d.hcMult
  hiddenSize_pos : 0 < d.hiddenSize
  hcMult_le_hcMult3 : d.hcMult ≤ d.hcMult3

theorem Dims.Valid.grid_pos {d : Dims} (hd : d.Valid) : 0 < d.paddedTokens / d.tb := by
  have hdm := Nat.div_add_mod d.paddedTokens d.tb
  rw [hd.tb_dvd, Nat.add_zero] at hdm
  rcases Nat.eq_zero_or_pos (d.paddedTokens / d.tb) with h0 | hpos
  · rw [h0, Nat.mul_zero] at hdm
    have := hd.paddedTokens_pos
    omega
  · exact hpos

theorem Dims.Valid.hcHidden_pos {d : Dims} (hd : d.Valid) : 0 < d.hcHidden :=
  Nat.mul_pos hd.hcMult_pos hd.hiddenSize_pos

theorem Dims.Valid.hcMultSq_pos {d : Dims} (hd : d.Valid) : 0 < d.hcMult * d.hcMult :=
  Nat.mul_pos hd.hcMult_pos hd.hcMult_pos

theorem Dims.Valid.hcMult3_pos {d : Dims} (hd : d.Valid) : 0 < d.hcMult3 :=
  lt_of_lt_of_le hd.hcMult_pos hd.hcMult_le_hcMult3

theorem Dims.Valid.block_mul_lt {d : Dims} (hd : d.Valid) {j : ℕ}
    (hj : j < d.paddedTokens / d.tb) : j * d.tb < d.paddedTokens := by
  have h1 : (j + 1) * d.tb ≤ (d.paddedTokens / d.tb) * d.tb := Nat.mul_le_mul_right d.tb hj
  have h2 : (d.paddedTokens / d.tb) * d.tb ≤ d.paddedTokens :=
    Nat.div_mul_le_self d.paddedTokens d.tb
  rw [Nat.succ_mul] at h1
  have := hd.tb_pos
  omega

theorem Dims.Valid.div_lt_grid {d : Dims} (hd : d.Valid) {t : ℕ}
    (ht : t < d.paddedTokens) : t / d.tb < d.paddedTokens / d.tb := by
  have hmul : d.tb * (d.paddedTokens / d.tb) = d.paddedTokens := by
    have hdm := Nat.div_add_mod d.paddedTokens d.tb
    rw [hd.tb_dvd, Nat.add_zero] at hdm
    exact hdm
  exact Nat.div_lt_of_lt_mul (hmul.symm ▸ ht)

/-- Backing HBM buffer identifiers for the nine inputs and four outputs of `fused_post_pre_mixes`
(`baseline.py:417-445`). -/
structure Bufs where
  xBuf : BufId
  resBuf : BufId
  postBuf : BufId
  combBuf : BufId
  fnHiBuf : BufId
  fnMidBuf : BufId
  fnLoBuf : BufId
  scBuf : BufId
  hbBuf : BufId
  newResBuf : BufId
  mixesBuf : BufId
  sqrsumBuf : BufId
  layerBuf : BufId

/-- The nine input buffer identifiers in `in_specs` order. -/
def Bufs.inList (b : Bufs) : List BufId :=
  [b.xBuf, b.resBuf, b.postBuf, b.combBuf, b.fnHiBuf, b.fnMidBuf, b.fnLoBuf, b.scBuf, b.hbBuf]

/-- The four output buffer identifiers in `out_specs` order. -/
def Bufs.outList (b : Bufs) : List BufId :=
  [b.newResBuf, b.mixesBuf, b.sqrsumBuf, b.layerBuf]

/-- Union of the four output buffer footprints. -/
def Bufs.outFootprint (b : Bufs) : Set Addr :=
  Mem.bufFootprint b.newResBuf ∪ Mem.bufFootprint b.mixesBuf ∪
    Mem.bufFootprint b.sqrsumBuf ∪ Mem.bufFootprint b.layerBuf

/-- Output buffers are pairwise distinct and disjoint from every input buffer. -/
structure Bufs.Disjoint (b : Bufs) : Prop where
  outs_nodup : b.outList.Nodup
  out_in_disj : ∀ o ∈ b.outList, ∀ i ∈ b.inList, o ≠ i

/-! ### Opaque operations -/

/-- Opaque TPU floating-point operations of `_fused_kernel` (`baseline.py:258-322`).

Hardware assumptions for the bit-for-bit theorems (`jaxbenchMhc_correct`,
`jaxbenchMhc_token_independent`):
- Each scalar op (`mul`, `add`, `div`, `mulAdd`, `rsqrt`, `sigmoid`, and the `CastOps` casts) is a
  deterministic function of its scalar arguments, independent of other lanes and grid steps, and
  lowered consistently across the stream recombination (`baseline.py:273-281`) and collapse
  (`baseline.py:317-322`) operations (`mulAdd acc a b` stands for `acc + a * b`, allowing FMA
  fusion or separate multiply and add).
- For a fixed compiled block shape `(tb, hcHidden, hcMult3)`, `dot tb hcHidden hcMult3` (one output
  element of `jax.lax.dot_general(g_bf, fn_chunk, (((1,), (1,)), ((), ())), preferred_element_type=f32)`,
  `baseline.py:292-301`) depends only on its length-`hcHidden` row of `g_bf` and length-`hcHidden`
  row of `fn_chunk`, not on other tokens or output columns, and lowers the same way for all three
  `fn` chunks.
- For a fixed compiled block shape `(tb, hcHidden)`, `rowSumSq tb hcHidden` (Mosaic's
  `jnp.sum(gf * gf, axis=-1, keepdims=True)` on a `(tb, hcHidden)` f32 block, `baseline.py:304`)
  depends only on its length-`hcHidden` row, not on other tokens in the block.

Neither `dot` nor `rowSumSq` is assumed invariant across different compiled block shapes (`tb`,
`hcHidden`, `hcMult3`), because changing VMEM tile shapes can change Mosaic's blocking and fp32
accumulation order. -/
structure MhcOps where
  /-- `astype(jnp.float32)` and `astype(jnp.bfloat16)` (`baseline.py:273,276,281,303,322`). -/
  casts : CastOps
  /-- fp32 `*` (`baseline.py:273,317,318,319`). -/
  mul : ℝ → ℝ → ℝ
  /-- fp32 `+` (`baseline.py:296,299,317,318`). -/
  add : ℝ → ℝ → ℝ
  /-- fp32 `/` (`baseline.py:317`). -/
  div : ℝ → ℝ → ℝ
  /-- fp32 `acc + a * b` multiply-add step (stream recombination `baseline.py:276` and collapse
  `baseline.py:321`). -/
  mulAdd : ℝ → ℝ → ℝ → ℝ
  /-- One output element of `jax.lax.dot_general(g_bf, fn_chunk, (((1,), (1,)), ((), ())),
  preferred_element_type=jnp.float32)` at compiled block shape `(tb, hcHidden, hcMult3)`
  (`baseline.py:291-301`). -/
  dot : (tb hcHidden hcMult3 : ℕ) → (Fin hcHidden → ℝ) → (Fin hcHidden → ℝ) → ℝ
  /-- Row sum of squares `jnp.sum(gf * gf, axis=-1, keepdims=True)` on a `(tb, hcHidden)` f32
  block (`baseline.py:304`). -/
  rowSumSq : (tb hcHidden : ℕ) → (Fin hcHidden → ℝ) → ℝ
  /-- fp32 `jax.lax.rsqrt` (`baseline.py:317`). -/
  rsqrt : ℝ → ℝ
  /-- fp32 `jax.nn.sigmoid` (`baseline.py:318`). -/
  sigmoid : ℝ → ℝ

/-- Exact real-arithmetic instance of `MhcOps`, for functional correctness. -/
noncomputable def MhcOps.exact : MhcOps where
  casts := CastOps.exact
  mul := (· * ·)
  add := (· + ·)
  div := (· / ·)
  mulAdd := fun acc a b => acc + a * b
  dot := fun _ _ _ u v => ∑ k, u k * v k
  rowSumSq := fun _ _ u => ∑ k, u k * u k
  rsqrt := fun x => 1 / Real.sqrt x
  sigmoid := fun x => 1 / (1 + Real.exp (-x))

/-! ### Per-token specification functions -/

/-- Stream recombination for one stream `j` and hidden coordinate `c` (`baseline.py:271-283`):
start from `post[j] * toF32(x[c])`, fold `acc ← mulAdd acc comb[i * m + j] (toF32 res[i * h + c])`
over `i = 0 .. hcMult - 1` in order, then cast to bf16. -/
def mhcStreamElem (ops : MhcOps) (d : Dims)
    (x : Fin d.hiddenSize → ℝ) (res : Fin d.hcHidden → ℝ)
    (post : Fin d.hcMult → ℝ) (comb : Fin (d.hcMult * d.hcMult) → ℝ)
    (j : Fin d.hcMult) (c : Fin d.hiddenSize) : ℝ :=
  let init := ops.mul (post j) (ops.casts.toF32 (x c))
  let acc := (List.finRange d.hcMult).foldl
    (fun a i =>
      ops.mulAdd a
        (comb ⟨i.val * d.hcMult + j.val, tile_lt i.isLt j.isLt⟩)
        (ops.casts.toF32 (res ⟨i.val * d.hiddenSize + c.val, tile_lt i.isLt c.isLt⟩)))
    init
  ops.casts.toBf16 acc

/-- Output 0 (`new_res`, and `g_bf = jnp.concatenate(streams_bf, axis=1)`, `baseline.py:271-290`)
for one token row at flattened column `col < hcMult * hiddenSize`. -/
def mhcNewResRow (ops : MhcOps) (d : Dims)
    (x : Fin d.hiddenSize → ℝ) (res : Fin d.hcHidden → ℝ)
    (post : Fin d.hcMult → ℝ) (comb : Fin (d.hcMult * d.hcMult) → ℝ)
    (col : Fin d.hcHidden) : ℝ :=
  have hh : 0 < d.hiddenSize := pos_of_lt_mul_right col.isLt
  let j : Fin d.hcMult :=
    ⟨col.val / d.hiddenSize,
      (Nat.div_lt_iff_lt_mul hh).mpr (by simpa [Dims.hcHidden, Nat.mul_comm] using col.isLt)⟩
  let c : Fin d.hiddenSize := ⟨col.val % d.hiddenSize, Nat.mod_lt col.val hh⟩
  mhcStreamElem ops d x res post comb j c

/-- At stream `j` and hidden coordinate `c`, `mhcNewResRow` equals `mhcStreamElem`. -/
theorem mhcNewResRow_at_stream (ops : MhcOps) (d : Dims)
    (x : Fin d.hiddenSize → ℝ) (res : Fin d.hcHidden → ℝ)
    (post : Fin d.hcMult → ℝ) (comb : Fin (d.hcMult * d.hcMult) → ℝ)
    (j : Fin d.hcMult) (c : Fin d.hiddenSize) :
    mhcNewResRow ops d x res post comb
        ⟨j.val * d.hiddenSize + c.val, tile_lt j.isLt c.isLt⟩ =
      mhcStreamElem ops d x res post comb j c := by
  have hh : 0 < d.hiddenSize := Nat.lt_of_le_of_lt (Nat.zero_le _) c.isLt
  have hdiv : (j.val * d.hiddenSize + c.val) / d.hiddenSize = j.val := by
    rw [Nat.mul_comm, Nat.mul_add_div hh, Nat.div_eq_of_lt c.isLt, Nat.add_zero]
  have hmod : (j.val * d.hiddenSize + c.val) % d.hiddenSize = c.val := by
    rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt c.isLt]
  unfold mhcNewResRow
  exact congrArg₂ (mhcStreamElem ops d x res post comb) (Fin.ext hdiv) (Fin.ext hmod)

/-- Output 1 (`mixes`, `baseline.py:291-302`): full-width `dot_general` against `fn_hi`, plus
`fn_mid` and `fn_lo` summed in order when `highestPrecision` (`gemm_precision == 'highest'`). -/
def mhcMixElem (ops : MhcOps) (d : Dims) (highestPrecision : Bool)
    (g : Fin d.hcHidden → ℝ) (fnHi fnMid fnLo : Fin d.hcMult3 → Fin d.hcHidden → ℝ)
    (n : Fin d.hcMult3) : ℝ :=
  let acc0 := ops.dot d.tb d.hcHidden d.hcMult3 g (fnHi n)
  if highestPrecision then
    ops.add (ops.add acc0 (ops.dot d.tb d.hcHidden d.hcMult3 g (fnMid n)))
      (ops.dot d.tb d.hcHidden d.hcMult3 g (fnLo n))
  else
    acc0

/-- Output 2 (`sqrsum`, `baseline.py:303-305`): row sum of squares of `g_bf.astype(jnp.float32)`. -/
def mhcSqrsumElem (ops : MhcOps) (d : Dims) (g : Fin d.hcHidden → ℝ) : ℝ :=
  ops.rowSumSq d.tb d.hcHidden fun k => ops.casts.toF32 (g k)

/-- In-block `pre_mix` gate for one stream (`baseline.py:317-318`):
`sigmoid((mix * rsqrt(sqr / (m * h) + rms_eps)) * sc0 + hb_i) + hc_pre_eps`. -/
def mhcPreMixElem (ops : MhcOps) (d : Dims) (rmsEps hcPreEps : ℝ)
    (mix sqr sc0 hbi : ℝ) : ℝ :=
  let invRms := ops.rsqrt (ops.add (ops.div sqr ((d.hcHidden : ℕ) : ℝ)) rmsEps)
  let scaled := ops.mul mix invRms
  ops.add (ops.sigmoid (ops.add (ops.mul scaled sc0) hbi)) hcPreEps

/-- Stream collapse (`baseline.py:319-322`): start from `pre_mix[0] * gf[0, c]`, fold
`lay ← mulAdd lay pre_mix[i] gf[i * h + c]` over `i = 1 .. hcMult - 1`, then cast to bf16. -/
def mhcCollapseElem (ops : MhcOps) (d : Dims) (hm : 0 < d.hcMult)
    (preMix : Fin d.hcMult → ℝ) (gf : Fin d.hcHidden → ℝ) (c : Fin d.hiddenSize) : ℝ :=
  let init := ops.mul (preMix ⟨0, hm⟩) (gf ⟨0 * d.hiddenSize + c.val, tile_lt hm c.isLt⟩)
  let lay := (List.finRange d.hcMult).tail.foldl
    (fun a i => ops.mulAdd a (preMix i) (gf ⟨i.val * d.hiddenSize + c.val, tile_lt i.isLt c.isLt⟩))
    init
  ops.casts.toBf16 lay

/-- Output 3 (`layer2d`, `baseline.py:316-322`): in-block `pre_mix` computation from `mixes`,
`sqrsum`, `sc2d[0, 0]`, `hb2d[0, :hcMult]`, followed by stream collapse against `g_bf.astype(f32)`
and cast to bf16. -/
def mhcLayerElem (ops : MhcOps) (d : Dims) (hm : 0 < d.hcMult) (hle : d.hcMult ≤ d.hcMult3)
    (highestPrecision : Bool) (rmsEps hcPreEps : ℝ)
    (x : Fin d.hiddenSize → ℝ) (res : Fin d.hcHidden → ℝ)
    (post : Fin d.hcMult → ℝ) (comb : Fin (d.hcMult * d.hcMult) → ℝ)
    (fnHi fnMid fnLo : Fin d.hcMult3 → Fin d.hcHidden → ℝ)
    (sc0 : ℝ) (hb : Fin d.hcMult3 → ℝ) (c : Fin d.hiddenSize) : ℝ :=
  let g := mhcNewResRow ops d x res post comb
  let sqr := mhcSqrsumElem ops d g
  let preMix : Fin d.hcMult → ℝ := fun i =>
    let idx : Fin d.hcMult3 := ⟨i.val, lt_of_lt_of_le i.isLt hle⟩
    mhcPreMixElem ops d rmsEps hcPreEps
      (mhcMixElem ops d highestPrecision g fnHi fnMid fnLo idx) sqr sc0 (hb idx)
  mhcCollapseElem ops d hm preMix (fun k => ops.casts.toF32 (g k)) c

/-! ### The `pallas_call` -/

/-- Whole-array resident `BlockSpec` (`pl.BlockSpec((rows, cols), lambda i: (0, 0))`,
`baseline.py:406,425-426`). -/
def residentSpec (rows cols : ℕ) : BlockSpec :=
  { blockShape := [rows, cols], indexMap := fun _ _ => [0, 0] }

/-- `pallas_call` grid and block specs of `fused_post_pre_mixes` (`baseline.py:406-445`):
1-D parallel token grid `(padded_tokens // tb,)`, 4 per-token inputs, 5 resident inputs,
4 per-token outputs, no scratch, no scalar prefetch, no aliases. -/
def gridSpec (d : Dims) (b : Bufs) : GridSpec :=
  { grid := [d.paddedTokens / d.tb]
    inSpecs :=
      [ (⟨b.xBuf, [d.paddedTokens, d.hiddenSize]⟩, rowBlockSpec d.tb d.hiddenSize),
        (⟨b.resBuf, [d.paddedTokens, d.hcHidden]⟩, rowBlockSpec d.tb d.hcHidden),
        (⟨b.postBuf, [d.paddedTokens, d.hcMult]⟩, rowBlockSpec d.tb d.hcMult),
        (⟨b.combBuf, [d.paddedTokens, d.hcMult * d.hcMult]⟩,
          rowBlockSpec d.tb (d.hcMult * d.hcMult)),
        (⟨b.fnHiBuf, [d.hcMult3, d.hcHidden]⟩, residentSpec d.hcMult3 d.hcHidden),
        (⟨b.fnMidBuf, [d.hcMult3, d.hcHidden]⟩, residentSpec d.hcMult3 d.hcHidden),
        (⟨b.fnLoBuf, [d.hcMult3, d.hcHidden]⟩, residentSpec d.hcMult3 d.hcHidden),
        (⟨b.scBuf, [1, 3]⟩, residentSpec 1 3),
        (⟨b.hbBuf, [1, d.hcMult3]⟩, residentSpec 1 d.hcMult3) ]
    outSpecs :=
      [ (⟨b.newResBuf, [d.paddedTokens, d.hcHidden]⟩, rowBlockSpec d.tb d.hcHidden),
        (⟨b.mixesBuf, [d.paddedTokens, d.hcMult3]⟩, rowBlockSpec d.tb d.hcMult3),
        (⟨b.sqrsumBuf, [d.paddedTokens, 1]⟩, rowBlockSpec d.tb 1),
        (⟨b.layerBuf, [d.paddedTokens, d.hiddenSize]⟩, rowBlockSpec d.tb d.hiddenSize) ]
    dimSemantics := [.parallel] }

/-- Pallas body of `_fused_kernel` (`baseline.py:236-322`): for each token row `r` in the block,
recombine streams into `newres_ref` (`g_bf`), run the 3-pass or 1-pass `dot_general` into
`mixes_ref`, compute the row sum of squares into `sqrsum_ref`, and compute the in-block `pre_mix`
gates and stream collapse into `layer_ref`. -/
def body (ops : MhcOps) (d : Dims) (highestPrecision : Bool) (rmsEps hcPreEps : ℝ) : Body :=
  fun _ _ ins _ =>
    let xBlk := ins.getD 0 fun _ => 0
    let resBlk := ins.getD 1 fun _ => 0
    let postBlk := ins.getD 2 fun _ => 0
    let combBlk := ins.getD 3 fun _ => 0
    let fnHiBlk := ins.getD 4 fun _ => 0
    let fnMidBlk := ins.getD 5 fun _ => 0
    let fnLoBlk := ins.getD 6 fun _ => 0
    let scBlk := ins.getD 7 fun _ => 0
    let hbBlk := ins.getD 8 fun _ => 0
    let fnHi : Fin d.hcMult3 → Fin d.hcHidden → ℝ := fun n k => fnHiBlk [n.val, k.val]
    let fnMid : Fin d.hcMult3 → Fin d.hcHidden → ℝ := fun n k => fnMidBlk [n.val, k.val]
    let fnLo : Fin d.hcMult3 → Fin d.hcHidden → ℝ := fun n k => fnLoBlk [n.val, k.val]
    let sc0 : ℝ := scBlk [0, 0]
    let hbRow : Fin d.hcMult3 → ℝ := fun n => hbBlk [0, n.val]
    let gRow (r : ℕ) : Fin d.hcHidden → ℝ :=
      mhcNewResRow ops d
        (fun c => xBlk [r, c.val])
        (fun k => resBlk [r, k.val])
        (fun j => postBlk [r, j.val])
        (fun k => combBlk [r, k.val])
    [ fun loc =>
        if hk : loc.getD 1 0 < d.hcHidden then
          gRow (loc.getD 0 0) ⟨loc.getD 1 0, hk⟩
        else 0,
      fun loc =>
        if hn : loc.getD 1 0 < d.hcMult3 then
          mhcMixElem ops d highestPrecision (gRow (loc.getD 0 0)) fnHi fnMid fnLo
            ⟨loc.getD 1 0, hn⟩
        else 0,
      fun loc =>
        mhcSqrsumElem ops d (gRow (loc.getD 0 0)),
      fun loc =>
        if hc : loc.getD 1 0 < d.hiddenSize then
          if hvalid : 0 < d.hcMult ∧ d.hcMult ≤ d.hcMult3 then
            mhcLayerElem ops d hvalid.1 hvalid.2 highestPrecision rmsEps hcPreEps
              (fun c => xBlk [loc.getD 0 0, c.val])
              (fun k => resBlk [loc.getD 0 0, k.val])
              (fun j => postBlk [loc.getD 0 0, j.val])
              (fun k => combBlk [loc.getD 0 0, k.val])
              fnHi fnMid fnLo sc0 hbRow ⟨loc.getD 1 0, hc⟩
          else 0
        else 0 ]

/-- Pallas semantics of `fused_post_pre_mixes` (`none` on undefined behaviour). -/
noncomputable def jaxbenchMhcRun (ops : MhcOps) (d : Dims) (highestPrecision : Bool)
    (rmsEps hcPreEps : ℝ) (b : Bufs) : (ℕ → ℝ) → Mem → Option Mem :=
  pallasCall (gridSpec d b) (body ops d highestPrecision rmsEps hcPreEps)

/-! ### `WellDefined`, `StoreOnly`, and block-read helpers -/

private theorem mem_inSpecs_buf {d : Dims} {b : Bufs} {p : ArrayDesc × BlockSpec}
    (hp : p ∈ (gridSpec d b).inSpecs) : p.1.buf ∈ b.inList := by
  simp only [gridSpec, List.mem_cons, List.not_mem_nil, or_false] at hp
  rcases hp with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;>
    simp [Bufs.inList]

private theorem mem_outSpecs_buf {d : Dims} {b : Bufs} {p : ArrayDesc × BlockSpec}
    (hp : p ∈ (gridSpec d b).outSpecs) : p.1.buf ∈ b.outList := by
  simp only [gridSpec, List.mem_cons, List.not_mem_nil, or_false] at hp
  rcases hp with rfl | rfl | rfl | rfl <;>
    simp [Bufs.outList]

private theorem not_overlap_rowBlock {buf : BufId} {M W rows i₁ i₂ : ℕ}
    (hrows : 0 < rows) (hW : 0 < W) (hne : i₁ ≠ i₂) :
    ¬ blocksOverlap ⟨buf, [M, W]⟩ [rows, W] [i₁, 0] ⟨buf, [M, W]⟩ [rows, W] [i₂, 0] := by
  rintro ⟨_, a, ha₁, ha₂⟩
  have hlt : a < M * W := by
    simp only [addrInBlock, Bool.and_eq_true, decide_eq_true_eq, List.prod_cons,
      List.prod_nil, mul_one] at ha₁
    exact ha₁.1
  have hr : a / W < M := (Nat.div_lt_iff_lt_mul hW).mpr hlt
  have hc : a % W < W := Nat.mod_lt a hW
  have haeq : (a / W) * W + a % W = a := by
    rw [Nat.mul_comm]
    exact Nat.div_add_mod a W
  rw [← haeq, addrInBlock_rowBlock hrows hr hc, decide_eq_true_eq] at ha₁ ha₂
  exact hne (ha₁.trans ha₂.symm)

/-- Under valid dimensions and disjoint output buffers, `fused_post_pre_mixes` is well defined
(`GridSpec.WellDefined`), including race-freedom of its `parallel` token grid. -/
theorem wellDefined (ops : MhcOps) (d : Dims) (hd : d.Valid)
    (highestPrecision : Bool) (rmsEps hcPreEps : ℝ)
    (b : Bufs) (hb : b.Disjoint) (m0 : Mem) :
    (gridSpec d b).WellDefined (body ops d highestPrecision rmsEps hcPreEps) m0 := by
  have hlen : (gridPoints [d.paddedTokens / d.tb]).length = d.paddedTokens / d.tb := by
    simp [gridPoints_length]
  have htb : 0 < d.tb := hd.tb_pos
  have hm : 0 < d.hcMult := hd.hcMult_pos
  have hh : 0 < d.hiddenSize := hd.hiddenSize_pos
  have hH : 0 < d.hcHidden := hd.hcHidden_pos
  have hM2 : 0 < d.hcMult * d.hcMult := hd.hcMultSq_pos
  have hM3 : 0 < d.hcMult3 := hd.hcMult3_pos
  constructor
  · intro x hx
    simp only [gridSpec, List.mem_singleton] at hx
    subst hx
    exact hd.grid_pos
  · intro p hp
    simp only [gridSpec, List.cons_append, List.nil_append, List.mem_cons, List.not_mem_nil,
      or_false] at hp
    rcases hp with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;>
      simp [rowBlockSpec, residentSpec, htb, hh, hH, hm, hM2, hM3]
  · intro j hj p hp
    simp only [gridSpec, hlen] at hj
    have hjz : (j : ℤ) * d.tb < d.paddedTokens := by exact_mod_cast hd.block_mul_lt hj
    simp only [gridSpec, List.cons_append, List.nil_append, List.mem_cons, List.not_mem_nil,
      or_false] at hp
    rcases hp with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;>
      simp only [GridSpec.idxAt, gridSpec, gridPoints_one_getD _ j hj,
        rowBlockSpec, residentSpec] <;>
      simp [blockOk, htb, hh, hH, hm, hM2, hM3, hjz]
  · intro p hp
    simp only [gridSpec, List.mem_cons, List.not_mem_nil, or_false] at hp
    rcases hp with rfl | rfl | rfl | rfl <;>
      (rw [show (gridPoints (gridSpec d b).grid).length = d.paddedTokens / d.tb from hlen]
       exact noRevisit_rowBlock (d.paddedTokens / d.tb) d.tb _ ((gridSpec d b).scalarPrefetch m0))
  · intro _ _ _ _
    rfl
  · intro _ _ _ _ i hi o ho hov
    exact hb.out_in_disj o.1.buf (mem_outSpecs_buf ho) i.1.buf (mem_inSpecs_buf hi) hov.1.symm
  · exact GridSpec.AliasesValid.of_empty rfl hb.outs_nodup
      (fun inp hinp outp houtp =>
        (hb.out_in_disj outp.1.buf (mem_outSpecs_buf houtp) inp.1.buf (mem_inSpecs_buf hinp)).symm)
      (by simp [gridSpec])
  · rfl
  · rfl
  · intro pg₁ h₁ pg₂ h₂ hne _ _ _ _ o₁ ho₁ o₂ ho₂ hov
    simp only [gridSpec, GridSpec.parGrid, GridSpec.numParallel, List.takeWhile,
      DimSemantics.isParallel, List.length_cons, List.length_nil, List.take_succ_cons,
      List.take_zero, gridPoints_one, List.mem_map, List.mem_range] at h₁ h₂
    obtain ⟨i₁, _, rfl⟩ := h₁
    obtain ⟨i₂, _, rfl⟩ := h₂
    have hi : i₁ ≠ i₂ := fun h => hne (congrArg (fun x => [x]) h)
    have hnd := hb.outs_nodup
    simp only [Bufs.outList, List.nodup_cons, List.mem_cons, List.not_mem_nil, or_false,
      not_or, List.nodup_nil, and_true] at hnd
    obtain ⟨⟨h01, h02, h03⟩, ⟨h12, h13⟩, h23, -⟩ := hnd
    simp only [gridSpec, List.mem_cons, List.not_mem_nil, or_false] at ho₁ ho₂
    rcases ho₁ with rfl | rfl | rfl | rfl <;> rcases ho₂ with rfl | rfl | rfl | rfl
    · exact not_overlap_rowBlock htb hH hi
        (by simpa [BlockSpec.blockIdx, rowBlockSpec] using hov)
    · exact h01 hov.1
    · exact h02 hov.1
    · exact h03 hov.1
    · exact h01 hov.1.symm
    · exact not_overlap_rowBlock htb hM3 hi
        (by simpa [BlockSpec.blockIdx, rowBlockSpec] using hov)
    · exact h12 hov.1
    · exact h13 hov.1
    · exact h02 hov.1.symm
    · exact h12 hov.1.symm
    · exact not_overlap_rowBlock htb Nat.one_pos hi
        (by simpa [BlockSpec.blockIdx, rowBlockSpec] using hov)
    · exact h23 hov.1
    · exact h03 hov.1.symm
    · exact h13 hov.1.symm
    · exact h23 hov.1.symm
    · exact not_overlap_rowBlock htb hh hi
        (by simpa [BlockSpec.blockIdx, rowBlockSpec] using hov)
  · intro _ _ _ _ _ _ _ _ _ i hi o ho hov
    exact hb.out_in_disj o.1.buf (mem_outSpecs_buf ho) i.1.buf (mem_inSpecs_buf hi) hov.1.symm
  · intro _ _ _ _ _ _ _ _ _ _ _ _
    rfl

/-- `fused_post_pre_mixes` is `StoreOnly`: four distinct output buffers disjoint from all nine
inputs, and a body that overwrites every output block from scratch. -/
theorem storeOnly (ops : MhcOps) (d : Dims) (highestPrecision : Bool) (rmsEps hcPreEps : ℝ)
    (b : Bufs) (hb : b.Disjoint) :
    StoreOnly (gridSpec d b) (body ops d highestPrecision rmsEps hcPreEps) where
  outs_nodup := hb.outs_nodup
  ins_disjoint := fun p hp o ho =>
    (hb.out_in_disj o.1.buf (mem_outSpecs_buf ho) p.1.buf (mem_inSpecs_buf hp)).symm
  ignores_prev := fun _ _ _ _ => rfl

private theorem read_out_row (ops : MhcOps) (d : Dims) (hd : d.Valid)
    (highestPrecision : Bool) (rmsEps hcPreEps : ℝ) (b : Bufs) (hb : b.Disjoint)
    (junk : ℕ → ℝ) (m0 : Mem) (q : ℕ) (oBuf : BufId) (W : ℕ)
    (hq : (gridSpec d b).outSpecs[q]? = some (⟨oBuf, [d.paddedTokens, W]⟩, rowBlockSpec d.tb W))
    (t : Fin d.paddedTokens) (c : Fin W) :
    (pallasExec (gridSpec d b) (body ops d highestPrecision rmsEps hcPreEps) junk m0).read oBuf
        (t.val * W + c.val) =
      outVal (gridSpec d b) (body ops d highestPrecision rmsEps hcPreEps) junk m0 q
        [t.val / d.tb] [t.val - t.val / d.tb * d.tb, c.val] := by
  set gs := gridSpec d b with hgs
  set bd := body ops d highestPrecision rmsEps hcPreEps
  rw [pallasExec_read_out gs bd junk m0 (storeOnly ops d highestPrecision rmsEps hcPreEps b hb)
    q (⟨oBuf, [d.paddedTokens, W]⟩, rowBlockSpec d.tb W) hq (t.val * W + c.val)]
  obtain ⟨l₁, l₂, hsplit, hl₂⟩ :=
    range_split (d.paddedTokens / d.tb) (t.val / d.tb) (hd.div_lt_grid t.isLt)
  simp only [seqOut, hgs, gridSpec, gridPoints_one, List.foldl_map, hsplit]
  have hidx : ∀ (i : ℕ) (sc : ℕ → ℤ), (rowBlockSpec d.tb W).blockIdx [i] sc = [i, 0] := by
    intro i _
    simp [BlockSpec.blockIdx, rowBlockSpec]
  simp only [hidx]
  refine (foldl_storeBlock_read_last ⟨oBuf, [d.paddedTokens, W]⟩ [d.tb, W] (fun i => [i, 0])
    (fun i => outVal gs bd junk m0 q [i]) (t.val * W + c.val) l₁ l₂ (t.val / d.tb) _
    (by rw [addrInBlock_rowBlock hd.tb_pos t.isLt c.isLt]; simp)
    (by
      intro y hy
      rw [addrInBlock_rowBlock hd.tb_pos t.isLt c.isLt]
      have := (hl₂ y hy).1
      simp only [decide_eq_false_iff_not]
      omega)).trans ?_
  rw [unflatCoord_two d.paddedTokens W t.val c.val c.isLt]
  simp only [localCoord, zero_mul, Nat.sub_zero]
  rfl

private theorem read_in_row (d : Dims) (hd : d.Valid) (b : Bufs) (junk : ℕ → ℝ) (m0 : Mem)
    (idx : ℕ) (buf : BufId) (W : ℕ)
    (hp : (gridSpec d b).inSpecs[idx]? = some (⟨buf, [d.paddedTokens, W]⟩, rowBlockSpec d.tb W))
    (t : Fin d.paddedTokens) (c : Fin W) :
    (loadIns (gridSpec d b) junk m0 [t.val / d.tb]).getD idx (fun _ => 0)
        [t.val - t.val / d.tb * d.tb, c.val] =
      m0.read buf (t.val * W + c.val) := by
  rw [loadIns_getD (gridSpec d b) junk m0 _ idx _ hp]
  have hidx : (rowBlockSpec d.tb W).blockIdx [t.val / d.tb] ((gridSpec d b).scalarPrefetch m0) =
      [t.val / d.tb, 0] := by
    simp only [BlockSpec.blockIdx, rowBlockSpec, List.getD_cons_zero, List.map_cons, List.map_nil,
      Int.toNat_natCast, Int.toNat_zero]
  rw [hidx]
  exact loadBlock_rowBlock_eq hd.tb_pos t.isLt c.isLt le_rfl _ m0

private theorem read_in_resident (d : Dims) (b : Bufs) (junk : ℕ → ℝ) (m0 : Mem)
    (g : List ℕ) (idx : ℕ) (buf : BufId) (R W : ℕ)
    (hp : (gridSpec d b).inSpecs[idx]? = some (⟨buf, [R, W]⟩, residentSpec R W))
    (r : Fin R) (c : Fin W) :
    (loadIns (gridSpec d b) junk m0 g).getD idx (fun _ => 0) [r.val, c.val] =
      m0.read buf (r.val * W + c.val) := by
  rw [loadIns_getD (gridSpec d b) junk m0 g idx _ hp]
  rw [loadBlock_eq_of_inBounds]
  · simp [residentSpec, BlockSpec.blockIdx, globalCoord, flatCoord]
  · simp [residentSpec, inBounds, r.isLt, c.isLt]
  · simp [residentSpec, BlockSpec.blockIdx, globalCoord, inBounds, r.isLt, c.isLt]

/-! ### Headline correctness and token-independence theorems -/

/-- End-to-end correctness of `fused_post_pre_mixes` (`baseline.py:236-448`): for all valid
dimensions and output buffers distinct from each other and from every input, the `pallas_call` is
defined; for every token row `t < paddedTokens`, each of the four outputs (`new_res`, `mixes`,
`sqrsum`, `layer2d`) equals its per-token specification applied to row `t` of the per-token inputs
and the resident inputs; and nothing outside the four output buffers changes. -/
theorem jaxbenchMhc_correct (ops : MhcOps) (d : Dims) (hd : d.Valid)
    (highestPrecision : Bool) (rmsEps hcPreEps : ℝ)
    (b : Bufs) (hb : b.Disjoint) (junk : ℕ → ℝ) (m0 : Mem) :
    ∃ m', jaxbenchMhcRun ops d highestPrecision rmsEps hcPreEps b junk m0 = some m' ∧
      (∀ t : Fin d.paddedTokens,
        let x : Fin d.hiddenSize → ℝ := fun c => m0.read b.xBuf (t.val * d.hiddenSize + c.val)
        let res : Fin d.hcHidden → ℝ := fun k => m0.read b.resBuf (t.val * d.hcHidden + k.val)
        let post : Fin d.hcMult → ℝ := fun j => m0.read b.postBuf (t.val * d.hcMult + j.val)
        let comb : Fin (d.hcMult * d.hcMult) → ℝ :=
          fun k => m0.read b.combBuf (t.val * (d.hcMult * d.hcMult) + k.val)
        let fnHi : Fin d.hcMult3 → Fin d.hcHidden → ℝ :=
          fun n k => m0.read b.fnHiBuf (n.val * d.hcHidden + k.val)
        let fnMid : Fin d.hcMult3 → Fin d.hcHidden → ℝ :=
          fun n k => m0.read b.fnMidBuf (n.val * d.hcHidden + k.val)
        let fnLo : Fin d.hcMult3 → Fin d.hcHidden → ℝ :=
          fun n k => m0.read b.fnLoBuf (n.val * d.hcHidden + k.val)
        let sc0 : ℝ := m0.read b.scBuf 0
        let hbRow : Fin d.hcMult3 → ℝ := fun n => m0.read b.hbBuf n.val
        let g := mhcNewResRow ops d x res post comb
        (∀ k : Fin d.hcHidden,
          m'.read b.newResBuf (t.val * d.hcHidden + k.val) = g k) ∧
        (∀ n : Fin d.hcMult3,
          m'.read b.mixesBuf (t.val * d.hcMult3 + n.val) =
            mhcMixElem ops d highestPrecision g fnHi fnMid fnLo n) ∧
        (m'.read b.sqrsumBuf t.val = mhcSqrsumElem ops d g) ∧
        (∀ c : Fin d.hiddenSize,
          m'.read b.layerBuf (t.val * d.hiddenSize + c.val) =
            mhcLayerElem ops d hd.hcMult_pos hd.hcMult_le_hcMult3 highestPrecision
              rmsEps hcPreEps x res post comb fnHi fnMid fnLo sc0 hbRow c)) ∧
      Mem.agreeOutside b.outFootprint m0 m' := by
  refine ⟨pallasExec (gridSpec d b) (body ops d highestPrecision rmsEps hcPreEps) junk m0,
    pallasCall_of_wellDefined _ (wellDefined ops d hd highestPrecision rmsEps hcPreEps b hb m0),
    ?_, ?_⟩
  · intro t
    have hx : (fun c : Fin d.hiddenSize =>
        (loadIns (gridSpec d b) junk m0 [t.val / d.tb]).getD 0 (fun _ => 0)
          [t.val - t.val / d.tb * d.tb, c.val]) =
        fun c => m0.read b.xBuf (t.val * d.hiddenSize + c.val) :=
      funext fun c => read_in_row d hd b junk m0 0 b.xBuf d.hiddenSize (by simp [gridSpec]) t c
    have hres : (fun k : Fin d.hcHidden =>
        (loadIns (gridSpec d b) junk m0 [t.val / d.tb]).getD 1 (fun _ => 0)
          [t.val - t.val / d.tb * d.tb, k.val]) =
        fun k => m0.read b.resBuf (t.val * d.hcHidden + k.val) :=
      funext fun k => read_in_row d hd b junk m0 1 b.resBuf d.hcHidden (by simp [gridSpec]) t k
    have hpost : (fun j : Fin d.hcMult =>
        (loadIns (gridSpec d b) junk m0 [t.val / d.tb]).getD 2 (fun _ => 0)
          [t.val - t.val / d.tb * d.tb, j.val]) =
        fun j => m0.read b.postBuf (t.val * d.hcMult + j.val) :=
      funext fun j => read_in_row d hd b junk m0 2 b.postBuf d.hcMult (by simp [gridSpec]) t j
    have hcomb : (fun k : Fin (d.hcMult * d.hcMult) =>
        (loadIns (gridSpec d b) junk m0 [t.val / d.tb]).getD 3 (fun _ => 0)
          [t.val - t.val / d.tb * d.tb, k.val]) =
        fun k => m0.read b.combBuf (t.val * (d.hcMult * d.hcMult) + k.val) :=
      funext fun k =>
        read_in_row d hd b junk m0 3 b.combBuf (d.hcMult * d.hcMult) (by simp [gridSpec]) t k
    have hfnHi : (fun (n : Fin d.hcMult3) (k : Fin d.hcHidden) =>
        (loadIns (gridSpec d b) junk m0 [t.val / d.tb]).getD 4 (fun _ => 0) [n.val, k.val]) =
        fun n k => m0.read b.fnHiBuf (n.val * d.hcHidden + k.val) :=
      funext fun n => funext fun k =>
        read_in_resident d b junk m0 [t.val / d.tb] 4 b.fnHiBuf d.hcMult3 d.hcHidden
          (by simp [gridSpec]) n k
    have hfnMid : (fun (n : Fin d.hcMult3) (k : Fin d.hcHidden) =>
        (loadIns (gridSpec d b) junk m0 [t.val / d.tb]).getD 5 (fun _ => 0) [n.val, k.val]) =
        fun n k => m0.read b.fnMidBuf (n.val * d.hcHidden + k.val) :=
      funext fun n => funext fun k =>
        read_in_resident d b junk m0 [t.val / d.tb] 5 b.fnMidBuf d.hcMult3 d.hcHidden
          (by simp [gridSpec]) n k
    have hfnLo : (fun (n : Fin d.hcMult3) (k : Fin d.hcHidden) =>
        (loadIns (gridSpec d b) junk m0 [t.val / d.tb]).getD 6 (fun _ => 0) [n.val, k.val]) =
        fun n k => m0.read b.fnLoBuf (n.val * d.hcHidden + k.val) :=
      funext fun n => funext fun k =>
        read_in_resident d b junk m0 [t.val / d.tb] 6 b.fnLoBuf d.hcMult3 d.hcHidden
          (by simp [gridSpec]) n k
    have hsc : (loadIns (gridSpec d b) junk m0 [t.val / d.tb]).getD 7 (fun _ => 0) [0, 0] =
        m0.read b.scBuf 0 := by
      simpa using read_in_resident d b junk m0 [t.val / d.tb] 7 b.scBuf 1 3 (by simp [gridSpec])
        ⟨0, Nat.one_pos⟩ ⟨0, by decide⟩
    have hhb : (fun n : Fin d.hcMult3 =>
        (loadIns (gridSpec d b) junk m0 [t.val / d.tb]).getD 8 (fun _ => 0) [0, n.val]) =
        fun n => m0.read b.hbBuf n.val := by
      funext n
      simpa using read_in_resident d b junk m0 [t.val / d.tb] 8 b.hbBuf 1 d.hcMult3
        (by simp [gridSpec]) ⟨0, Nat.one_pos⟩ n
    refine ⟨?_, ?_, ?_, ?_⟩
    · intro k
      rw [read_out_row ops d hd highestPrecision rmsEps hcPreEps b hb junk m0 0 b.newResBuf
        d.hcHidden (by simp [gridSpec]) t k]
      simp only [outVal, body, List.getD_cons_zero, List.getD_cons_succ, k.isLt, ↓reduceDIte,
        Fin.eta, hx, hres, hpost, hcomb]
    · intro n
      rw [read_out_row ops d hd highestPrecision rmsEps hcPreEps b hb junk m0 1 b.mixesBuf
        d.hcMult3 (by simp [gridSpec]) t n]
      simp only [outVal, body, List.getD_cons_zero, List.getD_cons_succ, n.isLt, ↓reduceDIte,
        Fin.eta, hx, hres, hpost, hcomb, hfnHi, hfnMid, hfnLo]
    · have hsq := read_out_row ops d hd highestPrecision rmsEps hcPreEps b hb junk m0 2 b.sqrsumBuf
        1 (by simp [gridSpec]) t ⟨0, Nat.one_pos⟩
      simp only [mul_one, add_zero] at hsq
      rw [hsq]
      simp only [outVal, body, List.getD_cons_zero, List.getD_cons_succ,
        hx, hres, hpost, hcomb]
    · intro c
      rw [read_out_row ops d hd highestPrecision rmsEps hcPreEps b hb junk m0 3 b.layerBuf
        d.hiddenSize (by simp [gridSpec]) t c]
      simp only [outVal, body, List.getD_cons_zero, List.getD_cons_succ, c.isLt, hd.hcMult_pos,
        hd.hcMult_le_hcMult3, and_self, ↓reduceDIte, Fin.eta, hx, hres, hpost, hcomb,
        hfnHi, hfnMid, hfnLo, hsc, hhb]
  · refine Mem.agreeOutside_mono ?_
      (pallasExec_agreeOutside_outBufs (gridSpec d b) (body ops d highestPrecision rmsEps hcPreEps)
        junk m0)
    rintro ⟨_, _⟩ ⟨x, hx', hbuf⟩
    simp only [gridSpec, List.mem_cons, List.not_mem_nil, or_false] at hx'
    rcases hx' with rfl | rfl | rfl | rfl
    · exact Or.inl (Or.inl (Or.inl hbuf.symm))
    · exact Or.inl (Or.inl (Or.inr hbuf.symm))
    · exact Or.inl (Or.inr hbuf.symm)
    · exact Or.inr hbuf.symm

/-- Fixed-shape token independence (bit for bit under the `MhcOps` hardware assumptions): at one
compiled shape `d`, all four output rows of token `t` depend only on token `t`'s rows of the four
per-token inputs (`x2d`, `res2d`, `post2d`, `comb2d`) and on the resident inputs (`fn_hi`,
`fn_mid`, `fn_lo`, `sc2d[0, 0]`, `hb2d`), independent of junk and of every other token's inputs. -/
theorem jaxbenchMhc_token_independent (ops : MhcOps) {d : Dims} (hd : d.Valid)
    (highestPrecision : Bool) (rmsEps hcPreEps : ℝ)
    {b b' : Bufs} (hb : b.Disjoint) (hb' : b'.Disjoint)
    {junk junk' : ℕ → ℝ} {m0 m0' m₁ m₂ : Mem}
    (h₁ : jaxbenchMhcRun ops d highestPrecision rmsEps hcPreEps b junk m0 = some m₁)
    (h₂ : jaxbenchMhcRun ops d highestPrecision rmsEps hcPreEps b' junk' m0' = some m₂)
    (t t' : Fin d.paddedTokens)
    (hx : ∀ c : Fin d.hiddenSize,
      m0.read b.xBuf (t.val * d.hiddenSize + c.val) =
        m0'.read b'.xBuf (t'.val * d.hiddenSize + c.val))
    (hres : ∀ k : Fin d.hcHidden,
      m0.read b.resBuf (t.val * d.hcHidden + k.val) =
        m0'.read b'.resBuf (t'.val * d.hcHidden + k.val))
    (hpost : ∀ j : Fin d.hcMult,
      m0.read b.postBuf (t.val * d.hcMult + j.val) =
        m0'.read b'.postBuf (t'.val * d.hcMult + j.val))
    (hcomb : ∀ k : Fin (d.hcMult * d.hcMult),
      m0.read b.combBuf (t.val * (d.hcMult * d.hcMult) + k.val) =
        m0'.read b'.combBuf (t'.val * (d.hcMult * d.hcMult) + k.val))
    (hfnHi : ∀ (n : Fin d.hcMult3) (k : Fin d.hcHidden),
      m0.read b.fnHiBuf (n.val * d.hcHidden + k.val) =
        m0'.read b'.fnHiBuf (n.val * d.hcHidden + k.val))
    (hfnMid : ∀ (n : Fin d.hcMult3) (k : Fin d.hcHidden),
      m0.read b.fnMidBuf (n.val * d.hcHidden + k.val) =
        m0'.read b'.fnMidBuf (n.val * d.hcHidden + k.val))
    (hfnLo : ∀ (n : Fin d.hcMult3) (k : Fin d.hcHidden),
      m0.read b.fnLoBuf (n.val * d.hcHidden + k.val) =
        m0'.read b'.fnLoBuf (n.val * d.hcHidden + k.val))
    (hsc : m0.read b.scBuf 0 = m0'.read b'.scBuf 0)
    (hhb : ∀ n : Fin d.hcMult3, m0.read b.hbBuf n.val = m0'.read b'.hbBuf n.val) :
    (∀ k : Fin d.hcHidden,
      m₁.read b.newResBuf (t.val * d.hcHidden + k.val) =
        m₂.read b'.newResBuf (t'.val * d.hcHidden + k.val)) ∧
    (∀ n : Fin d.hcMult3,
      m₁.read b.mixesBuf (t.val * d.hcMult3 + n.val) =
        m₂.read b'.mixesBuf (t'.val * d.hcMult3 + n.val)) ∧
    (m₁.read b.sqrsumBuf t.val = m₂.read b'.sqrsumBuf t'.val) ∧
    (∀ c : Fin d.hiddenSize,
      m₁.read b.layerBuf (t.val * d.hiddenSize + c.val) =
        m₂.read b'.layerBuf (t'.val * d.hiddenSize + c.val)) := by
  obtain ⟨n₁, e₁, v₁, -⟩ :=
    jaxbenchMhc_correct ops d hd highestPrecision rmsEps hcPreEps b hb junk m0
  obtain ⟨n₂, e₂, v₂, -⟩ :=
    jaxbenchMhc_correct ops d hd highestPrecision rmsEps hcPreEps b' hb' junk' m0'
  rw [e₁, Option.some.injEq] at h₁
  rw [e₂, Option.some.injEq] at h₂
  subst h₁ h₂
  obtain ⟨hnew₁, hmix₁, hsqr₁, hlay₁⟩ := v₁ t
  obtain ⟨hnew₂, hmix₂, hsqr₂, hlay₂⟩ := v₂ t'
  have ex : (fun c : Fin d.hiddenSize => m0.read b.xBuf (t.val * d.hiddenSize + c.val)) =
      fun c => m0'.read b'.xBuf (t'.val * d.hiddenSize + c.val) := funext hx
  have eres : (fun k : Fin d.hcHidden => m0.read b.resBuf (t.val * d.hcHidden + k.val)) =
      fun k => m0'.read b'.resBuf (t'.val * d.hcHidden + k.val) := funext hres
  have epost : (fun j : Fin d.hcMult => m0.read b.postBuf (t.val * d.hcMult + j.val)) =
      fun j => m0'.read b'.postBuf (t'.val * d.hcMult + j.val) := funext hpost
  have ecomb : (fun k : Fin (d.hcMult * d.hcMult) =>
      m0.read b.combBuf (t.val * (d.hcMult * d.hcMult) + k.val)) =
      fun k => m0'.read b'.combBuf (t'.val * (d.hcMult * d.hcMult) + k.val) := funext hcomb
  have efnHi : (fun (n : Fin d.hcMult3) (k : Fin d.hcHidden) =>
      m0.read b.fnHiBuf (n.val * d.hcHidden + k.val)) =
      fun n k => m0'.read b'.fnHiBuf (n.val * d.hcHidden + k.val) :=
    funext fun n => funext fun k => hfnHi n k
  have efnMid : (fun (n : Fin d.hcMult3) (k : Fin d.hcHidden) =>
      m0.read b.fnMidBuf (n.val * d.hcHidden + k.val)) =
      fun n k => m0'.read b'.fnMidBuf (n.val * d.hcHidden + k.val) :=
    funext fun n => funext fun k => hfnMid n k
  have efnLo : (fun (n : Fin d.hcMult3) (k : Fin d.hcHidden) =>
      m0.read b.fnLoBuf (n.val * d.hcHidden + k.val)) =
      fun n k => m0'.read b'.fnLoBuf (n.val * d.hcHidden + k.val) :=
    funext fun n => funext fun k => hfnLo n k
  have ehb : (fun n : Fin d.hcMult3 => m0.read b.hbBuf n.val) =
      fun n => m0'.read b'.hbBuf n.val := funext hhb
  refine ⟨fun k => ?_, fun n => ?_, ?_, fun c => ?_⟩
  · rw [hnew₁ k, hnew₂ k, ex, eres, epost, ecomb]
  · rw [hmix₁ n, hmix₂ n, ex, eres, epost, ecomb, efnHi, efnMid, efnLo]
  · rw [hsqr₁, hsqr₂, ex, eres, epost, ecomb]
  · rw [hlay₁ c, hlay₂ c, ex, eres, epost, ecomb, efnHi, efnMid, efnLo, hsc, ehb]

/-! ### Exact-arithmetic closed forms (`MhcOps.exact`) -/

private theorem foldl_add_eq {α : Type*} (f : α → ℝ) :
    ∀ (l : List α) (a : ℝ), l.foldl (fun acc x => acc + f x) a = a + (l.map f).sum
  | [], a => by simp
  | x :: xs, a => by
    simp only [List.foldl_cons, List.map_cons, List.sum_cons, foldl_add_eq f xs]
    ring

private theorem list_sum_map_finRange :
    ∀ {n : ℕ} (f : Fin n → ℝ), ((List.finRange n).map f).sum = ∑ i : Fin n, f i
  | 0, _ => by simp
  | n + 1, f => by
    rw [List.finRange_succ, List.map_cons, List.sum_cons, List.map_map, Fin.sum_univ_succ]
    exact congrArg (f 0 + ·) (list_sum_map_finRange (f ∘ Fin.succ))

private theorem foldl_add_finRange_tail {m : ℕ} (hm : 0 < m) (f : Fin m → ℝ) :
    (List.finRange m).tail.foldl (fun acc i => acc + f i) (f ⟨0, hm⟩) = ∑ i : Fin m, f i := by
  rcases m with _ | n
  · omega
  · rw [List.finRange_succ, List.tail_cons, foldl_add_eq, List.map_map, Fin.sum_univ_succ]
    exact congrArg (f 0 + ·) (list_sum_map_finRange (f ∘ Fin.succ))

/-- Under exact arithmetic, stream `j` of the new residual at hidden coordinate `c` is
`post[j] * x[c] + ∑ i, comb[i * hcMult + j] * old_i[c]`. -/
theorem jaxbenchMhcStream_exact (d : Dims)
    (x : Fin d.hiddenSize → ℝ) (res : Fin d.hcHidden → ℝ)
    (post : Fin d.hcMult → ℝ) (comb : Fin (d.hcMult * d.hcMult) → ℝ)
    (j : Fin d.hcMult) (c : Fin d.hiddenSize) :
    mhcNewResRow MhcOps.exact d x res post comb
        ⟨j.val * d.hiddenSize + c.val, tile_lt j.isLt c.isLt⟩ =
      post j * x c +
        ∑ i : Fin d.hcMult,
          comb ⟨i.val * d.hcMult + j.val, tile_lt i.isLt j.isLt⟩ *
            res ⟨i.val * d.hiddenSize + c.val, tile_lt i.isLt c.isLt⟩ := by
  rw [mhcNewResRow_at_stream]
  simp only [mhcStreamElem, MhcOps.exact, CastOps.exact, id]
  rw [foldl_add_eq, list_sum_map_finRange]

/-- Under exact arithmetic, `sqrsum` is the sum of squares of the concatenated new streams. -/
theorem jaxbenchMhcSqrsum_exact (d : Dims) (g : Fin d.hcHidden → ℝ) :
    mhcSqrsumElem MhcOps.exact d g = ∑ k : Fin d.hcHidden, g k ^ 2 := by
  simp only [mhcSqrsumElem, MhcOps.exact, CastOps.exact, id, sq]

/-- Under exact arithmetic, `mixes[n]` is the dot product of the concatenated new streams with
`fn[n] = fn_hi[n] + fn_mid[n] + fn_lo[n]` in three-pass (`highestPrecision = true`) mode, or with
`fn_hi[n]` alone when `highestPrecision = false`. -/
theorem jaxbenchMhcMix_exact (d : Dims) (highestPrecision : Bool)
    (g : Fin d.hcHidden → ℝ)
    (fnHi fnMid fnLo : Fin d.hcMult3 → Fin d.hcHidden → ℝ)
    (n : Fin d.hcMult3) :
    mhcMixElem MhcOps.exact d highestPrecision g fnHi fnMid fnLo n =
      ∑ k : Fin d.hcHidden,
        g k * (if highestPrecision then fnHi n k + fnMid n k + fnLo n k else fnHi n k) := by
  cases highestPrecision with
  | false =>
    simp [mhcMixElem, MhcOps.exact]
  | true =>
    simp only [mhcMixElem, MhcOps.exact, ↓reduceIte]
    rw [← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun _ _ => ?_
    ring

/-- Under exact arithmetic, `layer2d[c]` is the pre-gate weighted sum
`∑ i, pre_mix[i] * g[i * hiddenSize + c]`, where `pre_mix[i]` matches `mhc_pre_gates`
(`baseline.py:182-185,317-322`). -/
theorem jaxbenchMhcLayer_exact (d : Dims) (hm : 0 < d.hcMult) (hle : d.hcMult ≤ d.hcMult3)
    (highestPrecision : Bool) (rmsEps hcPreEps : ℝ)
    (x : Fin d.hiddenSize → ℝ) (res : Fin d.hcHidden → ℝ)
    (post : Fin d.hcMult → ℝ) (comb : Fin (d.hcMult * d.hcMult) → ℝ)
    (fnHi fnMid fnLo : Fin d.hcMult3 → Fin d.hcHidden → ℝ)
    (sc0 : ℝ) (hb : Fin d.hcMult3 → ℝ) (c : Fin d.hiddenSize) :
    let g := mhcNewResRow MhcOps.exact d x res post comb
    let sqr := ∑ k : Fin d.hcHidden, g k ^ 2
    let invRms := 1 / Real.sqrt (sqr / (d.hcHidden : ℝ) + rmsEps)
    let preMix : Fin d.hcMult → ℝ := fun i =>
      let idx : Fin d.hcMult3 := ⟨i.val, lt_of_lt_of_le i.isLt hle⟩
      let mix := ∑ k : Fin d.hcHidden,
        g k * (if highestPrecision then fnHi idx k + fnMid idx k + fnLo idx k else fnHi idx k)
      1 / (1 + Real.exp (-(mix * invRms * sc0 + hb idx))) + hcPreEps
    mhcLayerElem MhcOps.exact d hm hle highestPrecision rmsEps hcPreEps
        x res post comb fnHi fnMid fnLo sc0 hb c =
      ∑ i : Fin d.hcMult,
        preMix i * g ⟨i.val * d.hiddenSize + c.val, tile_lt i.isLt c.isLt⟩ := by
  have hfold := foldl_add_finRange_tail hm (fun i : Fin d.hcMult =>
    let g := mhcNewResRow MhcOps.exact d x res post comb
    let idx : Fin d.hcMult3 := ⟨i.val, lt_of_lt_of_le i.isLt hle⟩
    mhcPreMixElem MhcOps.exact d rmsEps hcPreEps
      (mhcMixElem MhcOps.exact d highestPrecision g fnHi fnMid fnLo idx)
      (mhcSqrsumElem MhcOps.exact d g) sc0 (hb idx) *
      g ⟨i.val * d.hiddenSize + c.val, tile_lt i.isLt c.isLt⟩)
  refine hfold.trans (Finset.sum_congr rfl fun i _ => ?_)
  dsimp only
  rw [jaxbenchMhcMix_exact, jaxbenchMhcSqrsum_exact]
  rfl

end TpuKernelLean.Examples.JaxbenchMhc
