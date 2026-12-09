# Modelling and Scope Decisions

Every entry records a choice that JAX Pallas / Mosaic documentation does not settle
or that narrows what the Lean theorems cover. Kinds:

- **stricter**: rejects runs or inputs the real runtime would accept;
- **hardware-dependent**: relies on TPU/Mosaic compiler or hardware behaviour not proved in Lean;
- **launch obligation**: a host/caller requirement carried as a theorem premise (`requires`);
- **scope**: a choice of which functions, paths, or semantics the theorems cover.

## Core model (`Pallas/Core.lean`, `Memory.lean`, `Dtype.lean`, `Spec.lean`)

### D-CORE-SEQ: proofs run the grid sequentially; parallel runs are reduced to that
- Decided: `pallasExec` traverses `gridPoints gs.grid` in row-major order and every kernel proof
  is about that run. `dimension_semantics` is carried as `GridSpec.dimSemantics`; under the three
  `parallel_*` conditions of `WellDefined`, `pallasExecPar_eq_pallasExec`
  (`TpuKernelLean/Pallas/Parallel.lean`) shows any split across cores, interleaving and flush
  order gives the same memory. `parallel` dimensions must precede `arbitrary` ones.
- Basis: `docs/pallas/tpu/details.rst` (sequential, lexicographic order) and
  `docs/pallas/tpu/pipelining.md` (megacore) in JAX at 35066e1. JAX's TPU interpreter assumes
  the same ordering (`mosaic/interpret/interpret_pallas_call.py:2273`); the compiled lowering
  does not check it. The split itself happens in libtpu and has not been probed.
- Alternative: an event-level model of concurrent DMA.
- Kind: hardware-dependent (the parallel model).

### D-CORE-STALE: no input may read a region an earlier output block covers
- Decided: `GridSpec.WellDefined.no_stale_read` forbids an input block at step `t` from
  overlapping an output block of any earlier step `s < t`, whether or not that block has been
  written back. This also forbids an aliased input re-reading a block the kernel is still writing.
- Basis: Mosaic skips the fetch when an input block index repeats and prefetches before the
  write-back lands (`docs/pallas/tpu/details.rst:94-96`). For an aliased pair on a repeated
  index, JAX's TPU interpreter and `interpret=True` disagree (`hlo_interpreter.py:473-490`), and
  the compiled path is closed, so the pattern is undefined here.
- Alternative: model the pipeline depth and probe the aliased case on hardware.
- Kind: stricter.

### D-CORE-GRID-EMPTY: empty grids and zero-size blocks are undefined
- Decided: `WellDefined.grid_pos` and `block_specs_ok` require every grid dimension and every
  block dimension to be positive and every `BlockSpec` to have its array's rank, checked without
  reference to the grid. Each kernel carries the positivity hypotheses it needs (`0 < M`, `0 < T`).
- Basis: JAX rejects a rank mismatch at trace time (`jax/_src/pallas/core.py:719-724`). Its
  interpreters accept a zero-trip grid and return uninitialised outputs; the model does not, so
  no kernel is correct vacuously.
- Alternative: define the empty run as the identity on memory.
- Kind: stricter.

### D-CORE-REAL-MEM: real-valued logical memory without IEEE special values or XLA tiling
- Decided: `Mem := BufId → ℕ → ℝ` (`TpuKernelLean/Memory.lean:8-9`) with logical row-major offsets.
  `-0.0` and `+0.0` are equal in `ℝ`; `±inf`, NaN propagation/payloads, and XLA `(8, 128)`
  HBM tiling are not modelled (`TpuKernelLean/Dtype.lean:6,58-62`, `README.md:113,123`).
- Basis: keeps index/mask/frame proofs lightweight while covering non-byte-reinterpreting kernels.
- Alternative: IEEE bit-level memory and tiled physical addresses.
- Kind: scope (and hardware-dependent where bitwise claims identify `-0.0` with `+0.0`).

### D-CORE-OPAQUE-OPS: opaque float ops for invariance, exact reals for functional math
- Decided: bitwise theorems (`FOps`, `MOps`, `FP8LinearOps`, `CastOps`) keep float ops opaque
  and deterministic (`TpuKernelLean/Dtype.lean:318-323`); functional theorems instantiate them with
  exact real arithmetic and identity casts (`*.exact`, `TpuKernelLean/Dtype.lean:342-345`).
- Basis: TPU ISA/LLO rounding schedules are closed; exact reals verify algorithm structure,
  opaque ops verify data/shape independence.
- Alternative: IEEE-754 rounding error bounds (`withinTol ε`).
- Kind: hardware-dependent (opaque ops) / scope (exact arithmetic).

### D-CORE-SCALAR-ALIAS: scalar prefetch is a checked int32 snapshot of named buffers
- Decided: `GridSpec.scalarPrefetchBufs` lists the scalar-prefetch buffers; the argument count
  is its length, and `scalarPrefetchFn` sees only checked `readInt32` readers of those buffers,
  taken once before the grid runs. `AliasesValid.out_disjoint_scalar` forbids any output from
  using one of them.
- Basis: Python argument numbering (`jax/_src/pallas/pallas_call.py:1304-1324`); the TPU
  interpreter refuses to alias a scalar-prefetch argument.
- Alternative: model SMEM refs that the body may mutate.
- Kind: scope / stricter.

### D-CORE-ALIAS-BS: aliased pairs must use the same block shape and block index
- Decided: `AliasesValid.entries_ok` requires an aliased input and output to share buffer, array
  shape, `blockShape` and block index at every grid step.
- Basis: JAX checks only array shape and dtype (`pallas_call.py:1304-1324`); what libtpu does
  with mismatched windows is unknown, so the mismatch is undefined here.
- Alternative: probe mismatched aliased windows on hardware and model the result.
- Kind: stricter.

### D-CORE-TILE-ALIGN: Mosaic `8×128` tile alignment and VMEM capacity unchecked
- Decided: `blockOk` (`TpuKernelLean/Pallas/Core.lean:167-174`) checks rank, positive block dims,
  non-negative indices, and at least one in-bounds element, not Mosaic's TPU `8×128`
  alignment or VMEM limits.
- Basis: hardware/compiler-version specific constraints.
- Alternative: encode TPU tile alignment and VMEM budgets in `WellDefined`.
- Kind: launch obligation.

### D-CORE-DMA: explicit async DMA and `pl.ANY` HBM refs disconnected from `pallasCall`
- Decided: `TpuKernelLean/Pallas/DMA.lean` checks standalone explicit DMA event traces; `pallasCall`
  models only automatic `BlockSpec` VMEM windows (`README.md:71,114`).
- Basis: none of the verified `pallasCall` kernels use `make_async_copy`.
- Alternative: integrate DMA events and HBM refs into `stepGrid`.
- Kind: scope.

### D-CORE-FOOTPRINT: `KernelSpec.WellFormed` enforces footprint/read separation and exact equality
- Decided: `KernelSpec` (`TpuKernelLean/Spec.lean`) has no caller-chosen `closeOut`/`closeSt`
  predicates (`KernelSpec.Correct` requires exact equality of outputs and post-state), and
  `KernelSpec.Correct` includes `KernelSpec.WellFormed` under `requires`: `readOut` and `readSt`
  depend only on memory inside `footprint` (`Mem.agreeOn`), while `readIn` depends only on memory
  outside `footprint` (`Mem.agreeOutside`).
- Basis: prevents specs from using trivial closeness predicates, over-broad footprints (such as
  `Set.univ`) that swallow inputs and vacate framing, or `readOut`/`readSt` functions that read
  untouched buffers outside `footprint`. Checking `WellFormed` under `requires` keeps specs
  parameterized over arbitrary `BufId`s (with buffer distinctness stated in `requires`) while
  forcing layout well-formedness unconditionally across all memory pairs whenever `requires` is
  satisfiable.
- Alternative: make `KernelSpec` carry explicit `Layout` objects and derive `footprint`
  structurally, or lift buffer distinctness out of `requires` into every `*_correct` theorem's
  hypotheses.
- Kind: stricter.

## `KvPageWrite` (`sglang_tpu/kv_page_write.py`)

### D-KV-SHAPE: trailing page dimensions flattened and `None` dim modelled as `1`
- Decided: `kv : [N, P]` and `pages : [M, P]` flatten `*kv.shape[1:]` (`kv_page_write.py:31`)
  into one dimension `P`, and `block = (None, ...)` is modelled as `[1, P]`
  (`TpuKernelLean/Examples/KvPageWrite.lean:6,58-59`).
- Basis: `write_pages` never indexes inside a page (`out_ref[...] = pages_ref[...]`).
- Alternative: rank-polymorphic `ArrayDesc` with squeezed dims.
- Kind: scope.

### D-KV-WRAPPER: Torch custom-op wrapper not modelled; `blockIds` obligations
- Decided: proves `write_pages` (`kv_page_write.py:25-48`) only, omitting `get_write_pages_op`
  and `write_pages_torch` (`kv_page_write.py:51-94`, including `.to(torch.int32)` at `:92` and
  `donate_argnums=(2,)` at `:69`). Caller must supply distinct in-range natural `blockIds` and
  pairwise-distinct buffers (`TpuKernelLean/Examples/KvPageWrite.lean:49-52`).
- Basis: Pallas-level scope; distinctness avoids undefined write-order races.
- Alternative: model the Torch wrapper and migrate `scalarPrefetch` to checked `int32`.
- Kind: scope / launch obligation.

## `QkNormRope` (`sglang_tpu/qk_norm_rope.py`)

### D-QK-WRAPPER: claims cover `_qk_norm_rope_jax`, not the Torch wrapper `tpu_fused_qk_norm_rope`
- Decided: theorems cover `_qk_norm_rope_jax` (`qk_norm_rope.py:79-119`) and its helpers (`_rms`,
  `_rope_neox`, `_qk_norm_rope_kernel`), not the Torch wrapper `tpu_fused_qk_norm_rope`
  (`qk_norm_rope.py:204-289`), omitting the `positions` gather and lossy
  `cos_sin_cache[...].to(qkv.dtype)` bf16 truncation (`:278`). Buffer disjointness (matching
  `donate_argnums=()` / `mutates_args=()` in `sglang_tpu/pallas_jax_op.py:215,220,259`) and
  `0 < eps` (unchecked in Python) are assumed in `requires`
  (`TpuKernelLean/Examples/QkNormRope.lean:237-241`). Head dim is parameterized as even `2 * h`
  (wrapper pins `head_dim == 128`, `qk_norm_rope.py:178,236`). `requires` includes `0 < T`: with no tokens
  `_qk_norm_rope_jax` raises `ZeroDivisionError` (`qk_norm_rope.py:95-96`), and the Lean run is
  undefined (`Tests/QkNormRope.lean`, `empty_batch_rejected`).
- Basis: Pallas-level scope; `0 < eps` ensures exact RMSNorm denominator positivity.
- Alternative: model the gather + bf16 truncation and require `0 < T` in `requires`.
- Kind: scope / launch obligation / stricter (`0 < eps`).

### D-QK-HW: cross-shape `FOps` hardware assumptions for batch invariance
- Decided: `qkNormRope_batch_invariant` (`TpuKernelLean/Examples/QkNormRope.lean:627`) quantifies
  over one shared `ops : FOps` (`:36-50`) across `(T, bm)` and `(T', bm')` and across `q`/`k`
  heads, assuming Mosaic lowers `jnp.mean(..., axis=-1)` identically across compiled
  `(bm, num_q, num_kv)` shapes, does not vary FMA contraction in `_rope_neox`, uses one `toF32`
  across inputs/weights, and does not underflow `eps` to `0.0f`.
- Basis: no Mosaic guarantee; requires hardware confirmation on TPU (`hd = 128`).
- Alternative: index `FOps` by `(bm, num_heads)` (restricting to fixed-shape independence, as
  in `Fp8LinearSmallM`) and add opaque rotary ops for FMA.
- Kind: hardware-dependent.

## `Fp8LinearSmallM` (`sglang_tpu/kernels/fp8_linear_small_m.py`)

### D-FP8-FIXED-SHAPE: fixed-shape independence only; no cross-batch invariance claim
- Decided: `FP8LinearOps.rowMax` and `dot` take `(tokens, k, tile_n)`
  (`TpuKernelLean/Examples/Fp8LinearSmallM.lean:119,128`), so
  `fp8Linear_fixedShape_row_independent` (`:516`) claims row independence only at one compiled
  `(tokens, k, tile_n)` shape, assuming Mosaic's untiled full-`K` `dot_general`
  (`fp8_linear_small_m.py:38-43`) depends only on its `x` row and `w` column at that shape.
- Basis: changing `tokens` (1..16) or `tile_n` changes VMEM shapes handed to untiled
  `dot_general`, so Mosaic may change K-blocking and fp32 accumulation order.
- Alternative: omit `(tokens, tile_n)` from `dot` (unsound on hardware).
- Kind: hardware-dependent / scope.

### D-FP8-SUPPORTS: stricter `0 < k`, `0 < n`; pre-broadcast `ws`; exact unsaturated bound
- Decided: `Supports` (`TpuKernelLean/Examples/Fp8LinearSmallM.lean:61-77`) adds `k_pos : 0 < k`
  and `n_pos : 0 < n` beyond Python `supports()` (`fp8_linear_small_m.py:30-31`), accepts any
  candidate in `[1024, 512, 256, 128]` rather than only `_tile_n`'s first match (`:24-27`),
  assumes `ws` is already broadcast to `[1, n]` (`:55-57`), and omits the `tokens > 16` XLA
  fallback. `fp8LinearScaled_abs_le_exact` (`:541`) justifies omitting `jnp.clip` (`:36-37`) in
  exact arithmetic only (not fp32 rounding near `fp8Max`).
- Basis: positive dims are required for non-empty blocks/grid; exact arithmetic avoids an IEEE
  rounding model.
- Alternative: tighten Python `supports()` to check `k > 0 and n > 0` and verify rounded scaling.
- Kind: stricter (`k > 0, n > 0`) / scope.

## `RouterTopk` (`sglang_tpu/kernels/router_topk.py`)

### D-ROUTER-TIE: the selection order and its tie rule are the spec
- Decided: `mathRow` and `mathRow1tok` (`TpuKernelLean/Examples/RouterTopk.lean`) select by `Before`:
  `j` precedes `e` when `c e < c j`, or `c j = c e` and `j < e`. `rank` counts the experts before
  `e`, `atRank` returns the expert of a given rank, and `atRank_before_atRank` and
  `atRank_before_unselected` restate the order and that no unselected expert beats a selected one.
  `_topk_kernel_1tok`'s tiled rank formula (`router_topk.py:114-128`) is proved equal to `Before`
  (`tileBefore_iff`), not assumed.
- Basis: the module docstring (`router_topk.py:6,89-91`). `rank` is the position in a stable
  descending sort.
- Alternative: specify only the selected set; that would not pin the returned order or ties.
- Kind: scope.

### D-ROUTER-TWO-CALLS: two `GridSpec`s / bodies; wrapper `.T`, bias reshape, and `_vmem_limit` outside scope
- Decided: `router_topk_jax` (`router_topk.py:166-230`) dispatches between two distinct
  `pallas_call`s, modelled as two `GridSpec`s and two bodies:
  - `_topk_kernel` (`gridSpec`, `body`, `routerTopk_correct`, `routerTopkSpec_correct`): gridded
    over token tiles with `grid = [cdiv tokens block]` (for any `0 < block`, with `blockTokens`
    and `blockTokens_pos` covering `router_topk.py:206-208`), `dimension_semantics = [.parallel]`,
    `logits [tokens, experts]` tiled `(block, experts)` at `(i, 0)`, `bias [experts]` at `(0,)`,
    and transposed HBM outputs `weights, ids [k, tokens]` tiled `(k, block)` at `(0, i)`.
    Edge tiles (`¬ block ∣ tokens`) read junk in padded token columns (`PAL-EDGE-READ`) and drop
    them on write-back (`PAL-EDGE-WRITE`). The wrapper's trailing `weights.T, ids.T`
    (`router_topk.py:230`) runs outside `pallas_call`, so the round-path theorems are stated on
    the `[k, tokens]` HBM arrays.
  - `_topk_kernel_1tok` (`gridSpec1tok`, `body1tok`, `routerTopk1tok_correct`,
    `routerTopk1tokSpec_correct`): `grid = [1]`, default `dimSemantics`, `logits [1, experts]`,
    `bias [experts]`, outputs `[1, k]`.
  Host-side `bias.reshape(experts).astype(float32)` (`router_topk.py:185`) is not modelled (`bias`
  already holds f32 values; the redundant `.astype(float32)` in `_topk_kernel_1tok` at `:106` is
  an f32-to-f32 no-op). `_vmem_limit` (`:148-163`), `vmem_limit_bytes`, and `allow_input_fusion`
  are compiler hints and not modelled.
- Basis: Pallas-level scope of this library.
- Alternative: model the wrapper transpose and dispatch as a single post-processed runner.
- Kind: scope.

### D-ROUTER-EXACT: compares, max, f32 expert-iota min (`experts ≤ 2^24`), `where`, and one-term sums are exact
- Decided: only the float arithmetic is opaque (`RouterOps`: `casts`, `exp`, `add`, `div`, `mul`,
  and `rowSum k` for `_topk_kernel_1tok`'s `jnp.sum(weights, axis=-1)` at `router_topk.py:142`).
  `>`, `>=`, `==`, `jnp.max` of f32 values, `jnp.where`, integer sums in `_topk_kernel_1tok`,
  `jnp.min` over the f32 expert iota (`router_topk.py:63-65,69-73`) and its `.astype(int32)`
  (`:77`), and `jnp.sum(jnp.where(hit, scores, 0.0))` (`:75,134-138`) are modelled exactly.
  `Supports.experts_f32_exact` requires `experts ≤ 2 ^ 24`, the exact IEEE-754 float32 boundary
  so every expert id `0..experts - 1` and the sentinel `jnp.float32(experts)` (`:70`) are exact
  and distinct in f32 (matching the docstring's "exact below 2^24" at `:42`; above `2^24`,
  distinct expert ids collide in f32 and `hit` matches multiple lanes).
- Basis: IEEE comparison and `max` return or compare the operands themselves; integers in
  `[0, 2^24]` have exact f32 representations; `x + 0 = x` for every finite `x` (`-0.0` and `+0.0`
  are one value here, D-CORE-REAL-MEM).
- Alternative: opaque compares and reductions (selection could then not be stated) or a bit-level
  float model for the f32 iota.
- Kind: hardware-dependent / launch obligation (`experts ≤ 2 ^ 24`).

### D-ROUTER-RENORM: distinct float renormalization orders in the two kernels; equal under exact arithmetic
- Decided: `_topk_kernel` accumulates `total = ((0 + w_0) + w_1) + ... + w_{k-1}` (`foldSum`,
  `router_topk.py:66,78`) and rescales with `w_ref[...] * (scale / (total + eps))` (`renormRow`,
  `:80-81`), which uses no cross-lane `rowSum` reduction and gives `routerTopk_batch_invariant`
  across any `(tokens, block)` under `RouterOps`. `_topk_kernel_1tok` still computes
  `weights / (jnp.sum(weights, axis=-1, keepdims=True) + eps) * scale` (`renormRow1tok`,
  `:141-143`). Because these are different floating-point expressions, the two paths have separate
  opaque-ops specs (`mathRow` vs `mathRow1tok`), linked under exact real arithmetic by
  `mathRow_exact_eq_mathRow1tok_exact`. (Note: `_topk_kernel_1tok`'s docstring at `:94` still claims
  "Bit-identical to the round loop", which no longer holds in float32 when `renormalize=True`.)
- Basis: faithful line-by-line transcription of `router_topk.py:66-81` and `:141-143`.
- Alternative: unify both behind one opaque renormalization op (would hide the real float
  divergence between the two kernels).
- Kind: scope / hardware-dependent (`routerTopk_batch_invariant` assumes scalar ops do not vary
  across tile shapes).

### D-ROUTER-NAN-NEGINF: NaN guard is identity on `ℝ`; `-inf` mask is `⊥` of `WithBot ℝ`; non-NaN finite `choice` obligation
- Decided: both kernels guard NaN `choice` with
  `jnp.where(choice == choice, choice, jnp.finfo(jnp.float32).min)` (`router_topk.py:62,108`),
  modelled as `nanGuard := id` because memory holds reals (`D-CORE-REAL-MEM`) where NaN cannot be
  expressed and `x == x` is always true. The round loop keeps `choice` as `Fin E → WithBot ℝ`
  (`RoundState`) and masks each picked lane with `⊥` (`router_topk.py:79`).
  Caller obligations for non-real IEEE inputs:
  - Claims cover non-NaN inputs only. On an all-non-NaN row, `choice == choice` is always true so
    `finfo.min` is never substituted and cannot collide with a real `choice` value; however, if a
    row mixes NaN with non-NaN entries at `finfo.min` or `-inf`, the substituted `finfo.min` can
    tie with or outrank those non-NaN entries.
  - `±inf` logits with finite `bias` produce finite sigmoid scores (`1.0` / `0.0`) and finite
    `choice`, but `bias = -inf` produces `choice = -inf`, which collides with `_topk_kernel`'s
    `-jnp.inf` mask (`:79`) and causes duplicate expert ids once all `choice > -inf` experts are
    picked (unlike `_topk_kernel_1tok`, which has no `-inf` mask). Thus callers must supply
    non-NaN logits and finite `bias` (so `choice` is finite and non-NaN), and `eps > 0` when
    `renormalize=True` so `total + eps ≠ 0`.
- Basis: `-inf` is below every finite f32 and equal to itself; real-valued memory models finite
  real values only.
- Alternative: an IEEE extended-real memory model with `±inf` and NaN.
- Kind: scope / launch obligation.

### D-ROUTER-COLS: column-by-column round body; rank tiles summed over lanes; `0 < tokens`, `0 < k ≤ experts`
- Decided: `body` computes each token column `bt` of the transposed `[experts, block]` tile
  independently with `roundCol` (every op of `_topk_kernel` acts along `axis=0`), and `body1tok`
  computes the single token row with `rankRow` (`tileRank` sums over all `E` lanes, matching the
  double loop over `tiles = E // 128` 128-lane tiles under `Supports1tok.experts_mod : E % 128 = 0`).
  Pure data-movement transposes/broadcasts (`router_topk.py:53,56-58,110-111,139-140`) are
  folded into indexing. `Supports` requires `0 < tokens`, `0 < k`, `k ≤ experts`, `experts ≤ 2^24`;
  `Supports1tok` requires `0 < k`, `k ≤ experts`, `experts % 128 = 0`, `experts ≤ 1024` (matching
  `router_topk.py:187` plus `0 < k`). With `k > experts`, `_topk_kernel` would re-pick masked
  lanes; the kernel does not check `0 < tokens`, `0 < k`, `k ≤ experts`, or `experts ≤ 2^24`.
- Basis: positive sizes are required for non-empty grid/blocks (D-CORE-GRID-EMPTY); `k ≤ experts`
  and `experts ≤ 2^24` are required for distinct top-k selection in `_topk_kernel`.
- Alternative: transcribe the `[experts, block]` / `[kp, 128]` intermediate arrays literally.
- Kind: stricter (`k ≤ experts`, `0 < k`) / launch obligation / scope.

## `TrueOnPolicyNorm` (PR 2299 `sglang_tpu/rl/true_on_policy/norm_kernel.py`)

### D-NORM-PR2299: written against the PR 2299 head, repinned to `main` after the merge
- Decided: `TpuKernelLean/Examples/TrueOnPolicyNorm.lean` models `_norm_kernel`,
  `_gated_norm_kernel` and `_norm_call`. The proof was written against PR head `0f138b0`; the PR
  merged on 2026-11-24 and `manifest.json` now pins `main` at `b5391b8`. The only changes in
  between are in the torch backward (`_norm_input_grad` and its callers), which is not modelled,
  as are the torch wrappers `rms_norm` and `gated_rms_norm`.
- Basis: diff of `norm_kernel.py` between the two commits.
- Alternative: model the wrappers and the backward.
- Kind: scope.

### D-NORM-HW: per-row `rowMean` independence across `M` and `rows`
- Decided: `FOps` (`TpuKernelLean/Examples/TrueOnPolicyNorm.lean:27-40`) assumes `astype(float32)`
  on bf16 is exact (`id`) and Mosaic's `jnp.mean(..., axis=1)` over width `H` produces identical
  bits regardless of `M` and row block size `rows`.
- Basis: PR 2299's batch-invariance contract; depends on Mosaic lowering on TPU.
- Alternative: parameterize `rowMean` by `rows` if Mosaic lowers reductions differently by tile.
- Kind: hardware-dependent.

## `TrueOnPolicyMatmul` (PR 2299 `sglang_tpu/rl/true_on_policy/matmul_kernel.py`)

### D-MATMUL-PR2299: written against the PR 2299 head, repinned to `main` after the merge
- Decided: `TpuKernelLean/Examples/TrueOnPolicyMatmul.lean` models `_mm_kernel` and
  `_jax_matmul`. The proof was written against PR head `0f138b0`, where the N block was the
  constant `_MM_BN`; the PR merged on 2026-11-24 with `bn = row_block(n, _MM_BN, 128)`, and
  `manifest.json` now pins `main` at `b5391b8`. The Lean `gridSpec` takes `bn` as a parameter
  (`wSpec bn`, `oSpec bm bn`, scratch `[bm, bn]`), so it covers both. The torch wrapper and the
  backward (`_matmul_grad`) are not modelled.
- Basis: diff of `matmul_kernel.py` between the two commits, compared field by field with the
  Lean `gridSpec`.
- Alternative: model `row_block` and prove which `bn` it picks.
- Kind: scope.

### D-MATMUL-HW: exact `K = nk * BK` and tile-independent MXU `dot BK`
- Decided: `gridSpec` (`TpuKernelLean/Examples/TrueOnPolicyMatmul.lean:66-72`) assumes
  `K = nk * BK`, and `MOps.dot` (`:24-30`) assumes one `BK`-wide MXU `dot_general` step yields
  the same fp32 partial for `(r, c)` regardless of `M`, `N`, `bm`, `bn`, and other rows/columns.
- Basis: PR 2299 fixes `BK = 512` with explicit K-loop accumulation to hold reduction order fixed.
- Alternative: parameterize `dot` by `(bm, bn)` if MXU lowering varies with tile shape.
- Kind: launch obligation (`K = nk * BK`) / hardware-dependent.

## `FlashAttention` (`sglang_tpu/kernels/flash_attention.py`)

### D-FA-ALGO: algorithm-only unnormalized online softmax
- Decided: `TpuKernelLean/Examples/FlashAttention.lean` proves only that an unnormalized
  online-softmax recurrence over `n + 1` KV blocks equals exact attention
  (`runBlocks_normalize_eq_attentionRow` at `:258`). It is not tied to `pallas_call`, does not
  model causal/segment/bias masks or the single-step kernel
  (`flash_attention.py:224-225,376-445`), and differs from `flash_attention.py:357-363`, which
  renormalizes `acc_scratch_ref` on every step instead of once at the end (`store_output` at
  `:365-372`).
- Basis: prototype algorithm proof; full kernel requires `-inf` scratch support in
  `Pallas/Core.lean` (`flash_attention.py:259-265,562-566`).
- Alternative: model the per-step renormalized recurrence and tie it to `pallasCall`.
- Kind: scope.

## `BlockScaledMm` (two block-scaled FP8 matmul kernels; sources not public)

### D-BSM-PADDED: theorems are stated on the padded arrays the `pallas_call` sees
- Decided: `blockwiseScaledMm_correct` and `blockwise128ScaledMm_correct` take `a [gm*tile_m,
  gk*tile_k]`, `b [gk*tile_k, gn*tile_n]`, block-major scales and the padded bias as given. Any
  zero-padding, scale expansion, axis swap or final slice done by a wrapper around the
  `pallas_call` is not modelled, and neither is a transposed `b` layout.
- Basis: the Pallas-level scope of this library. With opaque ops a zero-padded K block need not
  contribute exactly zero, so "padding is harmless" is only an exact-arithmetic fact.
- Alternative: model the wrappers in exact arithmetic and prove the unpadded formula.
- Kind: scope.

### D-BSM-TILEK: `tile_k` is a positive multiple of the block size
- Decided: the model takes `tile_k = steps_k * block_size` with `steps_k > 0`.
- Basis: with a `tile_k` that is not a multiple of the block size, a body that unrolls
  `tile_k // block_size` blocks covers only part of each K tile. The caller must ensure
  divisibility.
- Alternative: none in the model.
- Kind: launch obligation.

### D-BSM-OPS: the per-block update is one opaque op per unrolled iteration
- Decided: `ScaledMmOps.update tile_m tile_n steps_k i` stands for `acc + dot * sa * sb` of
  unrolled iteration `i`, and `dot` carries the tile shape and block size. `*_elem_independent`
  is claimed at one compiled shape only.
- Basis: the compiler may fuse the multiply-add and may lower each unrolled iteration
  differently; the MXU accumulation order may change with the tile shape. `*_exact` is a
  statement about the algorithm, not about what the hardware computes.
- Alternative: separate `mul` and `add` ops (assumes no fusion).
- Kind: hardware-dependent.

## `GroupedScaledMm` (a grouped row-scaled FP8 matmul kernel; source not public)

### D-GSM-SCHEDULE: the visit schedule is a precondition, not proved
- Decided: `rowwiseScaledGroupedMm_correct` assumes `ValidSchedule` on the scalar-prefetched
  tables: group offsets start at 0, are non-decreasing and end at the row count; every visit names
  a group and an M tile; M tiles are non-decreasing across visits; every row of every group is
  covered by a visit of that group to the row's M tile. The host-side code that builds the tables
  is not modelled.
- Basis: the kernel is correct only for such tables. Repeated visits with the same group and M
  tile are harmless, because a visit's tile value does not depend on earlier state.
- Alternative: model the schedule builder and prove it produces a valid schedule.
- Kind: launch obligation.

### D-GSM-FIRST-REAL: the first visit must belong to a real group
- Decided: `ValidSchedule.first_real` requires the group of visit 0 to be a real group, which
  excludes inputs where every real group is empty.
- Basis: a virtual-group visit leaves the scratch accumulator untouched. The model's
  `parallel_scratch_reset` rule requires the first step of each parallel group to ignore incoming
  scratch, so such a first visit is undefined in the model even though it never reads the scratch.
- Alternative: weaken `parallel_scratch_reset` to "scratch is not read before it is written".
- Kind: stricter (a limitation of the model's rule, not of the kernel).

### D-GSM-PERSIST: the proof relies on the output block persisting across visits
- Decided: visits to one M tile are consecutive and share an output block index, so the model
  keeps the VMEM block between them (`PAL-OUT-PERSIST`). Each visit writes its own group's rows and
  passes the others through; on the first visit the passed-through rows are uninitialised and are
  overwritten later or lie in the padding.
- Basis: `docs/pallas/pipelining.md` in JAX at 35066e1: when consecutive iterations use the same
  slice, no copy is issued and the same buffer is passed to the kernel again.
- Alternative: none; the kernel depends on this behaviour too.
- Kind: hardware-dependent.

### D-GSM-ROUNDTRIP: re-storing an output element does not change it
- Decided: `GroupedMmOps.cast_up_cast` assumes `cast (up (cast x)) = cast x`: reading an already
  stored output element as fp32 and casting it back gives the same element.
- Basis: widening bf16 to fp32 is exact, so the round trip is the identity; for an fp32 output
  both casts are the identity.
- Alternative: none without a bit-level value model.
- Kind: hardware-dependent.

### D-GSM-SCOPE: padded arrays, one layout, no claim for padding rows
- Decided: the theorem is stated on the padded arrays the `pallas_call` sees, for `b` stored
  `[G, K, N]`. Rows at or beyond the row count `M` carry no claim (they hold uninitialised data
  that the caller slices off). Int32 arithmetic on rows is modelled in ℤ without wraparound.
- Basis: the Pallas-level scope of this library.
- Alternative: model the wrapper's padding and slice.
- Kind: scope.

## `JaxbenchGemm` (`AI-Hypercomputer/accelerator-agents`, `JAXBench/benchmark/level1/8p_GEMM/optimized.py`)

### D-JBG-DIVISIBLE: exact-multiple shapes `(gm * l, gk * bk)` and `(gk * bk, gn * r)` are a caller obligation
- Decided: `gridSpec` and `jaxbenchGemm_correct` (`TpuKernelLean/Examples/JaxbenchGemm.lean`)
  require `M = gm * l`, `N = gn * r`, `K = gk * bk` with `gm`, `gn`, `gk`, `l`, `r`, `bk > 0`
  (matching `x.shape[1] == y.shape[0]`).
- Basis: `optimized.py:95` sets `grid=(x.shape[0] // l, y.shape[1] // r, x.shape[1] // block_k)`
  using floor division and never checks divisibility, positivity, or `x.shape[1] == y.shape[0]`.
  When `K` is not a multiple of `block_k`, the kernel silently drops the trailing `K % block_k`
  contraction elements (verified in `e2e/test_jaxbench_gemm.py::test_jaxbench_gemm_non_multiple_k_truncates`);
  when `M` is not a multiple of `l` or `N` is not a multiple of `r`, the trailing output rows or
  columns are never written and remain uninitialised; when any dimension is smaller than its tile
  size, the grid is empty (rejected by D-CORE-GRID-EMPTY).
- Alternative: specify the truncated product over `(K // block_k) * block_k` and leave unwritten
  edge stripes unspecified.
- Kind: launch obligation.

### D-JBG-OPS: opaque `GemmOps` indexed by `(l, r, bk)`, fixed-shape independence, `0 + dot` at step 0, every-step VMEM output write
- Decided: `GemmOps.dot` takes the compiled block shape `(l, r, bk)` (`JaxbenchGemm.lean`), so
  `jaxbenchGemm_elem_independent` claims element independence at one compiled shape only (not
  across different block shapes). At `k == 0`, `body` computes `ops.add 0 (ops.dot ...)` to match
  `acc_ref[...] = jnp.zeros_like(acc_ref); acc_ref[...] = acc_ref[...] + jnp.dot(...)`
  (`optimized.py:46-54`). On every step, `body` writes `o_tile_ref[...] = acc_ref[...].astype(...)`
  (`optimized.py:57`), proved via `ReductionKernel.writeEveryStep := true`: because the output
  block index `(i, j)` is constant across K steps, earlier writes stay in VMEM and are overwritten
  before HBM write-back.
- Basis: changing `(l, r, bk)` can change Mosaic's MXU tiling and fp32 accumulation order; `0 + x`
  at `k == 0` is faithful to the Python body; `PAL-OUT-PERSIST` / `PAL-OUT-FLUSH` model VMEM
  overwrite before HBM flush.
- Alternative: omit `(l, r, bk)` from `dot` (unsound across compiled shapes on hardware) or guard
  the output write to `k == gk - 1` (would not match `optimized.py:57`).
- Kind: hardware-dependent / scope.

### D-JBG-SCOPE: float32 accumulation path only
- Decided: theorems model the float32 accumulator path (`acc_dtype = jnp.float32`,
  `optimized.py:80`) of `matmul_kernel` and `matmul` (`optimized.py:45-57,84-101`). The `int32`
  accumulator branch for `int8`/`int4`/`uint8`/`uint4` inputs (`optimized.py:81-82`, which also
  checks only `x.dtype`, not `y.dtype`), host `out_dtype` deduction (`optimized.py:72-79`), and the
  JAXBench harness (`CONFIG`, `TUNED_PARAMS`, `get_flops`, `create_inputs`, `workload`, `benchmark`,
  `optimized.py:30-43,104-153`) are not modelled.
- Basis: Pallas-level scope of this library; the integer branch uses integer arithmetic and a
  separate `int32` accumulator type.
- Alternative: add a separate checked-integer ops instance for the `int8`/`uint8` branch.
- Kind: scope.
## `JaxbenchMhc` (`AI-Hypercomputer/accelerator-agents` `JAXBench/benchmark/level2/56p_DeepSeek_V4_MHC/baseline.py`)

### D-MHC-WRAPPER: theorems cover the `pallas_call` on padded arrays, not the wrapper or XLA epilogue
- Decided: `jaxbenchMhc_correct` (`TpuKernelLean/Examples/JaxbenchMhc.lean`) models `_fused_kernel`
  (`baseline.py:236-322`) and the `pallas_call` in `fused_post_pre_mixes` (`baseline.py:406-445`)
  on the padded, pre-split arrays (`x2d`, `res2d`, `post2d`, `comb2d`, `fn_hi`, `fn_mid`, `fn_lo`,
  `sc2d`, `hb2d`). `select_token_block`, `pad_to`, `trim_to`, `split_fn3`, the `hc_scale`/`hc_base`
  reshapes and casts (`baseline.py:397-404,447`), `mhc_pre_gates` (`baseline.py:162-207`), and
  `mhc_fused_post_pre` (`baseline.py:450-519`) are not modelled. `vmem_limit_bytes` and
  `disable_bounds_checks=True` (`baseline.py:442-443`) are compiler hints outside the model.
- Basis: Pallas-level scope of this library; `split_fn3`'s bit-level precision split relies on
  IEEE-754 `reduce_precision` (not representable in real-valued memory, D-CORE-REAL-MEM).
- Alternative: model `pad_to`/`trim_to` and `mhc_pre_gates` in exact arithmetic.
- Kind: scope.

### D-MHC-DIMS: positive sizes, `tb ∣ paddedTokens`, and `hcMult ≤ hcMult3`
- Decided: `Dims.Valid` requires `0 < paddedTokens`, `0 < tb`, `paddedTokens % tb = 0`,
  `0 < hcMult`, `0 < hiddenSize`, and `hcMult ≤ hcMult3`.
- Basis: `select_token_block` and `pad_to` (`baseline.py:48-52,397-400`) guarantee
  `padded_tokens % tb == 0`, which is required both so `grid=(padded_tokens // tb,)` covers all
  `padded_tokens` rows and so `disable_bounds_checks=True` (`baseline.py:443`) has no out-of-bounds
  tail block. Positive dimensions are required for non-empty grid/blocks (D-CORE-GRID-EMPTY) and
  because `lay = pre_mix[:, 0:1] * gf[:, :h]` (`baseline.py:319`) assumes at least one stream.
  `hcMult ≤ hcMult3` is a caller obligation unchecked by `fused_post_pre_mixes`
  (`baseline.py:381-393`), required by `acc[:, :m]` and `hb_ref[:, :m]` (`baseline.py:317-318`);
  standard DeepSeek-V4 callers use `hc_mult3 = hc_mult * (hc_mult + 2) ≥ hc_mult`.
  `fused_post_pre_mixes` also does not assert `post2d.shape == (num_tokens, hc_mult)` or
  `comb2d.shape == (num_tokens, hc_mult * hc_mult)` before `pallas_call`; the Lean `gridSpec`
  encodes those shapes as caller obligations.
- Alternative: omit `hcMult ≤ hcMult3` (unsound for `layer2d` when `hcMult3 < hcMult`).
- Kind: launch obligation / stricter (positive sizes).

### D-MHC-OPS: fixed-shape `MhcOps` hardware assumptions for token independence
- Decided: `MhcOps` keeps all floating-point operations opaque (`casts`, `mul`, `add`, `div`,
  `mulAdd`, `dot`, `rowSumSq`, `rsqrt`, `sigmoid`), with `dot` indexed by `(tb, hcHidden, hcMult3)`
  and `rowSumSq` indexed by `(tb, hcHidden)`. `jaxbenchMhc_token_independent` is claimed at one
  fixed compiled shape `d : Dims` only.
- Basis: changing `tb`, `hcHidden`, or `hcMult3` changes the VMEM block shapes handed to
  `dot_general` (`baseline.py:292-301`) and `jnp.sum(gf * gf, axis=-1)` (`baseline.py:304`), so
  Mosaic may change blocking and fp32 accumulation order across shapes. Within one compiled shape,
  the bitwise claim assumes each scalar op is deterministic, `mulAdd` lowers consistently for
  `acc + comb * old` and `lay + pre_mix * gf` (allowing FMA fusion or separate mul+add),
  `dot tb hcHidden hcMult3` lowers identically across the three `fn` chunks and depends only on its
  two input rows, and `rowSumSq tb hcHidden` depends only on its row.
- Alternative: omit block shapes from `dot`/`rowSumSq` (unsound across `tb`), or give each of the
  three `dot_general` calls and each unrolled loop iteration its own op field.
- Kind: hardware-dependent.

### D-MHC-RMS-EPS: `rms_eps` positivity unchecked in `jaxbenchMhcLayer_exact`
- Decided: `Dims.Valid` does not require `0 < rmsEps` because `MhcOps.exact.rsqrt` uses total
  `1 / Real.sqrt` over `ℝ`. On hardware, callers must pass `rms_eps > 0` (the benchmark uses
  `1e-6`, `baseline.py:629`) so `sqr / (m * h) + rms_eps` is strictly positive even on an all-zero
  stream row and `jax.lax.rsqrt` never produces `+inf` or `NaN`.
- Basis: exact real-arithmetic division/sqrt in Lean is total; the kernel itself does not check
  `rms_eps > 0`.
- Alternative: add `0 < rmsEps` to `Dims.Valid`.
- Kind: launch obligation / scope.

## `JaxbenchGmm` (`AI-Hypercomputer/accelerator-agents`, `JAXBench/benchmark/level1/11p_Megablox_GMM/optimized.py`)

### D-JB-GMM-SCOPE: `existing_out=None`, `transpose_rhs=False`, `k_rem == 0`, four flattened scalar-prefetch buffers
- Decided: `TpuKernelLean/Examples/JaxbenchGmm.lean` models `gmm`'s nested `kernel`
  (`optimized.py:399-480`), `_get_store_mask` (`:275-289`), the three index maps (`:482-505`),
  and the `pallas_call` (`:507-551`) on the `existing_out is None`, `transpose_rhs=False`,
  `k_rem == 0` path (the path run by the benchmark's `workload`, `:846-847`). `tgmm` (`:579-799`),
  `existing_out` aliasing (`input_output_aliases={6: 0}`, `:508-513,418-428`),
  `transpose_rhs=True`, `k_rem != 0` masking (`:430-437`), `make_group_metadata` (`:85-261`),
  `_zero_uninitialized_memory` (`:292-305,560-566`), callable tiling lookup (`:378-382`),
  `_validate_args`, and the benchmark harness (`:802-881`) are not modelled.
  `num_scalar_prefetch=2` passes `(group_metadata, group_offset)` where `group_metadata` is the
  3-tuple `(group_offsets, group_ids, m_tile_ids)` (`:261,536,554-555`); `gridSpec` models these
  as four flattened int32 scalar-prefetch buffers `[goBuf, gidBuf, mtBuf, groupOffsetBuf]` in
  order, matching `jax/_src/pallas/core.py:1438-1454` (`tree_util.tree_flatten(scalar_avals)`).
  The leading `None` dimension of `rhs_block_spec` (`(None, tk, tn)`, `:519`) is modelled as size
  `1` (`[1, tk, tn]`).
- Basis: Pallas-level scope of this library; the benchmark path uses `existing_out=None`,
  `transpose_rhs=False`, `k = 4096`, `tk = 1024` (`k_rem == 0`), `n = 1536`, `tn = 1024`
  (`n_rem = 512 != 0`).
- Alternative: add separate specs/proofs for `existing_out`, `transpose_rhs=True`, `k_rem != 0`,
  and `tgmm`.
- Kind: scope.

### D-JB-GMM-DYN-GRID: dynamic grid dimension `num_active_tiles` modelled as static parameter `V`
- Decided: `grid = (tiles_n, num_active_tiles, tiles_k)` (`optimized.py:543`) has a traced
  (dynamic) second grid dimension `num_active_tiles`. `Dims.V` models its concrete integer value
  for one call, and `ValidSchedule.v_pos` requires `0 < V`.
- Basis: `Pallas/Core.lean` models `GridSpec.grid : List ℕ` as static grid dimensions for a single
  call, and `PAL-GRID-EMPTY` (`WellDefined.grid_pos`) rejects empty grids (`V = 0`).
- Alternative: extend `Pallas/Core.lean` with data-dependent dynamic grid bounds read from scalar
  arguments and a 0-trip grid semantics.
- Kind: scope / stricter (`0 < V`).

### D-JB-GMM-EDGE-N: non-divisible `N` supported; exact-multiple `M`, `K`, and unchecked shape obligations
- Decided: `out` has shape `[tilesM * tm, N]` and `rhs` has shape `[gCur, tilesK * tk, N]` with
  `0 < N`, `N ≤ tilesN * tn`, and `tilesN * tn < N + tn` (stating `tilesN = ⌈N / tn⌉` without
  natural subtraction, matching `_calculate_irregular_num_tiles`, `optimized.py:75-79,386`). The
  last N tile overruns `N` when `¬ tn ∣ N`: out-of-bounds `rhs` columns read junk (`PAL-EDGE-READ`)
  and out-of-bounds `out` columns are discarded on write-back (`PAL-EDGE-WRITE`); the theorem
  claims correctness for all columns `c < N`. `m = tilesM * tm` is enforced by
  `_calculate_num_tiles` (`:68-72,192`); `k = tilesK * tk` (`k_rem == 0`), `lhs.shape[1] == rhs.shape[1]`
  (unchecked by `_validate_args`/`gmm`), `0 < N`, `0 < tilesK`, `0 < tm, tk, tn`,
  `group_sizes.ndim == 1` (unchecked), and `group_offset.dtype == int32` (unchecked) are caller
  obligations.
- Basis: the benchmark itself runs with `N = 1536`, `tn = 1024` (`1536 % 1024 != 0`), so
  restricting to `tn ∣ N` would miss the benchmark shape.
- Alternative: restrict to `tn ∣ N` (rejected: misses the benchmark).
- Kind: scope / launch obligation.

### D-JB-GMM-SCHEDULE: `ValidSchedule` precondition and cases `make_group_metadata` does not guarantee
- Decided: `jaxbenchGmm_correct` constrains only the first `V` entries of `gidBuf`/`mtBuf` and
  `goBuf` on `[groupOffset, groupOffset + gCur]` via `ValidSchedule` (`v_pos`, `go_mono`, `gid_ge`,
  `gid_lt`, `mt_lt`, `mt_mono`, `covered`), without requiring `go 0 = 0` or `go G_total = m`. No
  claim is made for rows belonging to no active group: they keep whatever the output block held
  (uninitialized VMEM/HBM; outside `pallas_call`, `_zero_uninitialized_memory` zeroes non-shard
  rows only when `num_current_groups < num_total_groups`, `:560-566`, and never zeroes trailing
  rows when `sum(group_sizes) < m` on an unsharded call, documented in
  `e2e/test_jaxbench_gmm.py::test_jaxbench_gmm_sum_group_sizes_less_than_m`).
- Basis: `make_group_metadata` (`optimized.py:85-261`) satisfies `ValidSchedule` when
  `group_sizes >= 0`, `sum(group_sizes) <= m`, `0 <= group_offset`,
  `group_offset + g_cur <= num_total_groups`, and at least one active group is non-empty, but does
  NOT check or guarantee it when: (1) all active groups in the shard are empty (`num_active_tiles == 0`,
  violating `v_pos`); (2) `sum(group_sizes) > m` (`group_tiles.sum()` can exceed
  `total_repeat_length = tiles_m + num_groups - 1`, truncating `group_ids`/`m_tile_ids`, making
  `jnp.roll` wrap around and break `mt_mono`, or letting `num_active_tiles` exceed the table
  length); (3) `group_sizes` contains negative entries (breaking `go_mono` and `jnp.repeat`);
  (4) `group_offset < 0` or `group_offset + g_cur > num_total_groups` (out-of-bounds `group_offsets`
  or `rhs` shard index); or (5) int32 overflow in `cumsum` or `m_tile_ids * tm`.
- Alternative: model `make_group_metadata` in Lean and prove it establishes `ValidSchedule` under
  those input preconditions.
- Kind: launch obligation.

### D-JB-GMM-OPS: opaque `GmmOps` indexed by `(tm, tn, tk)`, `0 + dot` at `k_i == 0`, `cast_up_cast`, and `PAL-OUT-PERSIST`
- Decided: `GmmOps` keeps `dot`, `add`, `cast`, `up` opaque, indexing `dot` by `(tm, tn, tk)` and
  absorbing `.astype(input_dtype)` (`optimized.py:467-468`) into `dot`. At `k_i == 0`, `accNext`
  evaluates `ops.add 0 (dotElem ...)` to match `acc_scratch = zeros_like; acc_scratch += dot`
  (`:414-416,466`). `cast_up_cast` (`cast (up (cast x)) = cast x`) is required because `_store_accum`
  has no whole-tile fast path (`:447-449`), so every row written by an earlier visit to an M tile
  round-trips through `out.astype(f32)` and `.astype(preferred_element_type)` on every subsequent
  visit to that M tile (holds for `bf16 → f32 → bf16` and `f32 → f32 → f32`, not for narrowing
  outputs like `f64`). `jaxbenchGmm_elem_independent` is claimed at one fixed compiled shape `d`,
  relying on `dot tm tn tk` depending only on its own row of `lhs` and column of `rhs` (not on
  out-of-bounds edge columns `≥ N` in the last N tile) and on `PAL-OUT-PERSIST` across consecutive
  visits to an M tile.
- Basis: Mosaic may change MXU blocking/accumulation order across tile shapes and may fuse the
  input cast with `dot_general`; `PAL-OUT-PERSIST` matches `docs/pallas/pipelining.md`.
- Alternative: omit `(tm, tn, tk)` from `dot` (unsound across compiled shapes on hardware) or
  separate `inCastLhs`/`inCastRhs` from `dot`.
- Kind: hardware-dependent.
