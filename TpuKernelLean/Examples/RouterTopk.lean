import TpuKernelLean.Dtype
import TpuKernelLean.Spec
import TpuKernelLean.Pallas.RowKernel

/-!
Specification and end-to-end verification of `sglang_tpu/kernels/router_topk.py`
(`router_topk_jax`, `_topk_kernel`, `_topk_kernel_1tok`): sigmoid MoE routing with a per-expert
correction bias. For each token, `scores = sigmoid(logits)` rounded to the logits dtype,
`choice = scores + bias`, the `k` experts first in (choice descending, expert id ascending) order
are selected, and their unbiased scores are gathered and optionally renormalized.

**Tie rule.** Expert `j` comes before expert `e` (`Before c j e`) when `c e < c j`, or
`c j = c e` and `j < e`: equal biased scores go to the lower expert id. `rank c e` counts the
experts before `e`; `atRank c i` is the expert of rank `i`. `atRank_before_atRank` and
`atRank_before_unselected` state the order the selected ids are returned in and that no
unselected expert beats a selected one.

**Kernels.** `router_topk_jax` (`router_topk.py:166-230`) dispatches between two `pallas_call`s:
- one token with `experts % 128 == 0` and `k <= experts <= 1024`: `_topk_kernel_1tok`
  (`router_topk.py:84-145,187-204`), `grid=(1,)`, logits block `(1, experts)`, bias block
  `(experts,)`, outputs `(1, k)`, computing ranks from tiled compares and renormalizing with
  `weights / (jnp.sum(weights, axis=-1, keepdims=True) + eps) * scale`;
- otherwise: `_topk_kernel` (`router_topk.py:26-81,206-229`), gridded over token tiles of size
  `block` with `grid=(cdiv(tokens, block),)` and `dimension_semantics=("parallel",)`, logits block
  `(block, experts)` at `(i, 0)`, bias block `(experts,)` at `(0,)`, and transposed outputs
  `(k, tokens)` tiled by `(k, block)` at `(0, i)` (the final `weights.T, ids.T` at
  `router_topk.py:230` happens outside `pallas_call`). Each round finds the max and lowest tied f32
  expert id (exact for `experts <= 2^24`), gathers its unbiased score, writes row `r` of both
  output refs, accumulates `total = total + w` from zero, and masks the picked lane to `-inf`;
  renormalization computes `w_ref[...] * (scale / (total + eps))`.

Both kernels guard against NaN `choice` (`jnp.where(choice == choice, choice, finfo.min)`,
`router_topk.py:62,108`). Because memory holds reals (`D-CORE-REAL-MEM`), NaN inputs cannot be
stated and the guard is the identity on every value the model expresses; claims cover non-NaN
inputs (and finite `choice`, since `-inf` collides with the round loop's `-inf` mask).

`routerTopk_correct` and `routerTopkSpec_correct` prove `_topk_kernel` defined and equal to
`mathRow` on `[k, tokens]` for every `0 < block` (including partial edge tiles) and every shape in
`Supports`; `blockTokens_pos` shows the wrapper's `block` formula is positive.
`routerTopk1tok_correct` and `routerTopk1tokSpec_correct` prove `_topk_kernel_1tok` defined and
equal to `mathRow1tok` on `[1, k]` for every shape in `Supports1tok`. `RouterOps` keeps float
arithmetic opaque; `mathRow_exact_eq_mathRow1tok_exact` shows both paths agree under exact real
arithmetic (`RouterOps.exact`).
-/

namespace TpuKernelLean.Examples.RouterTopk

open TpuKernelLean.Pallas

noncomputable section

open Classical

/-! ### The tie rule and the selection order -/

section Order

variable {E : ℕ}

/-- Expert `j` comes before expert `e`: a higher biased score, or an equal one with a lower id
(`router_topk.py:6,89-91`). -/
def Before (c : Fin E → ℝ) (j e : Fin E) : Prop :=
  c e < c j ∨ (c j = c e ∧ j < e)

theorem before_irrefl (c : Fin E → ℝ) (e : Fin E) : ¬ Before c e e := by
  rintro (h | ⟨_, h⟩) <;> exact lt_irrefl _ h

theorem before_trans (c : Fin E → ℝ) {a b d : Fin E} (h₁ : Before c a b) (h₂ : Before c b d) :
    Before c a d := by
  rcases h₁ with h₁ | ⟨e₁, l₁⟩ <;> rcases h₂ with h₂ | ⟨e₂, l₂⟩
  · exact Or.inl (lt_trans h₂ h₁)
  · left
    rw [← e₂]
    exact h₁
  · left
    rw [e₁]
    exact h₂
  · exact Or.inr ⟨e₁.trans e₂, lt_trans l₁ l₂⟩

theorem before_total (c : Fin E → ℝ) {j e : Fin E} (h : j ≠ e) :
    Before c j e ∨ Before c e j := by
  rcases lt_trichotomy (c e) (c j) with hlt | heq | hgt
  · exact Or.inl (Or.inl hlt)
  · rcases lt_or_gt_of_ne h with hl | hl
    · exact Or.inl (Or.inr ⟨heq.symm, hl⟩)
    · exact Or.inr (Or.inr ⟨heq, hl⟩)
  · exact Or.inr (Or.inl hgt)

/-- Position of `e` in (choice descending, expert ascending) order: how many experts come before
it. -/
def rank (c : Fin E → ℝ) (e : Fin E) : ℕ :=
  (Finset.univ.filter fun j => Before c j e).card

theorem rank_lt_rank (c : Fin E → ℝ) {e e' : Fin E} (h : Before c e e') :
    rank c e < rank c e' := by
  apply Finset.card_lt_card
  rw [Finset.ssubset_iff_of_subset]
  · exact ⟨e, by simp [h], by simp [before_irrefl]⟩
  · intro j hj
    simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hj ⊢
    exact before_trans c hj h

theorem rank_lt_rank_iff (c : Fin E → ℝ) {e e' : Fin E} :
    rank c e < rank c e' ↔ Before c e e' := by
  refine ⟨fun h => ?_, rank_lt_rank c⟩
  by_cases he : e = e'
  · subst he
    exact absurd h (lt_irrefl _)
  · rcases before_total c he with h' | h'
    · exact h'
    · exact absurd (rank_lt_rank c h') (not_lt.mpr h.le)

theorem rank_injective (c : Fin E → ℝ) : Function.Injective (rank c) := by
  intro e e' h
  by_contra hne
  rcases before_total c hne with h' | h'
  · exact (rank_lt_rank c h').ne h
  · exact (rank_lt_rank c h').ne h.symm

theorem rank_lt (c : Fin E → ℝ) (e : Fin E) : rank c e < E := by
  have hss : (Finset.univ.filter fun j => Before c j e) ⊂ Finset.univ :=
    (Finset.ssubset_iff_of_subset (Finset.subset_univ _)).mpr
      ⟨e, Finset.mem_univ _, by simp [before_irrefl]⟩
  simpa [rank] using Finset.card_lt_card hss

/-- Every position `r < E` holds exactly one expert. -/
theorem existsUnique_rank (c : Fin E → ℝ) {r : ℕ} (hr : r < E) : ∃! e, rank c e = r := by
  have hinj : Function.Injective fun e : Fin E => (⟨rank c e, rank_lt c e⟩ : Fin E) :=
    fun e e' h => rank_injective c (by simpa using congrArg Fin.val h)
  obtain ⟨e, he⟩ := (Finite.injective_iff_surjective.mp hinj) ⟨r, hr⟩
  have he' : rank c e = r := by simpa using congrArg Fin.val he
  exact ⟨e, he', fun e' h => rank_injective c (h.trans he'.symm)⟩

/-- The expert at position `r < E`. -/
def atRankFin (c : Fin E → ℝ) (r : ℕ) (hr : r < E) : Fin E :=
  Fintype.choose (fun e => rank c e = r) (existsUnique_rank c hr)

theorem rank_atRankFin (c : Fin E → ℝ) (r : ℕ) (hr : r < E) : rank c (atRankFin c r hr) = r :=
  Fintype.choose_spec (fun e => rank c e = r) (existsUnique_rank c hr)

theorem atRankFin_eq (c : Fin E → ℝ) {r : ℕ} (hr : r < E) {e : Fin E} (h : rank c e = r) :
    atRankFin c r hr = e :=
  rank_injective c (by rw [rank_atRankFin, h])

/-- Id of the expert at position `r` (`0` past the end, never used: the spec needs `k ≤ E`). -/
def atRank (c : Fin E → ℝ) (r : ℕ) : ℕ :=
  if hr : r < E then (atRankFin c r hr).val else 0

theorem atRank_of_lt (c : Fin E → ℝ) {r : ℕ} (hr : r < E) :
    atRank c r = (atRankFin c r hr).val := by
  simp [atRank, hr]

theorem atRank_eq_of_rank (c : Fin E → ℝ) {e : Fin E} {r : ℕ} (h : rank c e = r) :
    atRank c r = e.val := by
  have hr : r < E := h ▸ rank_lt c e
  rw [atRank_of_lt c hr, atRankFin_eq c hr h]

/-- `v[i]` for `i < E` (`0` past the end). -/
def gatherAt (v : Fin E → ℝ) (i : ℕ) : ℝ :=
  if hi : i < E then v ⟨i, hi⟩ else 0

theorem gatherAt_val (v : Fin E → ℝ) (e : Fin E) : gatherAt v e.val = v e := by
  simp [gatherAt, e.isLt]

/-- Selected ids come out in selection order: position `i` before position `i'`. -/
theorem atRank_before_atRank (c : Fin E → ℝ) {i i' : ℕ} (h : i < i') (hi' : i' < E) :
    Before c (atRankFin c i (h.trans hi')) (atRankFin c i' hi') := by
  rw [← rank_lt_rank_iff, rank_atRankFin, rank_atRankFin]
  exact h

/-- No unselected expert beats a selected one: an expert `e` outside the first `k` positions
comes after every selected expert, by score or, on a tie, by id. -/
theorem atRank_before_unselected (c : Fin E → ℝ) {i k : ℕ} (hi : i < k) (e : Fin E)
    (he : k ≤ rank c e) :
    Before c (atRankFin c i ((lt_of_lt_of_le hi he).trans (rank_lt c e))) e := by
  rw [← rank_lt_rank_iff, rank_atRankFin]
  exact lt_of_lt_of_le hi he

end Order

/-! ### Grid ceiling division and wrapper block-size formula -/

/-- Ceiling division `pl.cdiv(a, b)` (`router_topk.py:219`), written without natural subtraction. -/
def cdiv (a b : ℕ) : ℕ :=
  if a % b = 0 then a / b else a / b + 1

/-- Token tile size chosen by `router_topk_jax` (`router_topk.py:20-23,206-208`):
`min(tokens, max(128, min(512, 524288 // experts) // 128 * 128))`. -/
def blockTokens (tokens experts : ℕ) : ℕ :=
  min tokens (max 128 (min 512 (524288 / experts) / 128 * 128))

/-- `blockTokens` is strictly positive whenever `0 < tokens`. -/
theorem blockTokens_pos {tokens experts : ℕ} (htok : 0 < tokens) :
    0 < blockTokens tokens experts := by
  unfold blockTokens
  exact lt_min htok (lt_of_lt_of_le (by decide : 0 < 128) (le_max_left 128 _))

theorem cdiv_pos {a b : ℕ} (ha : 0 < a) (hb : 0 < b) : 0 < cdiv a b := by
  unfold cdiv
  split_ifs with h
  · exact Nat.div_pos (Nat.le_of_dvd ha (Nat.dvd_of_mod_eq_zero h)) hb
  · exact Nat.succ_pos _

theorem le_cdiv_mul {a b : ℕ} (hb : 0 < b) : a ≤ cdiv a b * b := by
  unfold cdiv
  have hdm := Nat.div_add_mod a b
  have hmod : a % b < b := Nat.mod_lt a hb
  split_ifs with h
  · rw [h, Nat.add_zero] at hdm
    nlinarith
  · rw [Nat.add_mul, one_mul]
    nlinarith

theorem cdiv_mul_lt {a b : ℕ} (hb : 0 < b) : cdiv a b * b < a + b := by
  unfold cdiv
  have hdm := Nat.div_add_mod a b
  split_ifs with h
  · rw [h, Nat.add_zero] at hdm
    nlinarith
  · rw [Nat.add_mul, one_mul]
    have hpos : 0 < a % b := Nat.pos_of_ne_zero h
    nlinarith

theorem mul_lt_of_lt_cdiv {a b j : ℕ} (hb : 0 < b) (hj : j < cdiv a b) : j * b < a := by
  have h1 : (j + 1) * b ≤ cdiv a b * b := Nat.mul_le_mul_right b hj
  have h2 : cdiv a b * b < a + b := cdiv_mul_lt hb
  rw [Nat.add_mul, one_mul] at h1
  omega

theorem div_lt_cdiv {a b t : ℕ} (hb : 0 < b) (ht : t < a) : t / b < cdiv a b := by
  have h1 : t / b * b ≤ t := Nat.div_mul_le_self t b
  have h2 : a ≤ cdiv a b * b := le_cdiv_mul hb
  have h3 : t / b * b < cdiv a b * b := lt_of_le_of_lt h1 (lt_of_lt_of_le ht h2)
  exact Nat.lt_of_mul_lt_mul_right h3

theorem cdiv_eq_sub_div {a b : ℕ} (hb : 0 < b) : cdiv a b = (a + b - 1) / b := by
  unfold cdiv
  have hdm := Nat.div_add_mod a b
  have hmod : a % b < b := Nat.mod_lt a hb
  split_ifs with h
  · have hmul : a = b * (a / b) := by
      rw [h, Nat.add_zero] at hdm
      exact hdm.symm
    have h1 : a + b - 1 = b * (a / b) + (b - 1) := by omega
    rw [h1, Nat.mul_add_div hb, Nat.div_eq_of_lt (by omega : b - 1 < b), Nat.add_zero]
  · have hpos : 0 < a % b := Nat.pos_of_ne_zero h
    have h1 : a + b - 1 = b * (a / b + 1) + (a % b - 1) := by
      rw [Nat.mul_add, mul_one]
      omega
    rw [h1, Nat.mul_add_div hb, Nat.div_eq_of_lt (by omega : a % b - 1 < b), Nat.add_zero]

/-! ### Opaque operations and specifications -/

/-- Opaque TPU operations of `_topk_kernel` (`router_topk.py:47-81`) and `_topk_kernel_1tok`
(`router_topk.py:98-145`). Memory holds each value as a real (`D-CORE-REAL-MEM`). Hardware
assumptions for the bitwise claims: every scalar op is a deterministic function of its arguments,
independent of the token block size and other tokens, and `rowSum k` (Mosaic's
`jnp.sum(weights, axis=-1)` on `[1, k]` in `_topk_kernel_1tok`, `router_topk.py:142`) is
deterministic. Comparisons, `max`, `min` over f32 expert indices below `2^24`, `where`, and sums
with at most one non-zero term are exact on IEEE values and are modelled directly. -/
structure RouterOps where
  /-- `astype(float32)` and `astype(logits.dtype)` (`router_topk.py:50-52,102-104`). -/
  casts : CastOps
  /-- f32 `jnp.exp` (`router_topk.py:50,102`). -/
  exp : ℝ → ℝ
  /-- f32 `+` (`router_topk.py:50,59,78,81,102,106,142`). -/
  add : ℝ → ℝ → ℝ
  /-- f32 `/` (`router_topk.py:50,81,102,142`). -/
  div : ℝ → ℝ → ℝ
  /-- f32 `*` (`router_topk.py:81,143`). -/
  mul : ℝ → ℝ → ℝ
  /-- `jnp.sum(weights, axis=-1)` on `[1, k]` in `_topk_kernel_1tok` (`router_topk.py:142`). -/
  rowSum : (k : ℕ) → (Fin k → ℝ) → ℝ

/-- Exact real arithmetic instance of `RouterOps`. -/
def RouterOps.exact : RouterOps where
  casts := CastOps.exact
  exp := Real.exp
  add := (· + ·)
  div := (· / ·)
  mul := (· * ·)
  rowSum := fun _ v => ∑ j, v j

/-- `sigmoid` in f32, rounded to the logits dtype, promoted to f32
(`router_topk.py:49-53,101-105`). -/
def score (ops : RouterOps) (dtype : Dtype) (x : ℝ) : ℝ :=
  ops.casts.toF32 (ops.casts.cast dtype (ops.div 1 (ops.add 1 (ops.exp (-(ops.casts.toF32 x))))))

/-- Biased choice `scores + bias` (`router_topk.py:59,106`). `bias_ref` already holds f32 values
from `bias.reshape(experts).astype(jnp.float32)` (`router_topk.py:185`), so the redundant
`.astype(jnp.float32)` in `_topk_kernel_1tok` (`router_topk.py:106`) is an f32-to-f32 no-op. -/
def choice (ops : RouterOps) (dtype : Dtype) (x b : ℝ) : ℝ :=
  ops.add (score ops dtype x) b

/-- NaN guard `jnp.where(choice == choice, choice, jnp.finfo(jnp.float32).min)`
(`router_topk.py:62,108`). On real-valued memory (`D-CORE-REAL-MEM`), every value is non-NaN and
satisfies `x == x`, so the guard is the identity. -/
def nanGuard (x : ℝ) : ℝ := x

/-- Sequential left-fold sum `((0 + w 0) + w 1) + ... + w (k - 1)` matching
`total = jnp.zeros((1, tokens), jnp.float32); for r in range(k): total = total + w`
(`router_topk.py:66,78`). -/
def foldSum (ops : RouterOps) (k : ℕ) (w : ℕ → ℝ) : ℝ :=
  (List.range k).foldl (fun acc r => ops.add acc (w r)) 0

theorem foldSum_exact (k : ℕ) (w : ℕ → ℝ) :
    foldSum RouterOps.exact k w = ∑ j : Fin k, w j.val := by
  induction k with
  | zero => simp [foldSum]
  | succ k ih =>
    simp only [foldSum, List.range_succ, List.foldl_append, List.foldl_cons, List.foldl_nil,
      RouterOps.exact, Fin.sum_univ_castSucc, Fin.val_castSucc, Fin.val_last]
    exact congrArg (· + w k) ih

/-- Renormalization of `_topk_kernel` (`router_topk.py:66,78,80-81`): accumulate
`total = ((0 + w_0) + ... + w_{k-1})`, divide once `scale / (total + eps)`, then multiply each
weight by that factor. -/
def renormRow (ops : RouterOps) (k : ℕ) (renormalize : Bool) (eps scale : ℝ)
    (w : ℕ → ℝ) : ℕ → ℝ :=
  if renormalize then
    let inv := ops.div scale (ops.add (foldSum ops k w) eps)
    fun i => ops.mul (w i) inv
  else w

/-- Renormalization of `_topk_kernel_1tok` (`router_topk.py:141-143`):
`weights / (jnp.sum(weights, axis=-1, keepdims=True) + eps) * scale`. -/
def renormRow1tok (ops : RouterOps) (k : ℕ) (renormalize : Bool) (eps scale : ℝ)
    (w : ℕ → ℝ) : ℕ → ℝ :=
  if renormalize then
    fun i => ops.mul (ops.div (w i) (ops.add (ops.rowSum k fun j => w j.val) eps)) scale
  else w

/-- The specification of one token of `_topk_kernel`: `(weights, ids)` by rank slot `0..k-1`. Ids
are the experts at positions `0..k-1` of the biased order; weights are their unbiased scores,
renormalized in `_topk_kernel`'s operation order (`renormRow`). -/
def mathRow {E : ℕ} (ops : RouterOps) (dtype : Dtype) (k : ℕ) (renormalize : Bool)
    (eps scale : ℝ) (x b : Fin E → ℝ) : (ℕ → ℝ) × (ℕ → ℝ) :=
  let s : Fin E → ℝ := fun e => score ops dtype (x e)
  let c : Fin E → ℝ := fun e => choice ops dtype (x e) (b e)
  (renormRow ops k renormalize eps scale fun i => gatherAt s (atRank c i),
   fun i => (atRank c i : ℝ))

/-- The specification of the single token of `_topk_kernel_1tok`: the same ids and unbiased scores
as `mathRow`, renormalized in `_topk_kernel_1tok`'s operation order (`renormRow1tok`). -/
def mathRow1tok {E : ℕ} (ops : RouterOps) (dtype : Dtype) (k : ℕ) (renormalize : Bool)
    (eps scale : ℝ) (x b : Fin E → ℝ) : (ℕ → ℝ) × (ℕ → ℝ) :=
  let s : Fin E → ℝ := fun e => score ops dtype (x e)
  let c : Fin E → ℝ := fun e => choice ops dtype (x e) (b e)
  (renormRow1tok ops k renormalize eps scale fun i => gatherAt s (atRank c i),
   fun i => (atRank c i : ℝ))

/-- Under exact real arithmetic (`RouterOps.exact`), `_topk_kernel` and `_topk_kernel_1tok` agree
on every rank slot. Under IEEE float32 rounding with `renormalize = true`, the two paths differ
because `_topk_kernel` computes `w * (scale / (total + eps))` with a sequential left-fold sum while
`_topk_kernel_1tok` computes `w / (jnp.sum(weights, axis=-1) + eps) * scale`. -/
theorem mathRow_exact_eq_mathRow1tok_exact {E : ℕ} (dtype : Dtype) (k : ℕ) (renormalize : Bool)
    (eps scale : ℝ) (x b : Fin E → ℝ) (i : ℕ) :
    (mathRow RouterOps.exact dtype k renormalize eps scale x b).1 i =
        (mathRow1tok RouterOps.exact dtype k renormalize eps scale x b).1 i ∧
      (mathRow RouterOps.exact dtype k renormalize eps scale x b).2 i =
        (mathRow1tok RouterOps.exact dtype k renormalize eps scale x b).2 i := by
  refine ⟨?_, rfl⟩
  cases renormalize
  · rfl
  · simp only [mathRow, mathRow1tok, renormRow, renormRow1tok, ↓reduceIte, foldSum_exact]
    simp only [RouterOps.exact]
    ring

/-! ### Kernel bodies -/

section Kernel

variable {E : ℕ}

/-- `jnp.min` along the expert axis of a column whose non-tied entries hold `init`
(`router_topk.py:69-73`). Exact on the f32 expert iota whenever `E ≤ 2 ^ 24`. -/
def listMin (init : ℤ) (f : Fin E → ℤ) : ℤ :=
  (List.finRange E).foldl (fun a e => min a (f e)) init

/-- One token column of `_topk_kernel`'s round loop (`router_topk.py:66-79`): the masked choices,
the `k` rows written to `ids_ref` and `w_ref`, and the running sum `total`. -/
structure RoundState (E : ℕ) where
  choice : Fin E → WithBot ℝ
  ids : ℕ → ℤ
  weights : ℕ → ℝ
  total : ℝ

/-- Round `r` of `_topk_kernel`'s argmax-and-mask loop on one token column
(`router_topk.py:67-79`). Expert indices are held in f32 (`router_topk.py:63-65,70`) and cast back
to int32 (`router_topk.py:77`); for `E ≤ 2 ^ 24` every index `0..E - 1` and the sentinel `E` are
exact in f32, so the min, equality mask `hit = (expert == idx)`, and cast are exact on `ℤ`. -/
def roundStep (ops : RouterOps) (s : Fin E → ℝ) (st : RoundState E) (r : ℕ) : RoundState E :=
  let m := Finset.univ.sup st.choice
  let idx : ℤ := listMin (E : ℤ) fun e => if st.choice e = m then (e.val : ℤ) else (E : ℤ)
  let w : ℝ := ∑ e, if (e.val : ℤ) = idx then s e else 0
  { choice := fun e => if (e.val : ℤ) = idx then ⊥ else st.choice e
    ids := fun i => if i = r then idx else st.ids i
    weights := fun i => if i = r then w else st.weights i
    total := ops.add st.total w }

/-- Initial round state: unmasked choices, zero outputs, `total = 0` (`router_topk.py:66`). -/
def initState (c : Fin E → ℝ) : RoundState E :=
  { choice := fun e => (c e : WithBot ℝ)
    ids := fun _ => 0
    weights := fun _ => 0
    total := 0 }

/-- `k` rounds of `_topk_kernel` (`router_topk.py:67`). -/
def roundLoop (ops : RouterOps) (k : ℕ) (s c : Fin E → ℝ) : RoundState E :=
  (List.range k).foldl (roundStep ops s) (initState c)

/-- `_topk_kernel` (`router_topk.py:47-81`) on one token column `x` with bias `b`: returns
`(weights, ids)` indexed by rank row `0..k-1`. Every op in `_topk_kernel` acts along `axis=0`
(the expert axis of the transposed `[experts, block]` arrays), so each token column in a tile is
computed independently. -/
def roundCol (ops : RouterOps) (dtype : Dtype) (k : ℕ) (renormalize : Bool) (eps scale : ℝ)
    (x b : Fin E → ℝ) : (ℕ → ℝ) × (ℕ → ℝ) :=
  let s : Fin E → ℝ := fun e => score ops dtype (x e)
  let c : Fin E → ℝ := fun e => nanGuard (choice ops dtype (x e) (b e))
  let st := roundLoop ops k s c
  let weights : ℕ → ℝ :=
    if renormalize then
      let inv := ops.div scale (ops.add st.total eps)
      fun r => ops.mul (st.weights r) inv
    else st.weights
  (weights, fun r => (st.ids r : ℝ))

/-- `before` of `_topk_kernel_1tok` (`router_topk.py:118-126`): lane `j` counts toward the rank of
lane `e` on `>=` from an earlier 128-lane tile, on `>` from a later one, and in the same tile on
`>` or a tie at a lower position. -/
def tileBefore (c : Fin E → ℝ) (j e : Fin E) : Prop :=
  if j.val / 128 < e.val / 128 then c e ≤ c j
  else if e.val / 128 < j.val / 128 then c e < c j
  else c e < c j ∨ (c j = c e ∧ j.val % 128 < e.val % 128)

/-- `rank` of `_topk_kernel_1tok` (`router_topk.py:114-128`): the count of lanes before `e`, summed
over all 128-lane tiles (integer sums, exact when `E % 128 = 0`). -/
def tileRank (c : Fin E → ℝ) (e : Fin E) : ℕ :=
  ∑ j, if tileBefore c j e then 1 else 0

/-- `_topk_kernel_1tok` (`router_topk.py:98-145`) on the single token row `x` with bias `b`:
slot `i` sums the expert id and unbiased score of the lane of rank `i`, then renormalizes with
`renormRow1tok` (`router_topk.py:141-143`). -/
def rankRow (ops : RouterOps) (dtype : Dtype) (k : ℕ) (renormalize : Bool) (eps scale : ℝ)
    (x b : Fin E → ℝ) : (ℕ → ℝ) × (ℕ → ℝ) :=
  let s : Fin E → ℝ := fun e => score ops dtype (x e)
  let c : Fin E → ℝ := fun e => nanGuard (choice ops dtype (x e) (b e))
  (renormRow1tok ops k renormalize eps scale fun i => ∑ e, if tileRank c e = i then s e else 0,
   fun i => (((∑ e, if tileRank c e = i then (e.val : ℤ) else 0 : ℤ)) : ℝ))

end Kernel

/-! ### `GridSpec`s, `Body`s, and shape preconditions -/

/-- `pl.BlockSpec((block, experts), lambda i: (i, 0))` for `logits` in `_topk_kernel`
(`router_topk.py:220`). -/
def logitsSpec (block experts : ℕ) : BlockSpec :=
  { blockShape := [block, experts], indexMap := fun g _ => [((g.getD 0 0 : ℕ) : ℤ), 0] }

/-- `pl.BlockSpec((experts,), lambda i: (0,))` for the 1-D f32 `bias` (`router_topk.py:186`). -/
def biasSpec (experts : ℕ) : BlockSpec :=
  { blockShape := [experts], indexMap := fun _ _ => [0] }

/-- `pl.BlockSpec((k, block), lambda i: (0, i))` for both `[k, tokens]` outputs of `_topk_kernel`
(`router_topk.py:212,216-217,221`). -/
def outSpec (k block : ℕ) : BlockSpec :=
  { blockShape := [k, block], indexMap := fun g _ => [0, ((g.getD 0 0 : ℕ) : ℤ)] }

/-- `pallas_call` of `_topk_kernel` (`router_topk.py:213-229`): `grid=(cdiv(tokens, block),)` with
`dimension_semantics=("parallel",)`, inputs `logits [tokens, experts]` and `bias [experts]`,
outputs f32 `weights [k, tokens]` and int32 `ids [k, tokens]`, no aliases, no scratch. The
wrapper's `weights.T, ids.T` (`router_topk.py:230`) is outside `pallas_call`. -/
def gridSpec (tokens block experts k : ℕ) (lBuf bBuf wBuf iBuf : BufId) : GridSpec :=
  { grid := [cdiv tokens block]
    inSpecs :=
      [ (⟨lBuf, [tokens, experts]⟩, logitsSpec block experts),
        (⟨bBuf, [experts]⟩, biasSpec experts) ]
    outSpecs :=
      [ (⟨wBuf, [k, tokens]⟩, outSpec k block),
        (⟨iBuf, [k, tokens]⟩, outSpec k block) ]
    dimSemantics := [.parallel] }

/-- Pallas body of `_topk_kernel` (`router_topk.py:26-81`): output element `[r, bt]` is rank row `r`
of `roundCol` on local token `bt` of the `[block, experts]` logits tile and the `[experts]` bias. -/
def body (ops : RouterOps) (dtype : Dtype) (experts k : ℕ) (renormalize : Bool)
    (eps scale : ℝ) : Body :=
  fun _ _ ins _ =>
    let col := fun bt : ℕ => roundCol (E := experts) ops dtype k renormalize eps scale
      (fun e => (ins.getD 0 fun _ => 0) [bt, e.val]) (fun e => (ins.getD 1 fun _ => 0) [e.val])
    [fun loc => (col (loc.getD 1 0)).1 (loc.getD 0 0),
     fun loc => (col (loc.getD 1 0)).2 (loc.getD 0 0)]

/-- Pallas semantics of `_topk_kernel`'s `pallas_call` (`none` on undefined behaviour). -/
def routerTopkRun (ops : RouterOps) (dtype : Dtype) (tokens block experts k : ℕ)
    (renormalize : Bool) (eps scale : ℝ) (lBuf bBuf wBuf iBuf : BufId) :
    (ℕ → ℝ) → Mem → Option Mem :=
  pallasCall (gridSpec tokens block experts k lBuf bBuf wBuf iBuf)
    (body ops dtype experts k renormalize eps scale)

/-- `pl.BlockSpec((1, experts), lambda i: (0, 0))` for `logits` in `_topk_kernel_1tok`
(`router_topk.py:196`). -/
def logits1tokSpec (experts : ℕ) : BlockSpec :=
  { blockShape := [1, experts], indexMap := fun _ _ => [0, 0] }

/-- `pl.BlockSpec((1, k), lambda i: (0, 0))` for both `[1, k]` outputs of `_topk_kernel_1tok`
(`router_topk.py:188,191-194,197`). -/
def out1tokSpec (k : ℕ) : BlockSpec :=
  { blockShape := [1, k], indexMap := fun _ _ => [0, 0] }

/-- `pallas_call` of `_topk_kernel_1tok` (`router_topk.py:187-204`): `grid=(1,)`, inputs
`logits [1, experts]` and `bias [experts]`, outputs f32 `weights [1, k]` and int32 `ids [1, k]`,
no aliases, no scratch, default `dimension_semantics`. -/
def gridSpec1tok (experts k : ℕ) (lBuf bBuf wBuf iBuf : BufId) : GridSpec :=
  { grid := [1]
    inSpecs :=
      [ (⟨lBuf, [1, experts]⟩, logits1tokSpec experts),
        (⟨bBuf, [experts]⟩, biasSpec experts) ]
    outSpecs :=
      [ (⟨wBuf, [1, k]⟩, out1tokSpec k),
        (⟨iBuf, [1, k]⟩, out1tokSpec k) ] }

/-- Pallas body of `_topk_kernel_1tok` (`router_topk.py:84-145`): output element `[0, i]` is slot
`i` of `rankRow` on logits row `0` and the bias. -/
def body1tok (ops : RouterOps) (dtype : Dtype) (experts k : ℕ) (renormalize : Bool)
    (eps scale : ℝ) : Body :=
  fun _ _ ins _ =>
    let row := rankRow (E := experts) ops dtype k renormalize eps scale
      (fun e => (ins.getD 0 fun _ => 0) [0, e.val]) (fun e => (ins.getD 1 fun _ => 0) [e.val])
    [fun loc => row.1 (loc.getD 1 0),
     fun loc => row.2 (loc.getD 1 0)]

/-- Pallas semantics of `_topk_kernel_1tok`'s `pallas_call` (`none` on undefined behaviour). -/
def routerTopk1tokRun (ops : RouterOps) (dtype : Dtype) (experts k : ℕ) (renormalize : Bool)
    (eps scale : ℝ) (lBuf bBuf wBuf iBuf : BufId) : (ℕ → ℝ) → Mem → Option Mem :=
  pallasCall (gridSpec1tok experts k lBuf bBuf wBuf iBuf)
    (body1tok ops dtype experts k renormalize eps scale)

/-- Shapes covered by `_topk_kernel` (`router_topk.py:26-81,206-229`). `0 < tokens` and `0 < k`
give non-empty grid and blocks (`PAL-GRID-EMPTY`); `k ≤ experts` makes top-k defined (otherwise the
round loop would re-pick masked lanes); `experts ≤ 2 ^ 24` ensures every expert index `0..experts-1`
and the sentinel `jnp.float32(experts)` (`router_topk.py:63-65,70`) are exact and distinct in IEEE
float32. -/
structure Supports (tokens experts k : ℕ) : Prop where
  tokens_pos : 0 < tokens
  k_pos : 0 < k
  k_le : k ≤ experts
  experts_f32_exact : experts ≤ 2 ^ 24

/-- Shapes covered by `_topk_kernel_1tok` (`router_topk.py:84-145,187-204`). Matches the wrapper
guard `tokens == 1 and experts % 128 == 0 and k <= experts <= 1024` (`router_topk.py:187`) plus
`0 < k` (`PAL-GRID-EMPTY`). -/
structure Supports1tok (experts k : ℕ) : Prop where
  k_pos : 0 < k
  k_le : k ≤ experts
  experts_mod : experts % 128 = 0
  experts_le : experts ≤ 1024

/-! ### The selection proofs -/

section Proofs

variable {E : ℕ}

private theorem foldl_min_eq {α : Type*} (f : α → ℤ) (v : ℤ) :
    ∀ (l : List α) (a : ℤ), (∀ x ∈ l, v ≤ f x) → v ≤ a → (a = v ∨ ∃ x ∈ l, f x = v) →
      l.foldl (fun a x => min a (f x)) a = v
  | [], a, _, _, h => by simpa using h
  | x :: l, a, hl, ha, h => by
    simp only [List.foldl_cons]
    have hx : v ≤ f x := hl x (by simp)
    apply foldl_min_eq f v l
    · intro y hy
      exact hl y (by simp [hy])
    · exact le_min ha hx
    · rcases h with rfl | ⟨y, hy, hfy⟩
      · exact Or.inl (min_eq_left hx)
      · rcases List.mem_cons.mp hy with rfl | hy'
        · left
          rw [hfy]
          exact min_eq_right ha
        · exact Or.inr ⟨y, hy', hfy⟩

/-- `listMin` is attained at `e₀` when `f e₀` is below `init` and every `f e`. -/
theorem listMin_eq (init : ℤ) (f : Fin E → ℤ) (e₀ : Fin E) (hle : ∀ e, f e₀ ≤ f e)
    (hinit : f e₀ ≤ init) : listMin init f = f e₀ :=
  foldl_min_eq f (f e₀) (List.finRange E) init (fun e _ => hle e) hinit
    (Or.inr ⟨e₀, List.mem_finRange e₀, rfl⟩)

/-- The one-token kernel's tiled compare is the tie rule (`router_topk.py:118-126`). -/
theorem tileBefore_iff (c : Fin E → ℝ) (j e : Fin E) : tileBefore c j e ↔ Before c j e := by
  unfold tileBefore Before
  split_ifs with h1 h2
  · have hje : j < e := by
      rw [Fin.lt_def]
      omega
    constructor
    · intro h
      rcases h.lt_or_eq with h | h
      · exact Or.inl h
      · exact Or.inr ⟨h.symm, hje⟩
    · rintro (h | ⟨h, _⟩)
      · exact h.le
      · exact h.symm.le
  · have hej : e < j := by
      rw [Fin.lt_def]
      omega
    constructor
    · exact Or.inl
    · rintro (h | ⟨_, h⟩)
      · exact h
      · exact absurd (h.trans hej) (lt_irrefl _)
  · have hiff : j.val % 128 < e.val % 128 ↔ j < e := by
      rw [Fin.lt_def]
      omega
    rw [hiff]

theorem tileRank_eq_rank (c : Fin E → ℝ) (e : Fin E) : tileRank c e = rank c e := by
  unfold tileRank rank
  rw [Finset.card_filter]
  exact Finset.sum_congr rfl fun j _ => if_congr (tileBefore_iff c j e) rfl rfl

/-- Rank path, ids: slot `i` holds the expert of rank `i`. -/
theorem sum_rank_id (c : Fin E → ℝ) {i : ℕ} (hi : i < E) :
    (∑ e, if rank c e = i then (e.val : ℤ) else 0) = ((atRankFin c i hi).val : ℤ) := by
  rw [Finset.sum_eq_single (atRankFin c i hi)]
  · rw [ite_eq_left (rank_atRankFin c i hi)]
  · intro e _ hne
    rw [ite_eq_right]
    intro h
    exact hne (atRankFin_eq c hi h).symm
  · intro h
    exact absurd (Finset.mem_univ _) h

/-- Rank path, weights: slot `i` holds the score of the expert of rank `i`. -/
theorem sum_rank_score (c s : Fin E → ℝ) {i : ℕ} (hi : i < E) :
    (∑ e, if rank c e = i then s e else 0) = s (atRankFin c i hi) := by
  rw [Finset.sum_eq_single (atRankFin c i hi)]
  · rw [ite_eq_left (rank_atRankFin c i hi)]
  · intro e _ hne
    rw [ite_eq_right]
    intro h
    exact hne (atRankFin_eq c hi h).symm
  · intro h
    exact absurd (Finset.mem_univ _) h

/-- Round `r` picks the expert of rank `r`, given that the experts of ranks `0..r-1` are masked:
the max is its biased score, every other lane tied with it has a higher id, and `total` adds its
unbiased score. -/
theorem roundStep_spec (ops : RouterOps) (s c : Fin E → ℝ) (st : RoundState E) (r : ℕ)
    (hr : r < E)
    (hch : ∀ e, st.choice e = if rank c e < r then ⊥ else (c e : WithBot ℝ)) :
    let st' := roundStep ops s st r
    (∀ e, st'.choice e = if rank c e < r + 1 then ⊥ else (c e : WithBot ℝ)) ∧
      (∀ i, st'.ids i = if i = r then ((atRankFin c r hr).val : ℤ) else st.ids i) ∧
      (∀ i, st'.weights i = if i = r then s (atRankFin c r hr) else st.weights i) ∧
      st'.total = ops.add st.total (s (atRankFin c r hr)) := by
  set es := atRankFin c r hr with hes
  have hrank : rank c es = r := rank_atRankFin c r hr
  have hafter : ∀ e, r ≤ rank c e → e ≠ es → Before c es e := by
    intro e hre hne
    rw [← rank_lt_rank_iff, hrank]
    rcases hre.lt_or_eq with h | h
    · exact h
    · exact absurd (atRankFin_eq c hr h.symm).symm hne
  have hle : ∀ e, r ≤ rank c e → c e ≤ c es := by
    intro e hre
    by_cases hne : e = es
    · rw [hne]
    · rcases hafter e hre hne with h | ⟨h, _⟩
      · exact h.le
      · exact h.symm.le
  have hm : Finset.univ.sup st.choice = (c es : WithBot ℝ) := by
    apply le_antisymm
    · apply Finset.sup_le
      intro e _
      rw [hch e]
      split_ifs with h
      · exact bot_le
      · exact WithBot.coe_le_coe.mpr (hle e (not_lt.mp h))
    · have h := Finset.le_sup (f := st.choice) (Finset.mem_univ es)
      rwa [hch es, ite_eq_right (by omega)] at h
  have htied : ∀ e, st.choice e = (c es : WithBot ℝ) ↔ r ≤ rank c e ∧ c e = c es := by
    intro e
    rw [hch e]
    split_ifs with h
    · simp only [WithBot.bot_ne_coe, false_iff, not_and]
      intro h'
      omega
    · rw [WithBot.coe_inj]
      exact ⟨fun h' => ⟨not_lt.mp h, h'⟩, fun h' => h'.2⟩
  have hmin : ∀ e, r ≤ rank c e → c e = c es → es.val ≤ e.val := by
    intro e hre hce
    by_cases hne : e = es
    · rw [hne]
    · rcases hafter e hre hne with h | ⟨_, h⟩
      · exact absurd hce (ne_of_lt h)
      · exact h.le
  have hes_tied : r ≤ rank c es ∧ c es = c es := ⟨hrank.ge, rfl⟩
  have hidx : listMin (E : ℤ) (fun e =>
      if st.choice e = Finset.univ.sup st.choice then (e.val : ℤ) else (E : ℤ)) = es.val := by
    simp only [hm, htied]
    rw [listMin_eq _ _ es]
    · rw [ite_eq_left hes_tied]
    · intro e
      rw [ite_eq_left hes_tied]
      split_ifs with h
      · exact_mod_cast hmin e h.1 h.2
      · exact_mod_cast es.isLt.le
    · rw [ite_eq_left hes_tied]
      exact_mod_cast es.isLt.le
  have hw : (∑ e : Fin E, if (e.val : ℤ) = (es.val : ℤ) then s e else 0) = s es := by
    simp only [Nat.cast_inj, Fin.val_inj]
    rw [Finset.sum_ite_eq']
    simp
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro e
    simp only [roundStep]
    rw [hidx]
    by_cases he : e = es
    · subst he
      simp [hrank]
    · have hne : (e.val : ℤ) ≠ es.val := by
        intro h
        exact he (Fin.ext (by exact_mod_cast h))
      rw [ite_eq_right hne, hch e]
      have hrne : rank c e ≠ r := fun h => he (atRankFin_eq c hr h).symm
      by_cases hlt : rank c e < r
      · rw [ite_eq_left hlt, ite_eq_left (by omega)]
      · rw [ite_eq_right hlt, ite_eq_right (by omega)]
  · intro i
    simp only [roundStep]
    rw [hidx]
  · intro i
    simp only [roundStep]
    rw [hidx, hw]
  · simp only [roundStep]
    rw [hidx, hw]

/-- After `r ≤ E` rounds, the experts of ranks `0..r-1` are masked, sit in rows `0..r-1`, and
`total` equals the sequential left-fold sum of their unbiased scores. -/
theorem roundLoop_spec (ops : RouterOps) (s c : Fin E → ℝ) :
    ∀ r, r ≤ E →
      let st := (List.range r).foldl (roundStep ops s) (initState c)
      (∀ e, st.choice e = if rank c e < r then ⊥ else (c e : WithBot ℝ)) ∧
        (∀ i, st.ids i = if i < r then (atRank c i : ℤ) else 0) ∧
        (∀ i, st.weights i = if i < r then gatherAt s (atRank c i) else 0) ∧
        st.total = foldSum ops r (fun i => gatherAt s (atRank c i))
  | 0, _ => by simp [initState, foldSum]
  | r + 1, hr => by
    obtain ⟨hch, hids, hws, htot⟩ := roundLoop_spec ops s c r (by omega)
    obtain ⟨hch', hids', hws', htot'⟩ := roundStep_spec ops s c _ r (by omega) hch
    simp only [List.range_succ, List.foldl_append, List.foldl_cons, List.foldl_nil]
    refine ⟨hch', ?_, ?_, ?_⟩
    · intro i
      rw [hids', hids]
      by_cases hi : i = r
      · subst hi
        simp [atRank_of_lt c (show i < E by omega)]
      · rw [ite_eq_right hi]
        by_cases hlt : i < r
        · rw [ite_eq_left hlt, ite_eq_left (by omega)]
        · rw [ite_eq_right hlt, ite_eq_right (by omega)]
    · intro i
      rw [hws', hws]
      by_cases hi : i = r
      · subst hi
        simp [atRank_of_lt c (show i < E by omega), gatherAt_val]
      · rw [ite_eq_right hi]
        by_cases hlt : i < r
        · rw [ite_eq_left hlt, ite_eq_left (by omega)]
        · rw [ite_eq_right hlt, ite_eq_right (by omega)]
    · rw [htot', htot]
      simp only [foldSum, List.range_succ, List.foldl_append, List.foldl_cons, List.foldl_nil]
      rw [atRank_of_lt c (show r < E by omega), gatherAt_val]

theorem renormRow1tok_congr (ops : RouterOps) (k : ℕ) (renormalize : Bool) (eps scale : ℝ)
    {w w' : ℕ → ℝ} (h : ∀ j, j < k → w j = w' j) {i : ℕ} (hi : i < k) :
    renormRow1tok ops k renormalize eps scale w i =
      renormRow1tok ops k renormalize eps scale w' i := by
  have hsum : (fun j : Fin k => w j.val) = fun j => w' j.val := funext fun j => h j.val j.isLt
  cases renormalize <;> simp [renormRow1tok, hsum, h i hi]

/-- `_topk_kernel` on one token column computes `mathRow` on the first `k` rank rows. -/
theorem roundCol_eq_mathRow (ops : RouterOps) (dtype : Dtype) (k : ℕ) (hk : k ≤ E)
    (renormalize : Bool) (eps scale : ℝ) (x b : Fin E → ℝ) {r : ℕ} (hr : r < k) :
    (roundCol ops dtype k renormalize eps scale x b).1 r =
        (mathRow ops dtype k renormalize eps scale x b).1 r ∧
      (roundCol ops dtype k renormalize eps scale x b).2 r =
        (mathRow ops dtype k renormalize eps scale x b).2 r := by
  simp only [roundCol, mathRow, nanGuard]
  obtain ⟨-, hids, hws, htot⟩ := roundLoop_spec ops
    (fun e => score ops dtype (x e)) (fun e => choice ops dtype (x e) (b e)) k hk
  refine ⟨?_, ?_⟩
  · cases renormalize
    · simp only [Bool.false_eq_true, ↓reduceIte, renormRow]
      exact (hws r).trans (ite_eq_left hr)
    · simp only [↓reduceIte, renormRow]
      rw [show (roundLoop ops k _ _).total =
        foldSum ops k (fun i => gatherAt (fun e => score ops dtype (x e))
          (atRank (fun e => choice ops dtype (x e) (b e)) i)) from htot]
      rw [show (roundLoop ops k _ _).weights r =
        gatherAt (fun e => score ops dtype (x e))
          (atRank (fun e => choice ops dtype (x e) (b e)) r) from (hws r).trans (ite_eq_left hr)]
  · simp [roundLoop, hids, hr]

/-- `_topk_kernel_1tok` on its single token row computes `mathRow1tok` on the first `k` slots. -/
theorem rankRow_eq_mathRow1tok (ops : RouterOps) (dtype : Dtype) (k : ℕ) (hk : k ≤ E)
    (renormalize : Bool) (eps scale : ℝ) (x b : Fin E → ℝ) {i : ℕ} (hi : i < k) :
    (rankRow ops dtype k renormalize eps scale x b).1 i =
        (mathRow1tok ops dtype k renormalize eps scale x b).1 i ∧
      (rankRow ops dtype k renormalize eps scale x b).2 i =
        (mathRow1tok ops dtype k renormalize eps scale x b).2 i := by
  simp only [rankRow, mathRow1tok, nanGuard, tileRank_eq_rank]
  refine ⟨renormRow1tok_congr ops k renormalize eps scale (fun j hj => ?_) hi, ?_⟩
  · rw [sum_rank_score _ _ (show j < E by omega), atRank_of_lt _ (show j < E by omega),
      gatherAt_val]
  · rw [sum_rank_id _ (show i < E by omega), atRank_of_lt _ (show i < E by omega)]
    simp

end Proofs

/-! ### Gridded round kernel (`_topk_kernel`) `pallas_call` -/

/-- An in-bounds element `(r, t)` of a `[k, tokens]` output array lies in column block `t / block`. -/
private theorem addrInBlock_colBlock {buf : BufId} {k tokens block r t i : ℕ}
    (hblk : 0 < block) (hr : r < k) (ht : t < tokens) :
    addrInBlock ⟨buf, [k, tokens]⟩ [k, block] [0, i] (r * tokens + t) =
      decide (i = t / block) := by
  have hlt : r * tokens + t < k * tokens := by nlinarith
  have key : (i * block ≤ t ∧ t < (i + 1) * block) ↔ i = t / block := by
    constructor
    · rintro ⟨h1, h2⟩
      exact (Nat.div_eq_of_lt_le h1 h2).symm
    · rintro rfl
      refine ⟨Nat.div_mul_le_self t block, ?_⟩
      rw [Nat.succ_mul]
      exact Nat.lt_div_mul_add hblk
  simp [addrInBlock, unflatCoord_two k tokens r t ht, coordInBlock, hlt, hr, key]

/-- Reading `(r, t)` after storing every `outSpec k block` column block of a `[k, tokens]` output
in grid order returns the value written by step `t / block`. -/
private theorem seqOut_colBlock_read {buf : BufId} {k tokens block : ℕ} (hblk : 0 < block)
    (val : List ℕ → List ℕ → ℝ) (sc : ℕ → ℤ) (m : Mem) (r : Fin k) (t : Fin tokens) :
    (seqOut (⟨buf, [k, tokens]⟩, outSpec k block) val sc
      (gridPoints [cdiv tokens block]) m).read buf (r.val * tokens + t.val) =
      val [t.val / block] [r.val, t.val - t.val / block * block] := by
  obtain ⟨l₁, l₂, hsplit, hl₂⟩ := range_split _ (t.val / block) (div_lt_cdiv hblk t.isLt)
  simp only [seqOut, gridPoints_one, List.foldl_map, hsplit]
  have hidx : ∀ i : ℕ, (outSpec k block).blockIdx [i] sc = [0, i] := fun i => by
    simp [BlockSpec.blockIdx, outSpec]
  simp only [hidx]
  refine (foldl_storeBlock_read_last ⟨buf, [k, tokens]⟩ [k, block] (fun i => [0, i])
    (fun i => val [i]) (r.val * tokens + t.val) l₁ l₂ (t.val / block) m
    (by rw [addrInBlock_colBlock hblk r.isLt t.isLt]; simp)
    (by
      intro y hy
      rw [addrInBlock_colBlock hblk r.isLt t.isLt]
      have := (hl₂ y hy).1
      simp only [decide_eq_false_iff_not]
      omega)).trans ?_
  rw [unflatCoord_two k tokens r.val t.val t.isLt]
  simp [localCoord]

theorem wellDefined (ops : RouterOps) (dtype : Dtype) (tokens block experts k : ℕ)
    (htok : 0 < tokens) (hblk : 0 < block) (hE : 0 < experts) (hk : 0 < k) (renormalize : Bool)
    (eps scale : ℝ) (lBuf bBuf wBuf iBuf : BufId) (hwi : wBuf ≠ iBuf) (hwl : wBuf ≠ lBuf)
    (hwb : wBuf ≠ bBuf) (hil : iBuf ≠ lBuf) (hib : iBuf ≠ bBuf) (m0 : Mem) :
    (gridSpec tokens block experts k lBuf bBuf wBuf iBuf).WellDefined
      (body ops dtype experts k renormalize eps scale) m0 := by
  have hlen : (gridPoints [cdiv tokens block]).length = cdiv tokens block := by
    simp [gridPoints_length]
  constructor
  · intro d hd
    simp only [gridSpec, List.mem_singleton] at hd
    subst hd
    exact cdiv_pos htok hblk
  · intro p hp
    simp only [gridSpec, List.cons_append, List.nil_append, List.mem_cons, List.not_mem_nil,
      or_false] at hp
    rcases hp with rfl | rfl | rfl | rfl <;>
      simp [logitsSpec, biasSpec, outSpec, hblk, hE, hk]
  · intro j hj p hp
    simp only [gridSpec, hlen] at hj
    have hjz : (j : ℤ) * block < tokens := by exact_mod_cast mul_lt_of_lt_cdiv hblk hj
    simp only [gridSpec, List.cons_append, List.nil_append, List.mem_cons, List.not_mem_nil,
      or_false] at hp
    rcases hp with rfl | rfl | rfl | rfl <;>
      simp only [GridSpec.idxAt, gridSpec, gridPoints_one_getD _ j hj,
        logitsSpec, biasSpec, outSpec] <;>
      simp [blockOk, hblk, hE, hk, hjz]
  · intro p hp
    simp only [gridSpec, List.mem_cons, List.not_mem_nil, or_false] at hp
    rcases hp with rfl | rfl <;>
      · apply noRevisit_of_nodup
        simp only [gridSpec, hlen]
        apply List.Nodup.map_on _ List.nodup_range
        intro a ha b hb hab
        simp only [List.mem_range] at ha hb
        simp only [GridSpec.idxAt, outSpec, gridPoints_one_getD _ a ha,
          gridPoints_one_getD _ b hb] at hab
        simpa using hab
  · intro _ _ _ _
    rfl
  · intro _ _ _ _ i hi o ho hov
    simp only [gridSpec, List.mem_cons, List.not_mem_nil, or_false] at hi ho
    rcases hi with rfl | rfl <;> rcases ho with rfl | rfl
    · exact hwl.symm hov.1
    · exact hil.symm hov.1
    · exact hwb.symm hov.1
    · exact hib.symm hov.1
  · refine GridSpec.AliasesValid.of_empty rfl (by simp [gridSpec, hwi]) ?_ (by simp [gridSpec])
    intro inp hinp outp houtp
    simp only [gridSpec, List.mem_cons, List.not_mem_nil, or_false] at hinp houtp
    rcases hinp with rfl | rfl <;> rcases houtp with rfl | rfl
    · exact hwl.symm
    · exact hil.symm
    · exact hwb.symm
    · exact hib.symm
  · rfl
  · rfl
  · intro pg₁ h₁ pg₂ h₂ hne ag₁ _ ag₂ _ o₁ ho₁ o₂ ho₂ hov
    simp only [gridSpec, GridSpec.parGrid, GridSpec.numParallel, List.takeWhile,
      DimSemantics.isParallel, List.length_cons, List.length_nil, List.take_succ_cons,
      List.take_zero, gridPoints_one, List.mem_map, List.mem_range] at h₁ h₂
    obtain ⟨i₁, _, rfl⟩ := h₁
    obtain ⟨i₂, _, rfl⟩ := h₂
    simp only [gridSpec, List.mem_cons, List.not_mem_nil, or_false] at ho₁ ho₂
    obtain ⟨hbuf, a, ha₁, ha₂⟩ := hov
    have hdisj : ∀ (buf : BufId),
        addrInBlock ⟨buf, [k, tokens]⟩ [k, block] [0, i₁] a = true →
        addrInBlock ⟨buf, [k, tokens]⟩ [k, block] [0, i₂] a = true → False := by
      intro buf h1 h2
      have hlt : a < k * tokens := by
        simp only [addrInBlock, Bool.and_eq_true, decide_eq_true_eq, List.prod_cons,
          List.prod_nil, mul_one] at h1
        exact h1.1
      have hr : a / tokens < k := (Nat.div_lt_iff_lt_mul htok).mpr hlt
      have ht : a % tokens < tokens := Nat.mod_lt a htok
      have haeq : (a / tokens) * tokens + a % tokens = a := by
        rw [Nat.mul_comm]
        exact Nat.div_add_mod a tokens
      rw [← haeq, addrInBlock_colBlock hblk hr ht, decide_eq_true_eq] at h1 h2
      exact hne (by rw [h1, h2])
    rcases ho₁ with rfl | rfl <;> rcases ho₂ with rfl | rfl
    · simp only [BlockSpec.blockIdx, outSpec, List.cons_append, List.getD_cons_zero,
        List.map_cons, List.map_nil, Int.toNat_natCast, Int.toNat_zero] at ha₁ ha₂
      exact hdisj wBuf ha₁ ha₂
    · exact absurd hbuf hwi
    · exact absurd hbuf.symm hwi
    · simp only [BlockSpec.blockIdx, outSpec, List.cons_append, List.getD_cons_zero,
        List.map_cons, List.map_nil, Int.toNat_natCast, Int.toNat_zero] at ha₁ ha₂
      exact hdisj iBuf ha₁ ha₂
  · intro _ _ _ _ _ _ _ _ _ i hi o ho hov
    simp only [gridSpec, List.mem_cons, List.not_mem_nil, or_false] at hi ho
    rcases hi with rfl | rfl <;> rcases ho with rfl | rfl
    · exact hwl.symm hov.1
    · exact hil.symm hov.1
    · exact hwb.symm hov.1
    · exact hib.symm hov.1
  · intro _ _ _ _ _ _ _ _ _ _ _ _
    rfl

theorem storeOnly (ops : RouterOps) (dtype : Dtype) (tokens block experts k : ℕ)
    (renormalize : Bool) (eps scale : ℝ) (lBuf bBuf wBuf iBuf : BufId) (hwi : wBuf ≠ iBuf)
    (hwl : wBuf ≠ lBuf) (hwb : wBuf ≠ bBuf) (hil : iBuf ≠ lBuf) (hib : iBuf ≠ bBuf) :
    StoreOnly (gridSpec tokens block experts k lBuf bBuf wBuf iBuf)
      (body ops dtype experts k renormalize eps scale) where
  outs_nodup := by simp [gridSpec, hwi]
  ins_disjoint := by
    intro p hp o ho
    simp only [gridSpec, List.mem_cons, List.not_mem_nil, or_false] at hp ho
    rcases hp with rfl | rfl <;> rcases ho with rfl | rfl
    · exact hwl.symm
    · exact hil.symm
    · exact hwb.symm
    · exact hib.symm
  ignores_prev := fun _ _ _ _ => rfl

/-- End-to-end correctness of `_topk_kernel`'s `pallas_call` (`router_topk.py:26-81,206-229`):
for every shape in `Supports`, every positive token tile size `block` (including partial last
tiles, with `blockTokens_pos` covering the wrapper's formula), and every `RouterOps`, the parallel
run is defined; output element `(r, t)` of `weights [k, tokens]` and `ids [k, tokens]` is rank row
`r` of `mathRow` on logits row `t` and the bias; and memory outside the two output buffers is
unchanged. (The wrapper transposes the outputs to `[tokens, k]` outside `pallas_call` at
`router_topk.py:230`.) -/
theorem routerTopk_correct (ops : RouterOps) (dtype : Dtype) (tokens block experts k : ℕ)
    (hblk : 0 < block) (hsup : Supports tokens experts k) (renormalize : Bool) (eps scale : ℝ)
    (lBuf bBuf wBuf iBuf : BufId) (hwi : wBuf ≠ iBuf) (hwl : wBuf ≠ lBuf) (hwb : wBuf ≠ bBuf)
    (hil : iBuf ≠ lBuf) (hib : iBuf ≠ bBuf) (junk : ℕ → ℝ) (m0 : Mem) :
    ∃ m', routerTopkRun ops dtype tokens block experts k renormalize eps scale lBuf bBuf wBuf iBuf
        junk m0 = some m' ∧
      (∀ (r : Fin k) (t : Fin tokens),
        let row := mathRow ops dtype k renormalize eps scale
          (fun e : Fin experts => m0.read lBuf (t.val * experts + e.val))
          (fun e : Fin experts => m0.read bBuf e.val)
        m'.read wBuf (r.val * tokens + t.val) = row.1 r.val ∧
          m'.read iBuf (r.val * tokens + t.val) = row.2 r.val) ∧
      Mem.agreeOutside (Mem.bufFootprint wBuf ∪ Mem.bufFootprint iBuf) m0 m' := by
  have hk : 0 < k := hsup.k_pos
  have hE : 0 < experts := lt_of_lt_of_le hk hsup.k_le
  set gs := gridSpec tokens block experts k lBuf bBuf wBuf iBuf with hgs
  set bd := body ops dtype experts k renormalize eps scale with hbd
  refine ⟨pallasExec gs bd junk m0,
    pallasCall_of_wellDefined _
      (wellDefined ops dtype tokens block experts k hsup.tokens_pos hblk hE hk renormalize eps
        scale lBuf bBuf wBuf iBuf hwi hwl hwb hil hib m0), ?_, ?_⟩
  · intro r t
    have hx : (fun e : Fin experts =>
        (loadIns gs junk m0 [t.val / block]).getD 0 (fun _ => 0)
          [t.val - t.val / block * block, e.val]) =
        fun e => m0.read lBuf (t.val * experts + e.val) := by
      funext e
      rw [loadIns_getD gs junk m0 [t.val / block] 0
          (⟨lBuf, [tokens, experts]⟩, logitsSpec block experts) (by simp [hgs, gridSpec])]
      have hidxL : (logitsSpec block experts).blockIdx [t.val / block] (gs.scalarPrefetch m0) =
          [t.val / block, 0] := by
        simp only [BlockSpec.blockIdx, logitsSpec, List.getD_cons_zero, List.map_cons,
          List.map_nil, Int.toNat_natCast, Int.toNat_zero]
      rw [hidxL]
      exact loadBlock_rowBlock_eq hblk t.isLt e.isLt le_rfl _ m0
    have hb : (fun e : Fin experts =>
        (loadIns gs junk m0 [t.val / block]).getD 1 (fun _ => 0) [e.val]) =
        fun e => m0.read bBuf e.val := by
      funext e
      rw [loadIns_getD gs junk m0 [t.val / block] 1
          (⟨bBuf, [experts]⟩, biasSpec experts) (by simp [hgs, gridSpec])]
      have hidxB : (biasSpec experts).blockIdx [t.val / block] (gs.scalarPrefetch m0) = [0] := by
        simp [BlockSpec.blockIdx, biasSpec]
      rw [hidxB]
      exact loadBlock_vecBlock_eq e.isLt _ m0
    obtain ⟨hrw, hri⟩ := roundCol_eq_mathRow ops dtype k hsup.k_le renormalize eps scale
      (fun e : Fin experts => m0.read lBuf (t.val * experts + e.val))
      (fun e : Fin experts => m0.read bBuf e.val) r.isLt
    refine ⟨?_, ?_⟩
    · have hread := pallasExec_read_out gs bd junk m0
        (storeOnly ops dtype tokens block experts k renormalize eps scale lBuf bBuf wBuf iBuf
          hwi hwl hwb hil hib) 0 (⟨wBuf, [k, tokens]⟩, outSpec k block)
        (by simp [hgs, gridSpec]) (r.val * tokens + t.val)
      rw [hread]
      change (seqOut (⟨wBuf, [k, tokens]⟩, outSpec k block) (outVal gs bd junk m0 0)
        (gs.scalarPrefetch m0) (gridPoints [cdiv tokens block]) _).read wBuf
        (r.val * tokens + t.val) = _
      rw [seqOut_colBlock_read hblk]
      simp only [outVal, hbd, body, List.getD_cons_zero, List.getD_cons_succ, hx, hb]
      exact hrw
    · have hread := pallasExec_read_out gs bd junk m0
        (storeOnly ops dtype tokens block experts k renormalize eps scale lBuf bBuf wBuf iBuf
          hwi hwl hwb hil hib) 1 (⟨iBuf, [k, tokens]⟩, outSpec k block)
        (by simp [hgs, gridSpec]) (r.val * tokens + t.val)
      rw [hread]
      change (seqOut (⟨iBuf, [k, tokens]⟩, outSpec k block) (outVal gs bd junk m0 1)
        (gs.scalarPrefetch m0) (gridPoints [cdiv tokens block]) _).read iBuf
        (r.val * tokens + t.val) = _
      rw [seqOut_colBlock_read hblk]
      simp only [outVal, hbd, body, List.getD_cons_zero, List.getD_cons_succ, hx, hb]
      exact hri
  · refine Mem.agreeOutside_mono ?_ (pallasExec_agreeOutside_outBufs gs bd junk m0)
    rintro ⟨b, a⟩ ⟨x, hx', hbuf⟩
    simp only [hgs, gridSpec, List.mem_cons, List.not_mem_nil, or_false] at hx'
    rcases hx' with rfl | rfl
    · exact Or.inl (by simpa [Mem.bufFootprint] using hbuf.symm)
    · exact Or.inr (by simpa [Mem.bufFootprint] using hbuf.symm)

/-- Batch and tile-size invariance of `_topk_kernel`: two runs with any token counts, positive
tile sizes, junk, and other tokens produce the same weights and ids at tokens whose logits rows and
bias agree. -/
theorem routerTopk_batch_invariant (ops : RouterOps) (dtype : Dtype)
    {tokens tokens' block block' experts k : ℕ} (hblk : 0 < block) (hblk' : 0 < block')
    (hsup : Supports tokens experts k) (hsup' : Supports tokens' experts k)
    (renormalize : Bool) (eps scale : ℝ)
    {lBuf bBuf wBuf iBuf lBuf' bBuf' wBuf' iBuf' : BufId}
    (hwi : wBuf ≠ iBuf) (hwl : wBuf ≠ lBuf) (hwb : wBuf ≠ bBuf) (hil : iBuf ≠ lBuf)
    (hib : iBuf ≠ bBuf) (hwi' : wBuf' ≠ iBuf') (hwl' : wBuf' ≠ lBuf') (hwb' : wBuf' ≠ bBuf')
    (hil' : iBuf' ≠ lBuf') (hib' : iBuf' ≠ bBuf')
    {junk junk' : ℕ → ℝ} {m0 m0' m₁ m₂ : Mem}
    (h₁ : routerTopkRun ops dtype tokens block experts k renormalize eps scale
      lBuf bBuf wBuf iBuf junk m0 = some m₁)
    (h₂ : routerTopkRun ops dtype tokens' block' experts k renormalize eps scale
      lBuf' bBuf' wBuf' iBuf' junk' m0' = some m₂)
    (t : Fin tokens) (t' : Fin tokens')
    (hlog : ∀ e : Fin experts,
      m0.read lBuf (t.val * experts + e.val) = m0'.read lBuf' (t'.val * experts + e.val))
    (hbias : ∀ e : Fin experts, m0.read bBuf e.val = m0'.read bBuf' e.val) (r : Fin k) :
    m₁.read wBuf (r.val * tokens + t.val) = m₂.read wBuf' (r.val * tokens' + t'.val) ∧
      m₁.read iBuf (r.val * tokens + t.val) = m₂.read iBuf' (r.val * tokens' + t'.val) := by
  obtain ⟨n₁, e₁, v₁, -⟩ :=
    routerTopk_correct ops dtype tokens block experts k hblk hsup renormalize eps scale
      lBuf bBuf wBuf iBuf hwi hwl hwb hil hib junk m0
  obtain ⟨n₂, e₂, v₂, -⟩ :=
    routerTopk_correct ops dtype tokens' block' experts k hblk' hsup' renormalize eps scale
      lBuf' bBuf' wBuf' iBuf' hwi' hwl' hwb' hil' hib' junk' m0'
  rw [e₁, Option.some.injEq] at h₁
  rw [e₂, Option.some.injEq] at h₂
  subst h₁ h₂
  have hx : (fun e : Fin experts => m0.read lBuf (t.val * experts + e.val)) =
      fun e => m0'.read lBuf' (t'.val * experts + e.val) := funext hlog
  have hb : (fun e : Fin experts => m0.read bBuf e.val) = fun e => m0'.read bBuf' e.val :=
    funext hbias
  rw [(v₁ r t).1, (v₂ r t').1, (v₁ r t).2, (v₂ r t').2, hx, hb]
  exact ⟨rfl, rfl⟩

/-! ### One-token rank kernel (`_topk_kernel_1tok`) `pallas_call` -/

theorem wellDefined1tok (ops : RouterOps) (dtype : Dtype) (experts k : ℕ)
    (hE : 0 < experts) (hk : 0 < k) (renormalize : Bool) (eps scale : ℝ)
    (lBuf bBuf wBuf iBuf : BufId) (hwi : wBuf ≠ iBuf) (hwl : wBuf ≠ lBuf) (hwb : wBuf ≠ bBuf)
    (hil : iBuf ≠ lBuf) (hib : iBuf ≠ bBuf) (m0 : Mem) :
    (gridSpec1tok experts k lBuf bBuf wBuf iBuf).WellDefined
      (body1tok ops dtype experts k renormalize eps scale) m0 := by
  have hgp : gridPoints [1] = [[0]] := rfl
  have hpar : (gridSpec1tok experts k lBuf bBuf wBuf iBuf).parGrid = [] := rfl
  constructor
  · intro d hd
    simp only [gridSpec1tok, List.mem_singleton] at hd
    omega
  · intro p hp
    simp only [gridSpec1tok, List.cons_append, List.nil_append, List.mem_cons, List.not_mem_nil,
      or_false] at hp
    rcases hp with rfl | rfl | rfl | rfl <;>
      simp [logits1tokSpec, biasSpec, out1tokSpec, hE, hk]
  · intro _ _ p hp
    simp only [gridSpec1tok, List.cons_append, List.nil_append, List.mem_cons, List.not_mem_nil,
      or_false] at hp
    rcases hp with rfl | rfl | rfl | rfl <;>
      simp [GridSpec.idxAt, logits1tokSpec, biasSpec, out1tokSpec, blockOk, hE, hk]
  · intro _ _
    apply noRevisit_of_nodup
    simp [gridSpec1tok, hgp]
  · intro _ _ _ _
    rfl
  · intro s t hst ht
    simp only [gridSpec1tok, hgp, List.length_singleton] at ht
    omega
  · refine GridSpec.AliasesValid.of_empty rfl (by simp [gridSpec1tok, hwi]) ?_
      (by simp [gridSpec1tok])
    intro inp hinp outp houtp
    simp only [gridSpec1tok, List.mem_cons, List.not_mem_nil, or_false] at hinp houtp
    rcases hinp with rfl | rfl <;> rcases houtp with rfl | rfl
    · exact hwl.symm
    · exact hil.symm
    · exact hwb.symm
    · exact hib.symm
  · rfl
  · rfl
  · intro pg₁ h₁ pg₂ h₂ hne
    rw [hpar] at h₁ h₂
    simp only [gridPoints, List.mem_singleton] at h₁ h₂
    exact absurd (h₁.trans h₂.symm) hne
  · intro pg₁ h₁ pg₂ h₂ hne
    rw [hpar] at h₁ h₂
    simp only [gridPoints, List.mem_singleton] at h₁ h₂
    exact absurd (h₁.trans h₂.symm) hne
  · intro h
    exact absurd hpar h

theorem storeOnly1tok (ops : RouterOps) (dtype : Dtype) (experts k : ℕ) (renormalize : Bool)
    (eps scale : ℝ) (lBuf bBuf wBuf iBuf : BufId) (hwi : wBuf ≠ iBuf) (hwl : wBuf ≠ lBuf)
    (hwb : wBuf ≠ bBuf) (hil : iBuf ≠ lBuf) (hib : iBuf ≠ bBuf) :
    StoreOnly (gridSpec1tok experts k lBuf bBuf wBuf iBuf)
      (body1tok ops dtype experts k renormalize eps scale) where
  outs_nodup := by simp [gridSpec1tok, hwi]
  ins_disjoint := by
    intro p hp o ho
    simp only [gridSpec1tok, List.mem_cons, List.not_mem_nil, or_false] at hp ho
    rcases hp with rfl | rfl <;> rcases ho with rfl | rfl
    · exact hwl.symm
    · exact hil.symm
    · exact hwb.symm
    · exact hib.symm
  ignores_prev := fun _ _ _ _ => rfl

/-- An element `(0, i)` of a `[1, k]` array lies in the whole-array block at local `[0, i]`. -/
private theorem addrInBlock_1tok {buf : BufId} {k i : ℕ} (hi : i < k) :
    addrInBlock ⟨buf, [1, k]⟩ [1, k] [0, 0] i = true ∧
      localCoord [1, k] [0, 0] (unflatCoord [1, k] i) = [0, i] := by
  have hu : unflatCoord [1, k] i = [0, i] := by
    simpa using unflatCoord_two 1 k 0 i hi
  simp [addrInBlock, hu, coordInBlock, localCoord, hi]

/-- End-to-end correctness of `_topk_kernel_1tok`'s `pallas_call`
(`router_topk.py:84-145,187-204`): for every shape in `Supports1tok` and every `RouterOps`, the run
is defined; output element `(0, i)` of `weights [1, k]` and `ids [1, k]` is slot `i` of
`mathRow1tok` on logits row `0` and the bias; and memory outside the two output buffers is
unchanged. -/
theorem routerTopk1tok_correct (ops : RouterOps) (dtype : Dtype) (experts k : ℕ)
    (hsup : Supports1tok experts k) (renormalize : Bool) (eps scale : ℝ)
    (lBuf bBuf wBuf iBuf : BufId) (hwi : wBuf ≠ iBuf) (hwl : wBuf ≠ lBuf) (hwb : wBuf ≠ bBuf)
    (hil : iBuf ≠ lBuf) (hib : iBuf ≠ bBuf) (junk : ℕ → ℝ) (m0 : Mem) :
    ∃ m', routerTopk1tokRun ops dtype experts k renormalize eps scale lBuf bBuf wBuf iBuf
        junk m0 = some m' ∧
      (∀ i : Fin k,
        let row := mathRow1tok ops dtype k renormalize eps scale
          (fun e : Fin experts => m0.read lBuf e.val)
          (fun e : Fin experts => m0.read bBuf e.val)
        m'.read wBuf i.val = row.1 i.val ∧
          m'.read iBuf i.val = row.2 i.val) ∧
      Mem.agreeOutside (Mem.bufFootprint wBuf ∪ Mem.bufFootprint iBuf) m0 m' := by
  have hk : 0 < k := hsup.k_pos
  have hE : 0 < experts := lt_of_lt_of_le hk hsup.k_le
  set gs := gridSpec1tok experts k lBuf bBuf wBuf iBuf with hgs
  set bd := body1tok ops dtype experts k renormalize eps scale with hbd
  refine ⟨pallasExec gs bd junk m0,
    pallasCall_of_wellDefined _
      (wellDefined1tok ops dtype experts k hE hk renormalize eps scale
        lBuf bBuf wBuf iBuf hwi hwl hwb hil hib m0), ?_, ?_⟩
  · intro i
    have hgp : gridPoints gs.grid = [[0]] := rfl
    have hidx : ∀ sc, (out1tokSpec k).blockIdx [0] sc = [0, 0] := fun _ => by
      simp [BlockSpec.blockIdx, out1tokSpec]
    obtain ⟨hin, hloc⟩ := addrInBlock_1tok (buf := wBuf) i.isLt
    obtain ⟨hin', hloc'⟩ := addrInBlock_1tok (buf := iBuf) i.isLt
    have hx : (fun e : Fin experts =>
        (loadIns gs junk m0 [0]).getD 0 (fun _ => 0) [0, e.val]) =
        fun e => m0.read lBuf e.val := by
      funext e
      simp only [loadIns, hgs, gridSpec1tok, List.getD_eq_getElem?_getD, List.getElem?_mapIdx,
        List.getElem?_cons_zero, Option.map_some, Option.getD_some]
      rw [loadBlock_eq_of_inBounds]
      · simp [logits1tokSpec, BlockSpec.blockIdx, globalCoord, flatCoord]
      · simp [logits1tokSpec, inBounds, e.isLt]
      · simp [logits1tokSpec, BlockSpec.blockIdx, globalCoord, inBounds, e.isLt]
    have hb : (fun e : Fin experts =>
        (loadIns gs junk m0 [0]).getD 1 (fun _ => 0) [e.val]) =
        fun e => m0.read bBuf e.val := by
      funext e
      simp only [loadIns, hgs, gridSpec1tok, List.getD_eq_getElem?_getD, List.getElem?_mapIdx,
        List.getElem?_cons_succ, List.getElem?_cons_zero, Option.map_some, Option.getD_some]
      rw [loadBlock_eq_of_inBounds]
      · simp [biasSpec, BlockSpec.blockIdx, globalCoord, flatCoord]
      · simp [biasSpec, inBounds, e.isLt]
      · simp [biasSpec, BlockSpec.blockIdx, globalCoord, inBounds, e.isLt]
    obtain ⟨hrw, hri⟩ := rankRow_eq_mathRow1tok ops dtype k hsup.k_le renormalize eps scale
      (fun e : Fin experts => m0.read lBuf e.val)
      (fun e : Fin experts => m0.read bBuf e.val) i.isLt
    refine ⟨?_, ?_⟩
    · have hread := pallasExec_read_out gs bd junk m0
        (storeOnly1tok ops dtype experts k renormalize eps scale lBuf bBuf wBuf iBuf
          hwi hwl hwb hil hib) 0 (⟨wBuf, [1, k]⟩, out1tokSpec k)
        (by simp [hgs, gridSpec1tok]) i.val
      rw [hread]
      simp only [seqOut, hgp, List.foldl_cons, List.foldl_nil, hidx]
      rw [show (out1tokSpec k).blockShape = [1, k] from rfl,
        storeBlock_read_inside _ _ _ _ _ _ hin, hloc]
      simp only [outVal, hbd, body1tok, List.getD_cons_zero, List.getD_cons_succ, hx, hb]
      exact hrw
    · have hread := pallasExec_read_out gs bd junk m0
        (storeOnly1tok ops dtype experts k renormalize eps scale lBuf bBuf wBuf iBuf
          hwi hwl hwb hil hib) 1 (⟨iBuf, [1, k]⟩, out1tokSpec k)
        (by simp [hgs, gridSpec1tok]) i.val
      rw [hread]
      simp only [seqOut, hgp, List.foldl_cons, List.foldl_nil, hidx]
      rw [show (out1tokSpec k).blockShape = [1, k] from rfl,
        storeBlock_read_inside _ _ _ _ _ _ hin', hloc']
      simp only [outVal, hbd, body1tok, List.getD_cons_zero, List.getD_cons_succ, hx, hb]
      exact hri
  · refine Mem.agreeOutside_mono ?_ (pallasExec_agreeOutside_outBufs gs bd junk m0)
    rintro ⟨b, a⟩ ⟨x, hx', hbuf⟩
    simp only [hgs, gridSpec1tok, List.mem_cons, List.not_mem_nil, or_false] at hx'
    rcases hx' with rfl | rfl
    · exact Or.inl (by simpa [Mem.bufFootprint] using hbuf.symm)
    · exact Or.inr (by simpa [Mem.bufFootprint] using hbuf.symm)

/-! ### `KernelSpec`s -/

/-- Read-only inputs: `logits [tokens, experts]` and the f32 `bias [experts]`. -/
structure RouterIn (tokens experts : ℕ) where
  logits : Tensor ℝ [tokens, experts]
  bias : Tensor ℝ [experts]

/-- Outputs of `_topk_kernel`'s `pallas_call`: transposed f32 `weights [k, tokens]` and int32
`ids [k, tokens]` (`router_topk.py:215-218`; the wrapper transposes them to `[tokens, k]` outside
`pallas_call` at `router_topk.py:230`). -/
structure RouterOut (k tokens : ℕ) where
  weights : Tensor ℝ [k, tokens]
  ids : Tensor ℝ [k, tokens]

/-- Outputs of `_topk_kernel_1tok`'s `pallas_call`: f32 `weights [1, k]` and int32 `ids [1, k]`
(`router_topk.py:191-194`). -/
structure Router1tokOut (k : ℕ) where
  weights : Tensor ℝ [1, k]
  ids : Tensor ℝ [1, k]

/-- Four-part `KernelSpec` of `_topk_kernel`'s `pallas_call` (independent of the token tile size
`block`, stated on the `[k, tokens]` HBM output arrays). -/
def routerTopkSpec (ops : RouterOps) (dtype : Dtype) (tokens experts k : ℕ) (renormalize : Bool)
    (eps scale : ℝ) (lBuf bBuf wBuf iBuf : BufId) :
    KernelSpec (RouterIn tokens experts) Unit (RouterOut k tokens) :=
  { readIn := fun m =>
      { logits := (Layout.rowMajor lBuf 0 [tokens, experts]).read m
        bias := (Layout.rowMajor bBuf 0 [experts]).read m }
    readSt := fun _ => ()
    readOut := fun m =>
      { weights := (Layout.rowMajor wBuf 0 [k, tokens]).read m
        ids := (Layout.rowMajor iBuf 0 [k, tokens]).read m }
    footprint := Mem.bufFootprint wBuf ∪ Mem.bufFootprint iBuf
    math := fun _ inp =>
      let col := fun t => mathRow ops dtype k renormalize eps scale
        (fun e => inp.logits.get2 t e) (fun e => inp.bias.get1 e)
      { weights := Tensor.of2 fun r t => (col t).1 r.val
        ids := Tensor.of2 fun r t => (col t).2 r.val }
    mutate := fun _ _ => ()
    requires := fun _ _ =>
      Supports tokens experts k ∧ wBuf ≠ iBuf ∧ wBuf ≠ lBuf ∧ wBuf ≠ bBuf ∧
        iBuf ≠ lBuf ∧ iBuf ≠ bBuf }

theorem routerTopkSpec_wellFormed (ops : RouterOps) (dtype : Dtype) (tokens experts k : ℕ)
    (renormalize : Bool) (eps scale : ℝ) (lBuf bBuf wBuf iBuf : BufId)
    (hwl : wBuf ≠ lBuf) (hwb : wBuf ≠ bBuf) (hil : iBuf ≠ lBuf) (hib : iBuf ≠ bBuf) :
    (routerTopkSpec ops dtype tokens experts k renormalize eps scale
      lBuf bBuf wBuf iBuf).WellFormed where
  readOut_on_footprint m₁ m₂ hagree := by
    have h : Mem.agreeOn (Mem.bufFootprint wBuf ∪ Mem.bufFootprint iBuf) m₁ m₂ := hagree
    dsimp only [routerTopkSpec]
    rw [Layout.read_eq_of_agreeOn (Layout.rowMajor wBuf 0 [k, tokens])
        ((Layout.footprint_subset_buf _).trans Set.subset_union_left) h,
      Layout.read_eq_of_agreeOn (Layout.rowMajor iBuf 0 [k, tokens])
        ((Layout.footprint_subset_buf _).trans Set.subset_union_right) h]
  readSt_on_footprint _ _ _ := rfl
  readIn_outside_footprint m₁ m₂ hagree := by
    have h : Mem.agreeOutside (Mem.bufFootprint wBuf ∪ Mem.bufFootprint iBuf) m₁ m₂ := hagree
    dsimp only [routerTopkSpec]
    rw [Layout.read_eq_of_agreeOutside (Layout.rowMajor lBuf 0 [tokens, experts])
          (Set.disjoint_union_right.mpr ⟨Layout.disjoint_bufFootprint _ hwl.symm,
            Layout.disjoint_bufFootprint _ hil.symm⟩) h,
      Layout.read_eq_of_agreeOutside (Layout.rowMajor bBuf 0 [experts])
          (Set.disjoint_union_right.mpr ⟨Layout.disjoint_bufFootprint _ hwb.symm,
            Layout.disjoint_bufFootprint _ hib.symm⟩) h]

/-- `_topk_kernel`'s `pallas_call` satisfies `routerTopkSpec` for every positive token tile size
`block` and every `RouterOps`. -/
theorem routerTopkSpec_correct (ops : RouterOps) (dtype : Dtype) (tokens block experts k : ℕ)
    (hblk : 0 < block) (renormalize : Bool) (eps scale : ℝ) (lBuf bBuf wBuf iBuf : BufId) :
    (routerTopkSpec ops dtype tokens experts k renormalize eps scale lBuf bBuf wBuf iBuf).Correct
      (routerTopkRun ops dtype tokens block experts k renormalize eps scale
        lBuf bBuf wBuf iBuf) := by
  intro junk m0 ⟨hsup, hwi, hwl, hwb, hil, hib⟩
  refine ⟨routerTopkSpec_wellFormed ops dtype tokens experts k renormalize eps scale
    lBuf bBuf wBuf iBuf hwl hwb hil hib, ?_⟩
  obtain ⟨m', hcall, hval, hframe⟩ :=
    routerTopk_correct ops dtype tokens block experts k hblk hsup renormalize eps scale
      lBuf bBuf wBuf iBuf hwi hwl hwb hil hib junk m0
  refine ⟨m', hcall, ?_, rfl, hframe⟩
  simp only [routerTopkSpec, RouterOut.mk.injEq]
  constructor <;> apply Tensor.ext2 <;> intro r t
  · simpa [Layout.rowMajor, Layout.read, Tensor.get2, Tensor.of2, Tensor.get1] using
      (hval r t).1
  · simpa [Layout.rowMajor, Layout.read, Tensor.get2, Tensor.of2, Tensor.get1] using
      (hval r t).2

/-- Four-part `KernelSpec` of `_topk_kernel_1tok`'s `pallas_call`. -/
def routerTopk1tokSpec (ops : RouterOps) (dtype : Dtype) (experts k : ℕ) (renormalize : Bool)
    (eps scale : ℝ) (lBuf bBuf wBuf iBuf : BufId) :
    KernelSpec (RouterIn 1 experts) Unit (Router1tokOut k) :=
  { readIn := fun m =>
      { logits := (Layout.rowMajor lBuf 0 [1, experts]).read m
        bias := (Layout.rowMajor bBuf 0 [experts]).read m }
    readSt := fun _ => ()
    readOut := fun m =>
      { weights := (Layout.rowMajor wBuf 0 [1, k]).read m
        ids := (Layout.rowMajor iBuf 0 [1, k]).read m }
    footprint := Mem.bufFootprint wBuf ∪ Mem.bufFootprint iBuf
    math := fun _ inp =>
      let row := mathRow1tok ops dtype k renormalize eps scale
        (fun e => inp.logits.get2 ⟨0, by decide⟩ e) (fun e => inp.bias.get1 e)
      { weights := Tensor.of2 fun _ i => row.1 i.val
        ids := Tensor.of2 fun _ i => row.2 i.val }
    mutate := fun _ _ => ()
    requires := fun _ _ =>
      Supports1tok experts k ∧ wBuf ≠ iBuf ∧ wBuf ≠ lBuf ∧ wBuf ≠ bBuf ∧
        iBuf ≠ lBuf ∧ iBuf ≠ bBuf }

theorem routerTopk1tokSpec_wellFormed (ops : RouterOps) (dtype : Dtype) (experts k : ℕ)
    (renormalize : Bool) (eps scale : ℝ) (lBuf bBuf wBuf iBuf : BufId)
    (hwl : wBuf ≠ lBuf) (hwb : wBuf ≠ bBuf) (hil : iBuf ≠ lBuf) (hib : iBuf ≠ bBuf) :
    (routerTopk1tokSpec ops dtype experts k renormalize eps scale
      lBuf bBuf wBuf iBuf).WellFormed where
  readOut_on_footprint m₁ m₂ hagree := by
    have h : Mem.agreeOn (Mem.bufFootprint wBuf ∪ Mem.bufFootprint iBuf) m₁ m₂ := hagree
    dsimp only [routerTopk1tokSpec]
    rw [Layout.read_eq_of_agreeOn (Layout.rowMajor wBuf 0 [1, k])
        ((Layout.footprint_subset_buf _).trans Set.subset_union_left) h,
      Layout.read_eq_of_agreeOn (Layout.rowMajor iBuf 0 [1, k])
        ((Layout.footprint_subset_buf _).trans Set.subset_union_right) h]
  readSt_on_footprint _ _ _ := rfl
  readIn_outside_footprint m₁ m₂ hagree := by
    have h : Mem.agreeOutside (Mem.bufFootprint wBuf ∪ Mem.bufFootprint iBuf) m₁ m₂ := hagree
    dsimp only [routerTopk1tokSpec]
    rw [Layout.read_eq_of_agreeOutside (Layout.rowMajor lBuf 0 [1, experts])
          (Set.disjoint_union_right.mpr ⟨Layout.disjoint_bufFootprint _ hwl.symm,
            Layout.disjoint_bufFootprint _ hil.symm⟩) h,
      Layout.read_eq_of_agreeOutside (Layout.rowMajor bBuf 0 [experts])
          (Set.disjoint_union_right.mpr ⟨Layout.disjoint_bufFootprint _ hwb.symm,
            Layout.disjoint_bufFootprint _ hib.symm⟩) h]

/-- `_topk_kernel_1tok`'s `pallas_call` satisfies `routerTopk1tokSpec` for every `RouterOps`. -/
theorem routerTopk1tokSpec_correct (ops : RouterOps) (dtype : Dtype) (experts k : ℕ)
    (renormalize : Bool) (eps scale : ℝ) (lBuf bBuf wBuf iBuf : BufId) :
    (routerTopk1tokSpec ops dtype experts k renormalize eps scale lBuf bBuf wBuf iBuf).Correct
      (routerTopk1tokRun ops dtype experts k renormalize eps scale lBuf bBuf wBuf iBuf) := by
  intro junk m0 ⟨hsup, hwi, hwl, hwb, hil, hib⟩
  refine ⟨routerTopk1tokSpec_wellFormed ops dtype experts k renormalize eps scale
    lBuf bBuf wBuf iBuf hwl hwb hil hib, ?_⟩
  obtain ⟨m', hcall, hval, hframe⟩ :=
    routerTopk1tok_correct ops dtype experts k hsup renormalize eps scale
      lBuf bBuf wBuf iBuf hwi hwl hwb hil hib junk m0
  refine ⟨m', hcall, ?_, rfl, hframe⟩
  simp only [routerTopk1tokSpec, Router1tokOut.mk.injEq]
  constructor <;> apply Tensor.ext2 <;> intro t i
  · have ht : t = ⟨0, by decide⟩ := Fin.ext (by omega)
    subst ht
    simpa [Layout.rowMajor, Layout.read, Tensor.get2, Tensor.of2, Tensor.get1] using (hval i).1
  · have ht : t = ⟨0, by decide⟩ := Fin.ext (by omega)
    subst ht
    simpa [Layout.rowMajor, Layout.read, Tensor.get2, Tensor.of2, Tensor.get1] using (hval i).2

end

end TpuKernelLean.Examples.RouterTopk
