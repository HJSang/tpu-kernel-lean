import TpuKernelLean.Examples.KvPageWrite
import TpuKernelLean.Examples.TrueOnPolicyNorm
import TpuKernelLean.Examples.TrueOnPolicyMatmul
import TpuKernelLean.Examples.Fp8LinearSmallM
import TpuKernelLean.Examples.QkNormRope
import TpuKernelLean.Examples.BlockScaledMm
import TpuKernelLean.Examples.GroupedScaledMm
import TpuKernelLean.Examples.RouterTopk
import TpuKernelLean.Examples.JaxbenchGemm
import TpuKernelLean.Examples.JaxbenchMhc
import TpuKernelLean.Examples.JaxbenchGmm
import TpuKernelLean.Tests.GroupedScaledMm

/-!
End-to-end concrete tests for every `pallas_call`-level kernel in `TpuKernelLean/Examples/`:
each theorem supplies concrete small shapes, concrete distinct buffer ids, a concrete initial
memory, and exact-arithmetic ops where applicable, applies the kernel's headline correctness
theorem and its `*_exact` theorem, and computes concrete numeric output values.

This shows that each kernel's precondition is satisfiable and that the chain from `pallasCall` to
concrete numbers is unbroken.
-/

namespace TpuKernelLean.Tests.EndToEnd

open TpuKernelLean.Pallas

noncomputable section

private theorem sqrt_four : Real.sqrt 4 = 2 := by
  rw [show (4 : ℝ) = 2 ^ 2 by norm_num, Real.sqrt_sq (by norm_num)]

private theorem sqrt_sixteen : Real.sqrt 16 = 4 := by
  rw [show (16 : ℝ) = 4 ^ 2 by norm_num, Real.sqrt_sq (by norm_num)]

private theorem sum_fin_two_mul_one (f : Fin (2 * 1) → ℝ) :
    (∑ k : Fin (2 * 1), f k) = f ⟨0, by decide⟩ + f ⟨1, by decide⟩ :=
  Fin.sum_univ_two f

/-! ### 1. `KvPageWrite` -/

/-- Concrete initial memory for `kvPageWrite_endToEnd`:
`idsBuf = 0` maps page 0 to slot 2 and page 1 to slot 0; `pagesBuf = 1` holds pages `[10, 11]`
and `[20, 21]`; `kvBuf = 2` holds three initial slots `[1, 2]`, `[3, 4]`, `[5, 6]`. -/
private def kvInitMem : Mem
  | 0, 0 => 2
  | 0, 1 => 0
  | 1, 0 => 10
  | 1, 1 => 11
  | 1, 2 => 20
  | 1, 3 => 21
  | 2, 0 => 1
  | 2, 1 => 2
  | 2, 2 => 3
  | 2, 3 => 4
  | 2, 4 => 5
  | 2, 5 => 6
  | _, _ => 0

/-- End-to-end `KvPageWrite` (`N = 3`, `M = 2`, `P = 2`): two pages written to distinct slots
`[2, 0]`, leaving slot `1` untouched. -/
theorem kvPageWrite_endToEnd (junk : ℕ → ℝ) :
    ∃ m', Examples.KvPageWrite.writePagesRun 3 2 2 0 1 2 junk kvInitMem = some m' ∧
      m'.read 2 0 = 20 ∧ m'.read 2 1 = 21 ∧
      m'.read 2 2 = 3 ∧ m'.read 2 3 = 4 ∧
      m'.read 2 4 = 10 ∧ m'.read 2 5 = 11 := by
  have hreq : (Examples.KvPageWrite.writePagesSpec 3 2 2 0 1 2).requires
      ((Examples.KvPageWrite.writePagesSpec 3 2 2 0 1 2).readSt kvInitMem)
      ((Examples.KvPageWrite.writePagesSpec 3 2 2 0 1 2).readIn kvInitMem) := by
    refine ⟨by decide, ?_, ?_, by decide, by decide, by decide⟩
    · intro i
      fin_cases i
      · exact ⟨2, by decide, (decodeInt32Nat_eq_some_iff _ 2).mpr
          ⟨by norm_num [Examples.KvPageWrite.writePagesSpec, kvInitMem, Mem.read], by decide⟩⟩
      · exact ⟨0, by decide, (decodeInt32Nat_eq_some_iff _ 0).mpr
          ⟨by norm_num [Examples.KvPageWrite.writePagesSpec, kvInitMem, Mem.read], by decide⟩⟩
    · intro i j hij
      fin_cases i <;> fin_cases j <;>
        first
        | rfl
        | simp [Examples.KvPageWrite.writePagesSpec, kvInitMem, Mem.read] at hij
  obtain ⟨-, m', hcall, _, hst, _⟩ :=
    Examples.KvPageWrite.writePages_correct 3 2 2 0 1 2 (by decide) junk kvInitMem hreq
  have hread : ∀ (j : Fin 3) (p : Fin 2),
      m'.read 2 (j.val * 2 + p.val) =
        if h : ∃ i : Fin 2, kvInitMem.read 0 i.val = (j.val : ℝ) then
          kvInitMem.read 1 ((Classical.choose h).val * 2 + p.val)
        else
          kvInitMem.read 2 (j.val * 2 + p.val) := by
    intro j p
    have h := congrArg (fun st => st.kv.get2 j p) hst
    simpa [Examples.KvPageWrite.writePagesSpec, Examples.KvPageWrite.writePagesMut,
      Layout.rowMajor, Layout.read, Tensor.get2, Tensor.of2, Idx.flat_two] using h
  have hex0 : ∃ i : Fin 2, kvInitMem.read 0 i.val = ((0 : ℕ) : ℝ) :=
    ⟨1, by norm_num [kvInitMem, Mem.read]⟩
  have hch0 : Classical.choose hex0 = 1 := by
    have hc := Classical.choose_spec hex0
    generalize Classical.choose hex0 = idx at hc ⊢
    fin_cases idx
    · simp [kvInitMem, Mem.read] at hc
    · rfl
  have hno1 : ¬ ∃ i : Fin 2, kvInitMem.read 0 i.val = ((1 : ℕ) : ℝ) := by
    rintro ⟨i, hi⟩
    fin_cases i <;> simp [kvInitMem, Mem.read] at hi
  have hex2 : ∃ i : Fin 2, kvInitMem.read 0 i.val = ((2 : ℕ) : ℝ) :=
    ⟨0, by norm_num [kvInitMem, Mem.read]⟩
  have hch2 : Classical.choose hex2 = 0 := by
    have hc := Classical.choose_spec hex2
    generalize Classical.choose hex2 = idx at hc ⊢
    fin_cases idx
    · rfl
    · simp [kvInitMem, Mem.read] at hc
  refine ⟨m', hcall, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · have h := hread ⟨0, by decide⟩ ⟨0, by decide⟩
    rw [dite_eq_left hex0, hch0] at h
    norm_num [kvInitMem, Mem.read] at h
    exact h
  · have h := hread ⟨0, by decide⟩ ⟨1, by decide⟩
    rw [dite_eq_left hex0, hch0] at h
    norm_num [kvInitMem, Mem.read] at h
    exact h
  · have h := hread ⟨1, by decide⟩ ⟨0, by decide⟩
    rw [dite_eq_right hno1] at h
    norm_num [kvInitMem, Mem.read] at h
    exact h
  · have h := hread ⟨1, by decide⟩ ⟨1, by decide⟩
    rw [dite_eq_right hno1] at h
    norm_num [kvInitMem, Mem.read] at h
    exact h
  · have h := hread ⟨2, by decide⟩ ⟨0, by decide⟩
    rw [dite_eq_left hex2, hch2] at h
    norm_num [kvInitMem, Mem.read] at h
    exact h
  · have h := hread ⟨2, by decide⟩ ⟨1, by decide⟩
    rw [dite_eq_left hex2, hch2] at h
    norm_num [kvInitMem, Mem.read] at h
    exact h

/-! ### 2. `TrueOnPolicyNorm` -/

/-- Concrete initial memory for `rmsNorm_endToEnd`:
`xBuf = 0` holds two rows `[1, 1]` and `[5, 1]`; `wBuf = 1` holds weight `[4, 8]`. With `eps = 3`,
the row RMS denominators are `√((1 + 1)/2 + 3) = 2` and `√((25 + 1)/2 + 3) = 4`. -/
private def normInitMem : Mem
  | 0, 0 => 1
  | 0, 1 => 1
  | 0, 2 => 5
  | 0, 3 => 1
  | 1, 0 => 4
  | 1, 1 => 8
  | _, _ => 0

/-- End-to-end `TrueOnPolicyNorm` (`M = 2`, `H = 2`, `rows = 1`, `eps = 3`, plain RMSNorm under
`FOps.exact`): outputs are `[[2, 4], [5, 2]]`. -/
theorem rmsNorm_endToEnd (junk : ℕ → ℝ) :
    ∃ m', pallasCall
        ((Examples.TrueOnPolicyNorm.plainKernel Examples.TrueOnPolicyNorm.FOps.exact 3 false 2).gridSpec
          2 1 ![0] 1 ![2])
        (Examples.TrueOnPolicyNorm.plainKernel Examples.TrueOnPolicyNorm.FOps.exact 3 false 2).body
        junk normInitMem = some m' ∧
      m'.read 2 0 = 2 ∧ m'.read 2 1 = 4 ∧ m'.read 2 2 = 5 ∧ m'.read 2 3 = 2 := by
  obtain ⟨m', hcall, hval, -⟩ :=
    Examples.TrueOnPolicyNorm.rmsNorm_correct Examples.TrueOnPolicyNorm.FOps.exact 3 false 2 2 1
      (by decide) (by decide) (by decide) 0 1 2 (by decide) (by decide) junk normInitMem
  refine ⟨m', hcall, ?_, ?_, ?_, ?_⟩
  · have h := hval ⟨0, by decide⟩ ⟨0, by decide⟩
    rw [Examples.TrueOnPolicyNorm.normRow_exact] at h
    simp only [Tensor.rmsNorm, Tensor.get2_of2, Tensor.get1_of1, Fin.sum_univ_two, Fin.val_zero,
      Fin.val_one, normInitMem, Mem.read] at h
    rw [show ((1 : ℝ) * 1 + 1 * 1) / (2 : ℕ) + 3 = 4 by norm_num, sqrt_four] at h
    norm_num at h
    exact h
  · have h := hval ⟨0, by decide⟩ ⟨1, by decide⟩
    rw [Examples.TrueOnPolicyNorm.normRow_exact] at h
    simp only [Tensor.rmsNorm, Tensor.get2_of2, Tensor.get1_of1, Fin.sum_univ_two, Fin.val_zero,
      Fin.val_one, normInitMem, Mem.read] at h
    rw [show ((1 : ℝ) * 1 + 1 * 1) / (2 : ℕ) + 3 = 4 by norm_num, sqrt_four] at h
    norm_num at h
    exact h
  · have h := hval ⟨1, by decide⟩ ⟨0, by decide⟩
    rw [Examples.TrueOnPolicyNorm.normRow_exact] at h
    simp only [Tensor.rmsNorm, Tensor.get2_of2, Tensor.get1_of1, Fin.sum_univ_two, Fin.val_zero,
      Fin.val_one, normInitMem, Mem.read] at h
    rw [show ((5 : ℝ) * 5 + 1 * 1) / (2 : ℕ) + 3 = 16 by norm_num, sqrt_sixteen] at h
    norm_num at h
    exact h
  · have h := hval ⟨1, by decide⟩ ⟨1, by decide⟩
    rw [Examples.TrueOnPolicyNorm.normRow_exact] at h
    simp only [Tensor.rmsNorm, Tensor.get2_of2, Tensor.get1_of1, Fin.sum_univ_two, Fin.val_zero,
      Fin.val_one, normInitMem, Mem.read] at h
    rw [show ((5 : ℝ) * 5 + 1 * 1) / (2 : ℕ) + 3 = 16 by norm_num, sqrt_sixteen] at h
    norm_num at h
    exact h

/-! ### 3. `TrueOnPolicyMatmul` -/

/-- Concrete initial memory for `matmul_endToEnd`:
`x [2, 4] = [[1, 2, 3, 4], [2, 0, 1, 3]]` in buffer `0`,
`w [2, 4] = [[1, 1, 1, 1], [2, 3, 0, 1]]` in buffer `1`. -/
private def matmulInitMem : Mem
  | 0, 0 => 1
  | 0, 1 => 2
  | 0, 2 => 3
  | 0, 3 => 4
  | 0, 4 => 2
  | 0, 5 => 0
  | 0, 6 => 1
  | 0, 7 => 3
  | 1, 0 => 1
  | 1, 1 => 1
  | 1, 2 => 1
  | 1, 3 => 1
  | 1, 4 => 2
  | 1, 5 => 3
  | 1, 6 => 0
  | 1, 7 => 1
  | _, _ => 0

/-- End-to-end `TrueOnPolicyMatmul` (`BK = 2`, `nk = 2`, `M = 2`, `N = 2`, `bm = 1`, `bn = 2`,
under `MOps.exact`): `x @ w^T = [[10, 12], [6, 7]]`. -/
theorem matmul_endToEnd (junk : ℕ → ℝ) :
    ∃ m', pallasCall (Examples.TrueOnPolicyMatmul.gridSpec 2 2 2 2 1 2 0 1 2)
        (Examples.TrueOnPolicyMatmul.body Examples.TrueOnPolicyMatmul.MOps.exact 2 2)
        junk matmulInitMem = some m' ∧
      m'.read 2 0 = 10 ∧ m'.read 2 1 = 12 ∧ m'.read 2 2 = 6 ∧ m'.read 2 3 = 7 := by
  obtain ⟨m', hcall, hval, -⟩ :=
    Examples.TrueOnPolicyMatmul.matmul_correct Examples.TrueOnPolicyMatmul.MOps.exact 2 2 2 2 1 2
      0 1 2 (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)
      (by decide) (by decide) junk matmulInitMem
  refine ⟨m', hcall, ?_, ?_, ?_, ?_⟩
  · have h := hval ⟨0, by decide⟩ ⟨0, by decide⟩
    rw [Examples.TrueOnPolicyMatmul.matmulElem_exact, show 2 * 2 = 4 from rfl] at h
    simp only [Finset.sum_range_succ, Finset.sum_range_zero] at h
    norm_num [matmulInitMem, Mem.read] at h
    exact h
  · have h := hval ⟨0, by decide⟩ ⟨1, by decide⟩
    rw [Examples.TrueOnPolicyMatmul.matmulElem_exact, show 2 * 2 = 4 from rfl] at h
    simp only [Finset.sum_range_succ, Finset.sum_range_zero] at h
    norm_num [matmulInitMem, Mem.read] at h
    exact h
  · have h := hval ⟨1, by decide⟩ ⟨0, by decide⟩
    rw [Examples.TrueOnPolicyMatmul.matmulElem_exact, show 2 * 2 = 4 from rfl] at h
    simp only [Finset.sum_range_succ, Finset.sum_range_zero] at h
    norm_num [matmulInitMem, Mem.read] at h
    exact h
  · have h := hval ⟨1, by decide⟩ ⟨1, by decide⟩
    rw [Examples.TrueOnPolicyMatmul.matmulElem_exact, show 2 * 2 = 4 from rfl] at h
    simp only [Finset.sum_range_succ, Finset.sum_range_zero] at h
    norm_num [matmulInitMem, Mem.read] at h
    exact h

/-! ### 4. `Fp8LinearSmallM` -/

/-- Concrete initial memory for `fp8LinearSmallM_endToEnd` at the smallest supported shape
`(tokens = 1, k = 128, n = 128, tile_n = 128)`:
`x` (`0`) has one non-zero entry `x[0, 0] = 3` so the 128-term dot product collapses to a single
term; `w` (`1`) sets `w[0, 0] = 4`, `w[0, 1] = -2`, `w[0, 127] = 7`; `ws` (`2`) sets `ws[0, 0] = 2`,
`ws[0, 1] = 5`, `ws[0, 127] = 3`, and `1` elsewhere. -/
private def fp8InitMem : Mem
  | 0, 0 => 3
  | 1, 0 => 4
  | 1, 1 => -2
  | 1, 127 => 7
  | 2, 0 => 2
  | 2, 1 => 5
  | 2, 127 => 3
  | 2, _ => 1
  | _, _ => 0

private theorem fp8InitMem_x_eq_zero {k : ℕ} (hk : k ≠ 0) : fp8InitMem 0 k = 0 := by
  cases k with
  | zero => exact absurd rfl hk
  | succ _ => rfl

/-- End-to-end `Fp8LinearSmallM` (`tokens = 1`, `k = 128`, `n = 128`, `tile_n = 128`, `fp8E4M3` ->
`bf16` under `FP8LinearOps.exact`): checks four representative columns (`0`, `1`, `2`, `127`). -/
theorem fp8LinearSmallM_endToEnd (junk : ℕ → ℝ) :
    ∃ m', Examples.Fp8LinearSmallM.fp8LinearRun Examples.Fp8LinearSmallM.FP8LinearOps.exact
        .fp8E4M3 .bf16 1 128 128 128 0 1 2 3 junk fp8InitMem = some m' ∧
      m'.read 3 0 = 24 ∧ m'.read 3 1 = -30 ∧ m'.read 3 2 = 0 ∧ m'.read 3 127 = 63 := by
  have hsup : Examples.Fp8LinearSmallM.Supports 1 128 128 128 :=
    ⟨by decide, by decide, by decide, by decide, by decide,
      by simp [Examples.Fp8LinearSmallM.tileNCandidates], by decide, by decide⟩
  obtain ⟨m', hcall, hval, -⟩ :=
    Examples.Fp8LinearSmallM.fp8Linear_correct Examples.Fp8LinearSmallM.FP8LinearOps.exact
      .fp8E4M3 .bf16 rfl 1 128 128 128 hsup 0 1 2 3 (by decide) (by decide) (by decide)
      junk fp8InitMem
  have hcol : ∀ c : Fin 128,
      m'.read 3 c.val = 3 * fp8InitMem.read 1 c.val * fp8InitMem.read 2 c.val := by
    intro c
    have h := hval ⟨0, by decide⟩ c
    rw [Examples.Fp8LinearSmallM.fp8LinearElem_exact rfl] at h
    simp only [zero_mul, zero_add] at h
    have hsum :
        (∑ p : Fin 128, fp8InitMem.read 0 p.val * fp8InitMem.read 1 (p.val * 128 + c.val)) =
          3 * fp8InitMem.read 1 c.val := by
      rw [Finset.sum_eq_single (0 : Fin 128)]
      · simp [fp8InitMem, Mem.read]
      · intro p _ hp
        have hp0 : p.val ≠ 0 := fun h0 => hp (Fin.ext h0)
        simp only [Mem.read, fp8InitMem_x_eq_zero hp0, zero_mul]
      · intro hmem
        exact absurd (Finset.mem_univ _) hmem
    rw [hsum] at h
    exact h
  refine ⟨m', hcall, ?_, ?_, ?_, ?_⟩
  · have h := hcol ⟨0, by decide⟩
    norm_num [fp8InitMem, Mem.read] at h
    exact h
  · have h := hcol ⟨1, by decide⟩
    norm_num [fp8InitMem, Mem.read] at h
    exact h
  · have h := hcol ⟨2, by decide⟩
    norm_num [fp8InitMem, Mem.read] at h
    exact h
  · have h := hcol ⟨127, by decide⟩
    norm_num [fp8InitMem, Mem.read] at h
    exact h

/-! ### 5. `QkNormRope` -/

/-- Concrete initial memory for `qkNormRope_endToEnd` at the smallest shape `requires` admits
(`T = 1`, `numQ = 1`, `numKV = 1`, `h = 1`, `bm = 1`, `eps = 3`):
- `qkv` (`0`): `q = [1, 1]` (RMS denom `2`), `k = [5, 1]` (RMS denom `4`), `v = [99, -42]`;
- `cosSin` (`1`): `cos = 3/5`, `sin = 4/5`;
- `qWeight` (`2`): `[2, 4]`, `kWeight` (`3`): `[4, 8]`. -/
private def qkInitMem : Mem
  | 0, 0 => 1
  | 0, 1 => 1
  | 0, 2 => 5
  | 0, 3 => 1
  | 0, 4 => 99
  | 0, 5 => -42
  | 1, 0 => 3 / 5
  | 1, 1 => 4 / 5
  | 2, 0 => 2
  | 2, 1 => 4
  | 3, 0 => 4
  | 3, 1 => 8
  | _, _ => 0

/-- End-to-end `QkNormRope` (`T = 1`, `numQ = 1`, `numKV = 1`, `h = 1`, `bm = 1`, `eps = 3` under
`FOps.exact`): `qOut = [-1, 2]` and `kOut = [7/5, 26/5]`. -/
theorem qkNormRope_endToEnd (junk : ℕ → ℝ) :
    ∃ m', pallasCall (Examples.QkNormRope.qkNormRopeGridSpec 1 1 1 1 1 0 1 2 3 4 5)
        (Examples.QkNormRope.qkNormRopeBody Examples.QkNormRope.FOps.exact 1 1 1 3)
        junk qkInitMem = some m' ∧
      m'.read 4 0 = -1 ∧ m'.read 4 1 = 2 ∧
      m'.read 5 0 = 7 / 5 ∧ m'.read 5 1 = 26 / 5 := by
  have hdisj : ∀ b ∈ ([4, 5] : List BufId), b ≠ 0 ∧ b ≠ 1 ∧ b ≠ 2 ∧ b ≠ 3 := by
    intro b hb
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hb
    rcases hb with rfl | rfl <;> decide
  obtain ⟨m', hcall, hout, -⟩ :=
    Examples.QkNormRope.qkNormRope_exact_correct 1 1 1 1 1 (by decide) 3 0 1 2 3 4 5 junk qkInitMem
      ⟨by norm_num, by decide, by decide, by decide, by decide, by decide, hdisj⟩
  refine ⟨m', hcall, ?_, ?_, ?_, ?_⟩
  · have h := congrArg (fun o => o.q.get3 ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨0, by decide⟩) hout
    simp only [Examples.QkNormRope.qkNormRopeSpec, Examples.QkNormRope.qkNormRopeExactMath,
      Examples.QkNormRope.extractQ, Examples.QkNormRope.unpackCos, Examples.QkNormRope.unpackSin,
      Tensor.ropeNeox, Tensor.rmsNorm, Tensor.get3, Tensor.get2, Tensor.get1,
      Tensor.of3, Tensor.of2, Layout.rowMajor, Layout.read,
      Idx.flat_three, Idx.flat_two, Idx.flat_one, sum_fin_two_mul_one, Mem.read] at h
    rw [dite_eq_left (by decide)] at h
    norm_num [qkInitMem] at h
    exact h
  · have h := congrArg (fun o => o.q.get3 ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨1, by decide⟩) hout
    simp only [Examples.QkNormRope.qkNormRopeSpec, Examples.QkNormRope.qkNormRopeExactMath,
      Examples.QkNormRope.extractQ, Examples.QkNormRope.unpackCos, Examples.QkNormRope.unpackSin,
      Tensor.ropeNeox, Tensor.rmsNorm, Tensor.get3, Tensor.get2, Tensor.get1,
      Tensor.of3, Tensor.of2, Layout.rowMajor, Layout.read,
      Idx.flat_three, Idx.flat_two, Idx.flat_one, sum_fin_two_mul_one, Mem.read] at h
    rw [dite_eq_right (by decide)] at h
    norm_num [qkInitMem] at h
    exact h
  · have h := congrArg (fun o => o.k.get3 ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨0, by decide⟩) hout
    simp only [Examples.QkNormRope.qkNormRopeSpec, Examples.QkNormRope.qkNormRopeExactMath,
      Examples.QkNormRope.extractK, Examples.QkNormRope.unpackCos, Examples.QkNormRope.unpackSin,
      Tensor.ropeNeox, Tensor.rmsNorm, Tensor.get3, Tensor.get2, Tensor.get1,
      Tensor.of3, Tensor.of2, Layout.rowMajor, Layout.read,
      Idx.flat_three, Idx.flat_two, Idx.flat_one, sum_fin_two_mul_one, Mem.read] at h
    rw [dite_eq_left (by decide)] at h
    norm_num [qkInitMem] at h
    exact h
  · have h := congrArg (fun o => o.k.get3 ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨1, by decide⟩) hout
    simp only [Examples.QkNormRope.qkNormRopeSpec, Examples.QkNormRope.qkNormRopeExactMath,
      Examples.QkNormRope.extractK, Examples.QkNormRope.unpackCos, Examples.QkNormRope.unpackSin,
      Tensor.ropeNeox, Tensor.rmsNorm, Tensor.get3, Tensor.get2, Tensor.get1,
      Tensor.of3, Tensor.of2, Layout.rowMajor, Layout.read,
      Idx.flat_three, Idx.flat_two, Idx.flat_one, sum_fin_two_mul_one, Mem.read] at h
    rw [dite_eq_right (by decide)] at h
    norm_num [qkInitMem] at h
    exact h

/-! ### 6. `BlockScaledMm` (128-block kernel with bias) -/

/-- Concrete initial memory for `blockwise128ScaledMm_endToEnd` (`gm = gn = gk = tileM = stepsK = 1`,
`tileN = 2`, `hasBias = true`):
`a` (`0`) has one non-zero entry `a[0, 0] = 4` so the 128-term block sum collapses to a single term;
`b` (`1`) has `b[0, 0] = 3`, `b[0, 1] = -5`; `scale_a` (`2`) is `[2]`; `scale_b` (`3`) is `[5, 3]`;
`bias` (`4`) is `[7, 10]`. -/
private def block128InitMem : Mem
  | 0, 0 => 4
  | 1, 0 => 3
  | 1, 1 => -5
  | 2, 0 => 2
  | 3, 0 => 5
  | 3, 1 => 3
  | 4, 0 => 7
  | 4, 1 => 10
  | _, _ => 0

private theorem block128InitMem_a_eq_zero {k : ℕ} (hk : k ≠ 0) : block128InitMem 0 k = 0 := by
  cases k with
  | zero => exact absurd rfl hk
  | succ _ => rfl

/-- End-to-end `BlockScaledMm` 128-block kernel with bias under `ScaledMmOps.exact`:
`out[0, 0] = 2 * 5 * (4 * 3) + 7 = 127` and `out[0, 1] = 2 * 3 * (4 * (-5)) + 10 = -110`. -/
theorem blockwise128ScaledMm_endToEnd (junk : ℕ → ℝ) :
    ∃ m', pallasCall (Examples.BlockScaledMm.blockwise128GridSpec 1 1 1 1 2 1 true 0 1 2 3 4 5)
        (Examples.BlockScaledMm.blockwise128Body Examples.BlockScaledMm.ScaledMmOps.exact 1 1 2 1 true)
        junk block128InitMem = some m' ∧
      m'.read 5 0 = 127 ∧ m'.read 5 1 = -110 := by
  obtain ⟨m', hcall, hval, -⟩ :=
    Examples.BlockScaledMm.blockwise128ScaledMm_correct Examples.BlockScaledMm.ScaledMmOps.exact
      1 1 1 1 2 1 true 0 1 2 3 4 5 (by decide) (by decide) (by decide) (by decide) (by decide)
      (by decide) (by decide) (by decide) (by decide) (by decide) (fun _ => by decide)
      junk block128InitMem
  have hcol : ∀ c : Fin 2,
      m'.read 5 c.val =
        block128InitMem.read 2 0 * block128InitMem.read 3 c.val * (4 * block128InitMem.read 1 c.val) +
          block128InitMem.read 4 c.val := by
    intro c
    have h := hval ⟨0, by decide⟩ c
    rw [Examples.BlockScaledMm.blockwise128ScaledMmElem_exact] at h
    simp only [one_mul, Finset.sum_range_one, zero_mul, zero_add, ite_true] at h
    have hsum :
        (∑ k ∈ Finset.range 128,
          block128InitMem.read 0 k * block128InitMem.read 1 (k * 2 + c.val)) =
          4 * block128InitMem.read 1 c.val := by
      rw [Finset.sum_eq_single 0]
      · simp [block128InitMem, Mem.read]
      · intro k _ hk
        simp only [Mem.read, block128InitMem_a_eq_zero hk, zero_mul]
      · simp
    rw [hsum] at h
    exact h
  refine ⟨m', hcall, ?_, ?_⟩
  · have h := hcol ⟨0, by decide⟩
    norm_num [block128InitMem, Mem.read] at h
    exact h
  · have h := hcol ⟨1, by decide⟩
    norm_num [block128InitMem, Mem.read] at h
    exact h

/-! ### 7. `GroupedScaledMm` -/

/-- Dimensions for `groupedScaledMm_endToEnd`, matching `Tests.GroupedScaledMm.validSchedule_shared_tile`:
two real groups (`G = 2`), two M tiles of `tileM = 2` rows (`M = 3` unpadded rows, empty virtual
group `[3, 3)`), one N tile of width `1`, one K tile of width `2`. -/
private def groupedDims : Examples.GroupedScaledMm.Dims where
  G := 2
  gn := 1
  tilesM := 2
  tilesK := 1
  tileM := 2
  tileN := 1
  tileK := 2

/-- Distinct buffer ids for all 12 arguments of `GroupedScaledMm`. -/
private def groupedBufs : Examples.GroupedScaledMm.Bufs where
  goBuf := 0
  gidBuf := 1
  mtBuf := 2
  ngBuf := 3
  mProbeBuf := 4
  kProbeBuf := 5
  nProbeBuf := 6
  aBuf := 7
  bBuf := 8
  saBuf := 9
  sbBuf := 10
  oBuf := 11

/-- Concrete initial memory for `groupedScaledMm_endToEnd`:
scalar-prefetch buffers `0..3` hold the schedule tables of `Tests.GroupedScaledMm` and `G = 2`;
`a` (`7`, `[4, 2]`) has rows `[1, 2]`, `[3, 1]`, `[2, 4]`;
`b` (`8`, `[2, 2, 1]`) has group 0 `[5, 3]` and group 1 `[2, 7]`;
`scale_a` (`9`) has `[2, 3, 5]`; `scale_b` (`10`) has `[4, 2]`. -/
private def groupedInitMem : Mem
  | 0, i => (Tests.GroupedScaledMm.go i : ℝ)
  | 1, v => (Tests.GroupedScaledMm.gid v : ℝ)
  | 2, v => (Tests.GroupedScaledMm.mt v : ℝ)
  | 3, 0 => 2
  | 7, 0 => 1
  | 7, 1 => 2
  | 7, 2 => 3
  | 7, 3 => 1
  | 7, 4 => 2
  | 7, 5 => 4
  | 8, 0 => 5
  | 8, 1 => 3
  | 8, 2 => 2
  | 8, 3 => 7
  | 9, 0 => 2
  | 9, 1 => 3
  | 9, 2 => 5
  | 10, 0 => 4
  | 10, 1 => 2
  | _, _ => 0

/-- End-to-end `GroupedScaledMm` with two real groups sharing M tile `0` (reusing the schedule
tables of `Tests.GroupedScaledMm`, where `go = [0, 1, 3, 3]` has `M = 3` and an empty virtual
group): row `0` (group 0) is `88`, row `1` (group 1, same M tile) is `78`, and row `2` (group 1,
M tile 1) is `320`. -/
theorem groupedScaledMm_endToEnd (junk : ℕ → ℝ) :
    ∃ m', pallasCall (Examples.GroupedScaledMm.gridSpec groupedDims groupedBufs)
        (Examples.GroupedScaledMm.body Examples.GroupedScaledMm.GroupedMmOps.exact groupedDims)
        junk groupedInitMem = some m' ∧
      m'.read 11 0 = 88 ∧ m'.read 11 1 = 78 ∧ m'.read 11 2 = 320 := by
  have hreq : Examples.GroupedScaledMm.Requires groupedDims groupedBufs
      Tests.GroupedScaledMm.go Tests.GroupedScaledMm.gid Tests.GroupedScaledMm.mt 3
      groupedInitMem := by
    refine
      { sched := Tests.GroupedScaledMm.validSchedule_shared_tile
        gn_pos := by decide
        tilesK_pos := by decide
        tileM_pos := by decide
        tileN_pos := by decide
        tileK_pos := by decide
        read_go := fun i hi => by
          dsimp only [groupedDims, groupedBufs] at hi ⊢
          refine (decodeInt32_eq_some_iff _ _).mpr ⟨by simp [groupedInitMem, Mem.read], ?_⟩
          interval_cases i <;> decide
        read_gid := fun v hv => by
          dsimp only [groupedDims, groupedBufs] at hv ⊢
          refine (decodeInt32_eq_some_iff _ _).mpr ⟨by simp [groupedInitMem, Mem.read], ?_⟩
          interval_cases v <;> decide
        read_mt := fun v hv => by
          dsimp only [groupedDims, groupedBufs] at hv ⊢
          refine (decodeInt32_eq_some_iff _ _).mpr ⟨by simp [groupedInitMem, Mem.read], ?_⟩
          interval_cases v <;> decide
        read_ng := (decodeInt32_eq_some_iff _ _).mpr
          ⟨by norm_num [groupedInitMem, Mem.read, groupedDims, groupedBufs], by decide⟩
        out_ne := by decide }
  obtain ⟨m', hcall, hval, -⟩ :=
    Examples.GroupedScaledMm.rowwiseScaledGroupedMm_correct
      Examples.GroupedScaledMm.GroupedMmOps.exact hreq junk
  refine ⟨m', hcall, ?_, ?_, ?_⟩
  · have h := hval 0 (by decide) 0 (by decide) 0 (by decide) (by decide) (by decide)
    simp only [groupedDims, groupedBufs, show (0 : ℕ) < 2 by decide, ite_true,
      Examples.GroupedScaledMm.groupedElem_exact, one_mul, Finset.sum_range_succ,
      Finset.sum_range_zero] at h
    norm_num [groupedInitMem, Mem.read] at h
    exact h
  · have h := hval 1 (by decide) 0 (by decide) 1 (by decide) (by decide) (by decide)
    simp only [groupedDims, groupedBufs, show (1 : ℕ) < 2 by decide, ite_true,
      Examples.GroupedScaledMm.groupedElem_exact, one_mul, Finset.sum_range_succ,
      Finset.sum_range_zero] at h
    norm_num [groupedInitMem, Mem.read] at h
    exact h
  · have h := hval 2 (by decide) 0 (by decide) 1 (by decide) (by decide) (by decide)
    simp only [groupedDims, groupedBufs, show (1 : ℕ) < 2 by decide, ite_true,
      Examples.GroupedScaledMm.groupedElem_exact, one_mul, Finset.sum_range_succ,
      Finset.sum_range_zero] at h
    norm_num [groupedInitMem, Mem.read] at h
    exact h

/-! ### 8. `RouterTopk` -/

section RouterTopk

open Examples.RouterTopk

private theorem routerScore_log3 : score RouterOps.exact .f32 (Real.log 3) = 3 / 4 := by
  simp only [score, RouterOps.exact, CastOps.cast, CastOps.exact, id]
  rw [Real.exp_neg, Real.exp_log (by norm_num)]
  norm_num

private theorem routerScore_zero : score RouterOps.exact .f32 0 = 1 / 2 := by
  simp only [score, RouterOps.exact, CastOps.cast, CastOps.exact, id]
  norm_num

private theorem routerScore_negLog3 : score RouterOps.exact .f32 (-Real.log 3) = 1 / 4 := by
  simp only [score, RouterOps.exact, CastOps.cast, CastOps.exact, id]
  rw [neg_neg, Real.exp_log (by norm_num)]
  norm_num

/-- `mathRow` at `RouterOps.exact`, `f32`, `k = 2`, renormalized with `eps = 1/4`, `scale = 5/2`,
once the scores `s` and biased choices `c` of the token are known. -/
private theorem routerRow (x b s c : Fin 3 → ℝ)
    (hs : ∀ e, score RouterOps.exact .f32 (x e) = s e)
    (hc : ∀ e, choice RouterOps.exact .f32 (x e) (b e) = c e) (i : ℕ) :
    (mathRow RouterOps.exact .f32 2 true (1 / 4) (5 / 2) x b).1 i =
        gatherAt s (atRank c i) *
          ((5 / 2) / (gatherAt s (atRank c 0) + gatherAt s (atRank c 1) + 1 / 4)) ∧
      (mathRow RouterOps.exact .f32 2 true (1 / 4) (5 / 2) x b).2 i = atRank c i := by
  have hs' : (fun e => score RouterOps.exact .f32 (x e)) = s := funext hs
  have hc' : (fun e => choice RouterOps.exact .f32 (x e) (b e)) = c := funext hc
  simp only [mathRow, hs', hc', renormRow, ↓reduceIte, foldSum_exact]
  simp only [RouterOps.exact, Fin.sum_univ_two, Fin.val_zero, Fin.val_one]
  exact ⟨trivial, trivial⟩

open Classical in
private theorem rank_three (c : Fin 3 → ℝ) (e : Fin 3) :
    rank c e = (if Before c 0 e then 1 else 0) + (if Before c 1 e then 1 else 0) +
      (if Before c 2 e then 1 else 0) := by
  rw [rank, Finset.card_filter, Fin.sum_univ_three]

/-- Concrete initial memory for `routerTopk_endToEnd` (`tokens = 3`, `block = 2`, `experts = 3`,
`k = 2`, so `grid = [2]` with a partial second tile holding token 2):
- `logits` (`0`, `[3, 3]`):
  - token 0: `[log 3, 0, -log 3]` (scores `[3/4, 1/2, 1/4]`),
  - token 1: `[log 3, -log 3, -log 3]` (scores `[3/4, 1/4, 1/4]`),
  - token 2: `[-log 3, log 3, -log 3]` (scores `[1/4, 3/4, 1/4]`);
- `bias` (`1`, `[3]`): `[0, 1/2, 1]`, giving biased choices `[3/4, 1, 5/4]`, `[3/4, 3/4, 5/4]`,
  and `[1/4, 5/4, 5/4]`: token 0 picks `2, 1` by bias against unbiased score order; token 1 picks
  `2` then breaks the `0` vs `1` tie toward `0`; token 2 (in the partial edge tile) breaks the `1`
  vs `2` tie toward `1` then picks `2`. -/
private def routerInitMem : Mem
  | 0, 0 => Real.log 3
  | 0, 2 => -Real.log 3
  | 0, 3 => Real.log 3
  | 0, 4 => -Real.log 3
  | 0, 5 => -Real.log 3
  | 0, 6 => -Real.log 3
  | 0, 7 => Real.log 3
  | 0, 8 => -Real.log 3
  | 1, 1 => 1 / 2
  | 1, 2 => 1
  | _, _ => 0

/-- End-to-end `RouterTopk` on the gridded round-loop path (`tokens = 3`, `block = 2`,
`experts = 3`, `k = 2`, `grid = [2]` with a partial trailing tile, `f32` logits, renormalized with
`eps = 1/4`, `scale = 5/2`, under `RouterOps.exact`): transposed `[k, tokens]` outputs are
`weights = [[5/8, 1/2, 3/2], [5/4, 3/2, 1/2]]` and `ids = [[2, 2, 1], [1, 0, 2]]`. -/
theorem routerTopk_endToEnd (junk : ℕ → ℝ) :
    ∃ m', routerTopkRun RouterOps.exact .f32 3 2 3 2 true (1 / 4) (5 / 2) 0 1 2 3
        junk routerInitMem = some m' ∧
      m'.read 2 0 = 5 / 8 ∧ m'.read 2 1 = 1 / 2 ∧ m'.read 2 2 = 3 / 2 ∧
      m'.read 2 3 = 5 / 4 ∧ m'.read 2 4 = 3 / 2 ∧ m'.read 2 5 = 1 / 2 ∧
      m'.read 3 0 = 2 ∧ m'.read 3 1 = 2 ∧ m'.read 3 2 = 1 ∧
      m'.read 3 3 = 1 ∧ m'.read 3 4 = 0 ∧ m'.read 3 5 = 2 := by
  obtain ⟨m', hcall, hval, -⟩ :=
    routerTopk_correct RouterOps.exact .f32 3 2 3 2 (by decide)
      ⟨by decide, by decide, by decide, by decide⟩ true (1 / 4) (5 / 2) 0 1 2 3
      (by decide) (by decide) (by decide) (by decide) (by decide) junk routerInitMem
  -- token 0: scores [3/4, 1/2, 1/4], choices [3/4, 1, 5/4]
  have r0 := routerRow (fun e : Fin 3 => routerInitMem.read 0 (0 * 3 + e.val))
    (fun e : Fin 3 => routerInitMem.read 1 e.val) ![3 / 4, 1 / 2, 1 / 4] ![3 / 4, 1, 5 / 4]
    (by
      intro e
      fin_cases e
      exacts [routerScore_log3, routerScore_zero, routerScore_negLog3])
    (by
      intro e
      fin_cases e
      · show score RouterOps.exact .f32 (Real.log 3) + 0 = 3 / 4
        rw [routerScore_log3]; norm_num
      · show score RouterOps.exact .f32 0 + 1 / 2 = 1
        rw [routerScore_zero]; norm_num
      · show score RouterOps.exact .f32 (-Real.log 3) + 1 = 5 / 4
        rw [routerScore_negLog3]; norm_num)
  -- token 1: scores [3/4, 1/4, 1/4], choices [3/4, 3/4, 5/4]
  have r1 := routerRow (fun e : Fin 3 => routerInitMem.read 0 (1 * 3 + e.val))
    (fun e : Fin 3 => routerInitMem.read 1 e.val) ![3 / 4, 1 / 4, 1 / 4] ![3 / 4, 3 / 4, 5 / 4]
    (by
      intro e
      fin_cases e
      exacts [routerScore_log3, routerScore_negLog3, routerScore_negLog3])
    (by
      intro e
      fin_cases e
      · show score RouterOps.exact .f32 (Real.log 3) + 0 = 3 / 4
        rw [routerScore_log3]; norm_num
      · show score RouterOps.exact .f32 (-Real.log 3) + 1 / 2 = 3 / 4
        rw [routerScore_negLog3]; norm_num
      · show score RouterOps.exact .f32 (-Real.log 3) + 1 = 5 / 4
        rw [routerScore_negLog3]; norm_num)
  -- token 2 (partial edge tile): scores [1/4, 3/4, 1/4], choices [1/4, 5/4, 5/4]
  have r2 := routerRow (fun e : Fin 3 => routerInitMem.read 0 (2 * 3 + e.val))
    (fun e : Fin 3 => routerInitMem.read 1 e.val) ![1 / 4, 3 / 4, 1 / 4] ![1 / 4, 5 / 4, 5 / 4]
    (by
      intro e
      fin_cases e
      exacts [routerScore_negLog3, routerScore_log3, routerScore_negLog3])
    (by
      intro e
      fin_cases e
      · show score RouterOps.exact .f32 (-Real.log 3) + 0 = 1 / 4
        rw [routerScore_negLog3]; norm_num
      · show score RouterOps.exact .f32 (Real.log 3) + 1 / 2 = 5 / 4
        rw [routerScore_log3]; norm_num
      · show score RouterOps.exact .f32 (-Real.log 3) + 1 = 5 / 4
        rw [routerScore_negLog3]; norm_num)
  have a00 : atRank ![(3 : ℝ) / 4, 1, 5 / 4] 0 = 2 :=
    atRank_eq_of_rank _ (e := 2) (by rw [rank_three]; simp [Before]; norm_num)
  have a01 : atRank ![(3 : ℝ) / 4, 1, 5 / 4] 1 = 1 :=
    atRank_eq_of_rank _ (e := 1) (by rw [rank_three]; simp [Before]; norm_num)
  have a10 : atRank ![(3 : ℝ) / 4, 3 / 4, 5 / 4] 0 = 2 :=
    atRank_eq_of_rank _ (e := 2) (by rw [rank_three]; simp [Before]; norm_num)
  have a11 : atRank ![(3 : ℝ) / 4, 3 / 4, 5 / 4] 1 = 0 :=
    atRank_eq_of_rank _ (e := 0) (by rw [rank_three]; simp [Before]; norm_num)
  have a20 : atRank ![(1 : ℝ) / 4, 5 / 4, 5 / 4] 0 = 1 :=
    atRank_eq_of_rank _ (e := 1) (by rw [rank_three]; simp [Before]; norm_num)
  have a21 : atRank ![(1 : ℝ) / 4, 5 / 4, 5 / 4] 1 = 2 :=
    atRank_eq_of_rank _ (e := 2) (by rw [rank_three]; simp [Before]; norm_num)
  have v00 := hval ⟨0, by decide⟩ ⟨0, by decide⟩
  have v01 := hval ⟨0, by decide⟩ ⟨1, by decide⟩
  have v02 := hval ⟨0, by decide⟩ ⟨2, by decide⟩
  have v10 := hval ⟨1, by decide⟩ ⟨0, by decide⟩
  have v11 := hval ⟨1, by decide⟩ ⟨1, by decide⟩
  have v12 := hval ⟨1, by decide⟩ ⟨2, by decide⟩
  simp only [(r0 _).1, (r0 _).2, (r1 _).1, (r1 _).2, (r2 _).1, (r2 _).2,
    a00, a01, a10, a11, a20, a21] at v00 v01 v02 v10 v11 v12
  refine ⟨m', hcall, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · have h := v00.1; norm_num [gatherAt] at h; exact h
  · have h := v01.1; norm_num [gatherAt] at h; exact h
  · have h := v02.1; norm_num [gatherAt] at h; exact h
  · have h := v10.1; norm_num [gatherAt] at h; exact h
  · have h := v11.1; norm_num [gatherAt] at h; exact h
  · have h := v12.1; norm_num [gatherAt] at h; exact h
  · have h := v00.2; norm_num at h; exact h
  · have h := v01.2; norm_num at h; exact h
  · have h := v02.2; norm_num at h; exact h
  · have h := v10.2; norm_num at h; exact h
  · have h := v11.2; norm_num at h; exact h
  · have h := v12.2; norm_num at h; exact h

/-- Concrete initial memory for `routerTopk1tok_endToEnd` (`experts = 128`, `k = 2`):
- `logits` (`0`, `[1, 128]`): expert 1 has `log 3` (score `3/4`), expert 2 has `0` (score `1/2`),
  every other expert has `-log 3` (score `1/4`);
- `bias` (`1`, `[128]`): expert 1 has `1/2` (choice `5/4`), expert 2 has `1` (choice `3/2`),
  every other expert has `0` (choice `1/4`). -/
private def router1tokInitMem : Mem
  | 0, 1 => Real.log 3
  | 0, 2 => 0
  | 0, _ => -Real.log 3
  | 1, 1 => 1 / 2
  | 1, 2 => 1
  | _, _ => 0

private theorem router1tokInitMem_logits_other {e : ℕ} (h1 : e ≠ 1) (h2 : e ≠ 2) :
    router1tokInitMem 0 e = -Real.log 3 := by
  match e with
  | 0 => rfl
  | 1 => exact absurd rfl h1
  | 2 => exact absurd rfl h2
  | _ + 3 => rfl

private theorem router1tokInitMem_bias_other {e : ℕ} (h1 : e ≠ 1) (h2 : e ≠ 2) :
    router1tokInitMem 1 e = 0 := by
  match e with
  | 0 => rfl
  | 1 => exact absurd rfl h1
  | 2 => exact absurd rfl h2
  | _ + 3 => rfl

open Classical in
/-- End-to-end `RouterTopk` on the one-token rank path (`experts = 128`, `k = 2`, `f32` logits,
renormalized with `eps = 1/4`, `scale = 3`, under `RouterOps.exact`): `weights = [1, 3/2]` and
`ids = [2, 1]`. -/
theorem routerTopk1tok_endToEnd (junk : ℕ → ℝ) :
    ∃ m', routerTopk1tokRun RouterOps.exact .f32 128 2 true (1 / 4) 3 0 1 2 3
        junk router1tokInitMem = some m' ∧
      m'.read 2 0 = 1 ∧ m'.read 2 1 = 3 / 2 ∧
      m'.read 3 0 = 2 ∧ m'.read 3 1 = 1 := by
  obtain ⟨m', hcall, hval, -⟩ :=
    routerTopk1tok_correct RouterOps.exact .f32 128 2
      ⟨by decide, by decide, by decide, by decide⟩ true (1 / 4) 3 0 1 2 3
      (by decide) (by decide) (by decide) (by decide) (by decide) junk router1tokInitMem
  let s128 : Fin 128 → ℝ := fun e => if e = 1 then 3 / 4 else if e = 2 then 1 / 2 else 1 / 4
  let c128 : Fin 128 → ℝ := fun e => if e = 1 then 5 / 4 else if e = 2 then 3 / 2 else 1 / 4
  have h21 : (2 : Fin 128) ≠ 1 := by decide
  have hs : (fun e : Fin 128 => score RouterOps.exact .f32 (router1tokInitMem.read 0 e.val)) = s128 := by
    funext e
    by_cases h1 : e = 1
    · subst h1
      simpa [s128, router1tokInitMem, Mem.read] using routerScore_log3
    · by_cases h2 : e = 2
      · subst h2
        simpa [s128, h21, router1tokInitMem, Mem.read] using routerScore_zero
      · have hv1 : e.val ≠ 1 := fun h => h1 (Fin.ext h)
        have hv2 : e.val ≠ 2 := fun h => h2 (Fin.ext h)
        simp only [s128, h1, h2, ↓reduceIte, Mem.read, router1tokInitMem_logits_other hv1 hv2]
        exact routerScore_negLog3
  have hc : (fun e : Fin 128 =>
      Examples.RouterTopk.choice RouterOps.exact .f32 (router1tokInitMem.read 0 e.val)
        (router1tokInitMem.read 1 e.val)) =
      c128 := by
    funext e
    simp only [Examples.RouterTopk.choice]
    have hse := congrFun hs e
    rw [hse]
    simp only [RouterOps.exact]
    by_cases h1 : e = 1
    · subst h1; simp [s128, c128, router1tokInitMem, Mem.read]; norm_num
    · by_cases h2 : e = 2
      · subst h2; simp [s128, c128, h21, router1tokInitMem, Mem.read]; norm_num
      · have hv1 : e.val ≠ 1 := fun h => h1 (Fin.ext h)
        have hv2 : e.val ≠ 2 := fun h => h2 (Fin.ext h)
        simp only [s128, c128, h1, h2, ↓reduceIte, Mem.read, router1tokInitMem_bias_other hv1 hv2]
        norm_num
  have hr2 : rank c128 2 = 0 := by
    rw [rank, Finset.card_eq_zero, Finset.filter_eq_empty_iff]
    intro j _ hbef
    rcases hbef with hlt | ⟨heq, hjlt⟩
    · by_cases h1 : j = 1
      · subst h1; simp [c128, h21] at hlt; norm_num at hlt
      · by_cases h2 : j = 2
        · subst h2; exact lt_irrefl _ hlt
        · simp only [c128, h1, h2, h21, ↓reduceIte] at hlt
          norm_num at hlt
    · by_cases h1 : j = 1
      · subst h1; simp [c128, h21] at heq; norm_num at heq
      · by_cases h2 : j = 2
        · subst h2; exact lt_irrefl _ hjlt
        · simp only [c128, h1, h2, h21, ↓reduceIte] at heq
          norm_num at heq
  have hr1 : rank c128 1 = 1 := by
    have hfilt : (Finset.univ.filter fun j : Fin 128 => Before c128 j 1) = {2} := by
      ext j
      simp only [Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_singleton]
      constructor
      · intro hbef
        by_cases h2 : j = 2
        · exact h2
        · exfalso
          by_cases h1 : j = 1
          · subst h1; exact before_irrefl c128 1 hbef
          · rcases hbef with hlt | ⟨heq, _⟩
            · simp only [c128, h1, h2, ↓reduceIte] at hlt; norm_num at hlt
            · simp only [c128, h1, h2, ↓reduceIte] at heq; norm_num at heq
      · rintro rfl
        left
        simp [c128, h21]
        norm_num
    rw [rank, hfilt, Finset.card_singleton]
  have a0 : atRank c128 0 = 2 := atRank_eq_of_rank c128 hr2
  have a1 : atRank c128 1 = 1 := atRank_eq_of_rank c128 hr1
  have hg2 : gatherAt s128 2 = 1 / 2 := by
    simp [gatherAt, s128, Fin.ext_iff]
  have hg1 : gatherAt s128 1 = 3 / 4 := by
    simp [gatherAt, s128, Fin.ext_iff]
  have v0 := hval ⟨0, by decide⟩
  have v1 := hval ⟨1, by decide⟩
  simp only [mathRow1tok, hs, hc, renormRow1tok, ↓reduceIte] at v0 v1
  simp only [RouterOps.exact, Fin.sum_univ_two, Fin.val_zero, Fin.val_one, a0, a1, hg2, hg1] at v0 v1
  refine ⟨m', hcall, ?_, ?_, ?_, ?_⟩
  · have h := v0.1; norm_num at h; exact h
  · have h := v1.1; norm_num at h; exact h
  · have h := v0.2; norm_num at h; exact h
  · have h := v1.2; norm_num at h; exact h

end RouterTopk

/-! ### 9. `JaxbenchGemm` -/

/-- Concrete initial memory for `jaxbenchGemm_endToEnd` (`gm = 2`, `gn = 2`, `gk = 2`, `l = 2`,
`r = 3`, `bk = 2`, so `M = 4`, `N = 6`, `K = 4`):
- `x [4, 4]` (`0`): `[[1, 2, -1, 3], [2, -1, 4, 0], [0, 3, 2, -2], [-1, 1, 3, 2]]`;
- `y [4, 6]` (`1`): `[[2, -1, 3, 1, 4, 0], [1, 3, 0, -2, 2, 1], [-3, 2, 1, 4, 0, -1],
  [4, 0, 2, 5, -1, 3]]`. -/
private def jaxbenchGemmInitMem : Mem
  | 0, 0 => 1
  | 0, 1 => 2
  | 0, 2 => -1
  | 0, 3 => 3
  | 0, 4 => 2
  | 0, 5 => -1
  | 0, 6 => 4
  | 0, 7 => 0
  | 0, 8 => 0
  | 0, 9 => 3
  | 0, 10 => 2
  | 0, 11 => -2
  | 0, 12 => -1
  | 0, 13 => 1
  | 0, 14 => 3
  | 0, 15 => 2
  | 1, 0 => 2
  | 1, 1 => -1
  | 1, 2 => 3
  | 1, 3 => 1
  | 1, 4 => 4
  | 1, 5 => 0
  | 1, 6 => 1
  | 1, 7 => 3
  | 1, 8 => 0
  | 1, 9 => -2
  | 1, 10 => 2
  | 1, 11 => 1
  | 1, 12 => -3
  | 1, 13 => 2
  | 1, 14 => 1
  | 1, 15 => 4
  | 1, 16 => 0
  | 1, 17 => -1
  | 1, 18 => 4
  | 1, 19 => 0
  | 1, 20 => 2
  | 1, 21 => 5
  | 1, 22 => -1
  | 1, 23 => 3
  | _, _ => 0

/-- End-to-end `JaxbenchGemm` (`gm = 2`, `gn = 2`, `gk = 2`, `l = 2`, `r = 3`, `bk = 2`,
under `GemmOps.exact`): checks six asymmetric entries spanning all four `(mi, ni)` output tiles and
both K tiles (`(0,0)=19`, `(0,4)=5`, `(1,2)=10`, `(2,3)=-8`, `(3,1)=10`, `(3,5)=4`). -/
theorem jaxbenchGemm_endToEnd (junk : ℕ → ℝ) :
    ∃ m', pallasCall (Examples.JaxbenchGemm.gridSpec 2 2 2 2 3 2 0 1 2)
        (Examples.JaxbenchGemm.body Examples.JaxbenchGemm.GemmOps.exact 2 3 2)
        junk jaxbenchGemmInitMem = some m' ∧
      m'.read 2 0 = 19 ∧ m'.read 2 4 = 5 ∧ m'.read 2 8 = 10 ∧
      m'.read 2 15 = -8 ∧ m'.read 2 19 = 10 ∧ m'.read 2 23 = 4 := by
  obtain ⟨m', hcall, hval, -⟩ :=
    Examples.JaxbenchGemm.jaxbenchGemm_correct Examples.JaxbenchGemm.GemmOps.exact 2 2 2 2 3 2
      0 1 2 (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)
      (by decide) (by decide) junk jaxbenchGemmInitMem
  have hentry : ∀ (row : Fin 4) (col : Fin 6),
      m'.read 2 (row.val * 6 + col.val) =
        ∑ k ∈ Finset.range 4,
          jaxbenchGemmInitMem.read 0 (row.val * 4 + k) *
            jaxbenchGemmInitMem.read 1 (k * 6 + col.val) := by
    intro row col
    have h := hval row col
    rw [Examples.JaxbenchGemm.jaxbenchGemmElem_exact] at h
    exact h
  refine ⟨m', hcall, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · have h := hentry ⟨0, by decide⟩ ⟨0, by decide⟩
    simp only [Finset.sum_range_succ, Finset.sum_range_zero] at h
    norm_num [jaxbenchGemmInitMem, Mem.read] at h
    exact h
  · have h := hentry ⟨0, by decide⟩ ⟨4, by decide⟩
    simp only [Finset.sum_range_succ, Finset.sum_range_zero] at h
    norm_num [jaxbenchGemmInitMem, Mem.read] at h
    exact h
  · have h := hentry ⟨1, by decide⟩ ⟨2, by decide⟩
    simp only [Finset.sum_range_succ, Finset.sum_range_zero] at h
    norm_num [jaxbenchGemmInitMem, Mem.read] at h
    exact h
  · have h := hentry ⟨2, by decide⟩ ⟨3, by decide⟩
    simp only [Finset.sum_range_succ, Finset.sum_range_zero] at h
    norm_num [jaxbenchGemmInitMem, Mem.read] at h
    exact h
  · have h := hentry ⟨3, by decide⟩ ⟨1, by decide⟩
    simp only [Finset.sum_range_succ, Finset.sum_range_zero] at h
    norm_num [jaxbenchGemmInitMem, Mem.read] at h
    exact h
  · have h := hentry ⟨3, by decide⟩ ⟨5, by decide⟩
    simp only [Finset.sum_range_succ, Finset.sum_range_zero] at h
    norm_num [jaxbenchGemmInitMem, Mem.read] at h
    exact h

/-! ### 10. `JaxbenchMhc` -/

section JaxbenchMhc

open Examples.JaxbenchMhc

private theorem sqrt_nine : Real.sqrt 9 = 3 := by
  rw [show (9 : ℝ) = 3 ^ 2 by norm_num, Real.sqrt_sq (by norm_num)]

private theorem mhc_exp_neg_log3 : Real.exp (-Real.log 3) = 1 / 3 := by
  rw [Real.exp_neg, Real.exp_log (by norm_num)]
  norm_num

private theorem mhc_exp_log3 : Real.exp (Real.log 3) = 3 :=
  Real.exp_log (by norm_num)

/-- Dimensions for `jaxbenchMhc_endToEnd`: two token blocks (`paddedTokens = 2, tb = 1`),
two residual streams (`hcMult = 2`), hidden size `2` (`hcHidden = 4`), and `hcMult3 = 3`. -/
private def mhcDims : Dims where
  paddedTokens := 2
  tb := 1
  hcMult := 2
  hiddenSize := 2
  hcMult3 := 3

/-- Distinct buffer ids for all 9 inputs and 4 outputs of `JaxbenchMhc`. -/
private def mhcBufs : Bufs where
  xBuf := 0
  resBuf := 1
  postBuf := 2
  combBuf := 3
  fnHiBuf := 4
  fnMidBuf := 5
  fnLoBuf := 6
  scBuf := 7
  hbBuf := 8
  newResBuf := 9
  mixesBuf := 10
  sqrsumBuf := 11
  layerBuf := 12

/-- Concrete asymmetric initial memory for `jaxbenchMhc_endToEnd` (`highestPrecision = true`,
`rmsEps = 3/2`, `hcPreEps = 1/4`):
- Token 0 produces `new_res = [1, 2, 3, 4]`, `sqrsum = 30` (`invRms = 1/3`), `mixes = [3, 0, 14]`,
  `pre_mix = [1, 3/4]`, `layer2d = [13/4, 5]`.
- Token 1 produces `new_res = [2, 1, -2, 1]`, `sqrsum = 10` (`invRms = 1/2`), `mixes = [-2, 2, 3]`,
  `pre_mix = [1/2, 1]`, `layer2d = [-1, 3/2]`. -/
private def mhcInitMem : Mem
  -- x [2, 2]: [[1, 1], [1, -1]]
  | 0, 0 => 1
  | 0, 1 => 1
  | 0, 2 => 1
  | 0, 3 => -1
  -- res [2, 4]: [[1, 2, 1, 1], [1, 1, 1, 2]]
  | 1, 0 => 1
  | 1, 1 => 2
  | 1, 2 => 1
  | 1, 3 => 1
  | 1, 4 => 1
  | 1, 5 => 1
  | 1, 6 => 1
  | 1, 7 => 2
  -- post [2, 2]: [[2, 1], [2, -1]]
  | 2, 0 => 2
  | 2, 1 => 1
  | 2, 2 => 2
  | 2, 3 => -1
  -- comb [2, 4]: [[1, 1, -2, 1], [-3, -2, 3, 1]]
  | 3, 0 => 1
  | 3, 1 => 1
  | 3, 2 => -2
  | 3, 3 => 1
  | 3, 4 => -3
  | 3, 5 => -2
  | 3, 6 => 3
  | 3, 7 => 1
  -- fnHi [3, 4]: [[2, -3, 1, 0], [1, -2, 0, 1], [1, 0, 0, 1]]
  | 4, 0 => 2
  | 4, 1 => -3
  | 4, 2 => 1
  | 4, 4 => 1
  | 4, 5 => -2
  | 4, 7 => 1
  | 4, 8 => 1
  | 4, 11 => 1
  -- fnMid [3, 4]: [[1, -2, 1, 0], [1, 0, 0, 0], [0, 1, 0, 1]]
  | 5, 0 => 1
  | 5, 1 => -2
  | 5, 2 => 1
  | 5, 4 => 1
  | 5, 9 => 1
  | 5, 11 => 1
  -- fnLo [3, 4]: [[0, 0, 0, 1], [0, -1, 0, 0], [0, 0, 1, 0]]
  | 6, 3 => 1
  | 6, 5 => -1
  | 6, 10 => 1
  -- sc [1, 3]: [log 3, 99, -77]
  | 7, 0 => Real.log 3
  | 7, 1 => 99
  | 7, 2 => -77
  -- hb [1, 3]: [0, 0, 5]
  | 8, 2 => 5
  | _, _ => 0

private def mhcG0 : Fin 4 → ℝ
  | ⟨0, _⟩ => 1
  | ⟨1, _⟩ => 2
  | ⟨2, _⟩ => 3
  | ⟨3, _⟩ => 4

private def mhcG1 : Fin 4 → ℝ
  | ⟨0, _⟩ => 2
  | ⟨1, _⟩ => 1
  | ⟨2, _⟩ => -2
  | ⟨3, _⟩ => 1

private theorem sum_fin_mhcMult (f : Fin mhcDims.hcMult → ℝ) :
    (∑ i : Fin mhcDims.hcMult, f i) = f ⟨0, by decide⟩ + f ⟨1, by decide⟩ :=
  Fin.sum_univ_two f

private theorem sum_fin_mhcHidden (f : Fin mhcDims.hcHidden → ℝ) :
    (∑ k : Fin mhcDims.hcHidden, f k) =
      f ⟨0, by decide⟩ + f ⟨1, by decide⟩ + f ⟨2, by decide⟩ + f ⟨3, by decide⟩ :=
  Fin.sum_univ_four f

private theorem mhc_g0 :
    mhcNewResRow MhcOps.exact mhcDims
      (fun c : Fin mhcDims.hiddenSize => mhcInitMem.read 0 (0 * mhcDims.hiddenSize + c.val))
      (fun k : Fin mhcDims.hcHidden => mhcInitMem.read 1 (0 * mhcDims.hcHidden + k.val))
      (fun j : Fin mhcDims.hcMult => mhcInitMem.read 2 (0 * mhcDims.hcMult + j.val))
      (fun k : Fin (mhcDims.hcMult * mhcDims.hcMult) =>
        mhcInitMem.read 3 (0 * (mhcDims.hcMult * mhcDims.hcMult) + k.val)) =
      mhcG0 := by
  funext k
  fin_cases k
  · refine (jaxbenchMhcStream_exact mhcDims _ _ _ _ ⟨0, by decide⟩ ⟨0, by decide⟩).trans ?_
    rw [sum_fin_mhcMult]
    norm_num [mhcG0, mhcInitMem, Mem.read, mhcDims]
  · refine (jaxbenchMhcStream_exact mhcDims _ _ _ _ ⟨0, by decide⟩ ⟨1, by decide⟩).trans ?_
    rw [sum_fin_mhcMult]
    norm_num [mhcG0, mhcInitMem, Mem.read, mhcDims]
  · refine (jaxbenchMhcStream_exact mhcDims _ _ _ _ ⟨1, by decide⟩ ⟨0, by decide⟩).trans ?_
    rw [sum_fin_mhcMult]
    norm_num [mhcG0, mhcInitMem, Mem.read, mhcDims]
  · refine (jaxbenchMhcStream_exact mhcDims _ _ _ _ ⟨1, by decide⟩ ⟨1, by decide⟩).trans ?_
    rw [sum_fin_mhcMult]
    norm_num [mhcG0, mhcInitMem, Mem.read, mhcDims]

private theorem mhc_g1 :
    mhcNewResRow MhcOps.exact mhcDims
      (fun c : Fin mhcDims.hiddenSize => mhcInitMem.read 0 (1 * mhcDims.hiddenSize + c.val))
      (fun k : Fin mhcDims.hcHidden => mhcInitMem.read 1 (1 * mhcDims.hcHidden + k.val))
      (fun j : Fin mhcDims.hcMult => mhcInitMem.read 2 (1 * mhcDims.hcMult + j.val))
      (fun k : Fin (mhcDims.hcMult * mhcDims.hcMult) =>
        mhcInitMem.read 3 (1 * (mhcDims.hcMult * mhcDims.hcMult) + k.val)) =
      mhcG1 := by
  funext k
  fin_cases k
  · refine (jaxbenchMhcStream_exact mhcDims _ _ _ _ ⟨0, by decide⟩ ⟨0, by decide⟩).trans ?_
    rw [sum_fin_mhcMult]
    norm_num [mhcG1, mhcInitMem, Mem.read, mhcDims, Dims.hcHidden]
  · refine (jaxbenchMhcStream_exact mhcDims _ _ _ _ ⟨0, by decide⟩ ⟨1, by decide⟩).trans ?_
    rw [sum_fin_mhcMult]
    norm_num [mhcG1, mhcInitMem, Mem.read, mhcDims, Dims.hcHidden]
  · refine (jaxbenchMhcStream_exact mhcDims _ _ _ _ ⟨1, by decide⟩ ⟨0, by decide⟩).trans ?_
    rw [sum_fin_mhcMult]
    norm_num [mhcG1, mhcInitMem, Mem.read, mhcDims, Dims.hcHidden]
  · refine (jaxbenchMhcStream_exact mhcDims _ _ _ _ ⟨1, by decide⟩ ⟨1, by decide⟩).trans ?_
    rw [sum_fin_mhcMult]
    norm_num [mhcG1, mhcInitMem, Mem.read, mhcDims, Dims.hcHidden]

/-- End-to-end `JaxbenchMhc` (`paddedTokens = 2, tb = 1, hcMult = 2, hiddenSize = 2, hcMult3 = 3`,
`highestPrecision = true`, `rmsEps = 3/2`, `hcPreEps = 1/4`, under `MhcOps.exact`): checks all four
outputs (`new_res`, `mixes`, `sqrsum`, `layer2d`) on both token blocks. -/
theorem jaxbenchMhc_endToEnd (junk : ℕ → ℝ) :
    ∃ m', jaxbenchMhcRun MhcOps.exact mhcDims true (3 / 2) (1 / 4) mhcBufs junk mhcInitMem =
        some m' ∧
      -- new_res [2, 4]
      m'.read 9 0 = 1 ∧ m'.read 9 1 = 2 ∧ m'.read 9 2 = 3 ∧ m'.read 9 3 = 4 ∧
      m'.read 9 4 = 2 ∧ m'.read 9 5 = 1 ∧ m'.read 9 6 = -2 ∧ m'.read 9 7 = 1 ∧
      -- mixes [2, 3]
      m'.read 10 0 = 3 ∧ m'.read 10 1 = 0 ∧ m'.read 10 2 = 14 ∧
      m'.read 10 3 = -2 ∧ m'.read 10 4 = 2 ∧ m'.read 10 5 = 3 ∧
      -- sqrsum [2, 1]
      m'.read 11 0 = 30 ∧ m'.read 11 1 = 10 ∧
      -- layer2d [2, 2]
      m'.read 12 0 = 13 / 4 ∧ m'.read 12 1 = 5 ∧ m'.read 12 2 = -1 ∧ m'.read 12 3 = 3 / 2 := by
  have hd : mhcDims.Valid :=
    ⟨by decide, by decide, by decide, by decide, by decide, by decide⟩
  have hb : mhcBufs.Disjoint := ⟨by decide, by decide⟩
  obtain ⟨m', hcall, hval, -⟩ :=
    jaxbenchMhc_correct MhcOps.exact mhcDims hd true (3 / 2) (1 / 4) mhcBufs hb junk mhcInitMem
  obtain ⟨hnew0, hmix0, hsqr0, hlay0⟩ := hval ⟨0, by decide⟩
  obtain ⟨hnew1, hmix1, hsqr1, hlay1⟩ := hval ⟨1, by decide⟩
  dsimp only [mhcBufs] at hnew0 hmix0 hsqr0 hlay0 hnew1 hmix1 hsqr1 hlay1
  refine ⟨m', hcall, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  -- new_res token 0
  · have h := hnew0 ⟨0, by decide⟩; rw [mhc_g0] at h; exact h
  · have h := hnew0 ⟨1, by decide⟩; rw [mhc_g0] at h; exact h
  · have h := hnew0 ⟨2, by decide⟩; rw [mhc_g0] at h; exact h
  · have h := hnew0 ⟨3, by decide⟩; rw [mhc_g0] at h; exact h
  -- new_res token 1
  · have h := hnew1 ⟨0, by decide⟩; rw [mhc_g1] at h; exact h
  · have h := hnew1 ⟨1, by decide⟩; rw [mhc_g1] at h; exact h
  · have h := hnew1 ⟨2, by decide⟩; rw [mhc_g1] at h; exact h
  · have h := hnew1 ⟨3, by decide⟩; rw [mhc_g1] at h; exact h
  -- mixes token 0
  · have h := hmix0 ⟨0, by decide⟩
    rw [jaxbenchMhcMix_exact, mhc_g0, sum_fin_mhcHidden] at h
    norm_num [mhcG0, mhcInitMem, Mem.read] at h
    exact h
  · have h := hmix0 ⟨1, by decide⟩
    rw [jaxbenchMhcMix_exact, mhc_g0, sum_fin_mhcHidden] at h
    norm_num [mhcG0, mhcInitMem, Mem.read, mhcDims, Dims.hcHidden] at h
    exact h
  · have h := hmix0 ⟨2, by decide⟩
    rw [jaxbenchMhcMix_exact, mhc_g0, sum_fin_mhcHidden] at h
    norm_num [mhcG0, mhcInitMem, Mem.read, mhcDims, Dims.hcHidden] at h
    exact h
  -- mixes token 1
  · have h := hmix1 ⟨0, by decide⟩
    rw [jaxbenchMhcMix_exact, mhc_g1, sum_fin_mhcHidden] at h
    norm_num [mhcG1, mhcInitMem, Mem.read, mhcDims] at h
    exact h
  · have h := hmix1 ⟨1, by decide⟩
    rw [jaxbenchMhcMix_exact, mhc_g1, sum_fin_mhcHidden] at h
    norm_num [mhcG1, mhcInitMem, Mem.read, mhcDims, Dims.hcHidden] at h
    exact h
  · have h := hmix1 ⟨2, by decide⟩
    rw [jaxbenchMhcMix_exact, mhc_g1, sum_fin_mhcHidden] at h
    norm_num [mhcG1, mhcInitMem, Mem.read, mhcDims, Dims.hcHidden] at h
    exact h
  -- sqrsum tokens 0 and 1
  · rw [jaxbenchMhcSqrsum_exact, mhc_g0, sum_fin_mhcHidden] at hsqr0
    norm_num [mhcG0] at hsqr0
    exact hsqr0
  · rw [jaxbenchMhcSqrsum_exact, mhc_g1, sum_fin_mhcHidden] at hsqr1
    norm_num [mhcG1] at hsqr1
    exact hsqr1
  -- layer2d token 0
  · have h := hlay0 ⟨0, by decide⟩
    rw [jaxbenchMhcLayer_exact] at h
    simp only [mhc_g0, sum_fin_mhcMult, sum_fin_mhcHidden] at h
    norm_num [mhcG0, mhcInitMem, Mem.read, mhcDims, Dims.hcHidden, sqrt_nine,
      mhc_exp_neg_log3] at h
    exact h
  · have h := hlay0 ⟨1, by decide⟩
    rw [jaxbenchMhcLayer_exact] at h
    simp only [mhc_g0, sum_fin_mhcMult, sum_fin_mhcHidden] at h
    norm_num [mhcG0, mhcInitMem, Mem.read, mhcDims, Dims.hcHidden, sqrt_nine,
      mhc_exp_neg_log3] at h
    exact h
  -- layer2d token 1
  · have h := hlay1 ⟨0, by decide⟩
    rw [jaxbenchMhcLayer_exact] at h
    simp only [mhc_g1, sum_fin_mhcMult, sum_fin_mhcHidden] at h
    norm_num [mhcG1, mhcInitMem, Mem.read, mhcDims, Dims.hcHidden, sqrt_four,
      mhc_exp_neg_log3, mhc_exp_log3] at h
    exact h
  · have h := hlay1 ⟨1, by decide⟩
    rw [jaxbenchMhcLayer_exact] at h
    simp only [mhc_g1, sum_fin_mhcMult, sum_fin_mhcHidden] at h
    norm_num [mhcG1, mhcInitMem, Mem.read, mhcDims, Dims.hcHidden, sqrt_four,
      mhc_exp_neg_log3, mhc_exp_log3] at h
    exact h

end JaxbenchMhc

/-! ### 11. `JaxbenchGmm` -/

section JaxbenchGmm

open Examples.JaxbenchGmm

/-- Group-offset table for `jaxbenchGmm_endToEnd`: total 4 groups with `groupOffset = 1`,
`gCur = 3` (active shard `[1, 4)`). Group 1 owns row `0`, group 2 is empty (`[1, 1)`), group 3 owns
rows `1` and `2`, and row `3` belongs to no active group. -/
private def gmmGo : ℕ → ℕ := fun i => [0, 0, 1, 1, 3].getD i 3

/-- Group ids for the `V = 3` active visits: group 1 on M tile 0, then group 3 on M tiles 0 and 1. -/
private def gmmGid : ℕ → ℕ := fun v => [1, 3, 3].getD v 3

/-- M tile ids for the `V = 3` active visits: M tile 0 is visited twice consecutively (by groups 1
and 3), then M tile 1 once (by group 3). -/
private def gmmMt : ℕ → ℕ := fun v => [0, 0, 1].getD v 1

/-- Dimensions for `jaxbenchGmm_endToEnd`: non-divisible `N = 3` with `tn = 2` (`tilesN = 2`,
exercising the overrunning edge N tile), `gCur = 3`, `tilesM = 2`, `tm = 2`, `V = 3`, `tilesK = 2`,
`tk = 2`. -/
private def gmmDims : Dims where
  gCur := 3
  tilesN := 2
  tilesM := 2
  V := 3
  tilesK := 2
  N := 3
  tm := 2
  tk := 2
  tn := 2

/-- Distinct buffer ids for all 7 arguments/output of `JaxbenchGmm`. -/
private def gmmBufs : Bufs where
  goBuf := 0
  gidBuf := 1
  mtBuf := 2
  groupOffsetBuf := 3
  lhsBuf := 4
  rhsBuf := 5
  outBuf := 6

/-- Concrete asymmetric initial memory for `jaxbenchGmm_endToEnd`:
- scalar-prefetch buffers `0..3` hold `gmmGo`, `gmmGid`, `gmmMt`, and `groupOffset = 1`;
- `lhs [4, 4]` (`4`): row 0 `[1, 2, -1, 3]`, row 1 `[2, -1, 4, 1]`, row 2 `[-2, 3, 0, 5]`;
- `rhs [3, 4, 3]` (`5`): slice 0 (group 1) `[[2, -1, 3], [1, 4, -2], [3, 0, 1], [-1, 2, 5]]`,
  slice 1 (empty group 2) zeros, slice 2 (group 3) `[[1, 3, -2], [4, -1, 2], [-2, 5, 1],
  [3, 2, -4]]`. -/
private def gmmInitMem : Mem
  | 0, i => (gmmGo i : ℝ)
  | 1, v => (gmmGid v : ℝ)
  | 2, v => (gmmMt v : ℝ)
  | 3, 0 => 1
  -- lhs [4, 4]
  | 4, 0 => 1
  | 4, 1 => 2
  | 4, 2 => -1
  | 4, 3 => 3
  | 4, 4 => 2
  | 4, 5 => -1
  | 4, 6 => 4
  | 4, 7 => 1
  | 4, 8 => -2
  | 4, 9 => 3
  | 4, 10 => 0
  | 4, 11 => 5
  -- rhs slice 0 (group 1 = 0 + groupOffset), [4, 3]
  | 5, 0 => 2
  | 5, 1 => -1
  | 5, 2 => 3
  | 5, 3 => 1
  | 5, 4 => 4
  | 5, 5 => -2
  | 5, 6 => 3
  | 5, 7 => 0
  | 5, 8 => 1
  | 5, 9 => -1
  | 5, 10 => 2
  | 5, 11 => 5
  -- rhs slice 2 (group 3 = 2 + groupOffset), [4, 3]
  | 5, 24 => 1
  | 5, 25 => 3
  | 5, 26 => -2
  | 5, 27 => 4
  | 5, 28 => -1
  | 5, 29 => 2
  | 5, 30 => -2
  | 5, 31 => 5
  | 5, 32 => 1
  | 5, 33 => 3
  | 5, 34 => 2
  | 5, 35 => -4
  | _, _ => 0

/-- End-to-end `JaxbenchGmm` with non-divisible `N = 3`, `tn = 2` (`tilesN = 2`), non-zero
`groupOffset = 1`, an empty active group (group 2), groups 1 and 3 sharing M tile 0, and 2 K tiles
under `GmmOps.exact`: row 0 (group 1) is `[-2, 13, 13]`, row 1 (group 3, same M tile) is
`[-7, 29, -6]`, and row 2 (group 3, M tile 1) is `[25, 1, -10]`. -/
theorem jaxbenchGmm_endToEnd (junk : ℕ → ℝ) :
    ∃ m', pallasCall (gridSpec gmmDims gmmBufs) (body GmmOps.exact gmmDims) junk gmmInitMem =
        some m' ∧
      m'.read 6 0 = -2 ∧ m'.read 6 1 = 13 ∧ m'.read 6 2 = 13 ∧
      m'.read 6 3 = -7 ∧ m'.read 6 4 = 29 ∧ m'.read 6 5 = -6 ∧
      m'.read 6 6 = 25 ∧ m'.read 6 7 = 1 ∧ m'.read 6 8 = -10 := by
  have hsched : ValidSchedule gmmGo gmmGid gmmMt 1 3 2 2 3 := by
    refine
      { v_pos := by decide
        go_mono := fun j hj i hi hij => by
          interval_cases j <;> interval_cases i <;> decide
        gid_ge := fun v hv => by interval_cases v <;> decide
        gid_lt := fun v hv => by interval_cases v <;> decide
        mt_lt := fun v hv => by interval_cases v <;> decide
        mt_mono := fun v hv u huv => by
          interval_cases v <;> interval_cases u <;> decide
        covered := fun g hglo hghi r hlo hhi => by
          interval_cases g
          · change 0 ≤ r at hlo
            change r < 1 at hhi
            interval_cases r
            exact ⟨0, by decide, rfl, rfl⟩
          · change 1 ≤ r at hlo
            change r < 1 at hhi
            omega
          · change 1 ≤ r at hlo
            change r < 3 at hhi
            interval_cases r
            · exact ⟨1, by decide, rfl, rfl⟩
            · exact ⟨2, by decide, rfl, rfl⟩ }
  have hreq : Requires gmmDims gmmBufs gmmGo gmmGid gmmMt 1 gmmInitMem := by
    refine
      { sched := hsched
        n_pos := by decide
        n_le := by decide
        tilesN_tight := by decide
        tilesK_pos := by decide
        tm_pos := by decide
        tk_pos := by decide
        tn_pos := by decide
        read_go := fun i hlo hhi => by
          dsimp only [gmmDims, gmmBufs] at hlo hhi ⊢
          refine (decodeInt32_eq_some_iff _ _).mpr ⟨by simp [gmmInitMem, Mem.read], ?_⟩
          interval_cases i <;> decide
        read_gid := fun v hv => by
          dsimp only [gmmDims, gmmBufs] at hv ⊢
          refine (decodeInt32_eq_some_iff _ _).mpr ⟨by simp [gmmInitMem, Mem.read], ?_⟩
          interval_cases v <;> decide
        read_mt := fun v hv => by
          dsimp only [gmmDims, gmmBufs] at hv ⊢
          refine (decodeInt32_eq_some_iff _ _).mpr ⟨by simp [gmmInitMem, Mem.read], ?_⟩
          interval_cases v <;> decide
        read_groupOffset := (decodeInt32_eq_some_iff _ _).mpr
          ⟨by norm_num [gmmInitMem, Mem.read, gmmBufs], by decide⟩
        out_ne := by decide }
  obtain ⟨m', hcall, hval, -⟩ := jaxbenchGmm_correct GmmOps.exact hreq junk
  refine ⟨m', hcall, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · have h := hval 1 (by decide) (by decide) 0 (by decide) (by decide) 0 (by decide)
    rw [jaxbenchGmmElem_exact, show gmmDims.tilesK * gmmDims.tk = 4 from rfl] at h
    simp only [Finset.sum_range_succ, Finset.sum_range_zero] at h
    norm_num [gmmInitMem, Mem.read, gmmDims, gmmBufs] at h
    exact h
  · have h := hval 1 (by decide) (by decide) 0 (by decide) (by decide) 1 (by decide)
    rw [jaxbenchGmmElem_exact, show gmmDims.tilesK * gmmDims.tk = 4 from rfl] at h
    simp only [Finset.sum_range_succ, Finset.sum_range_zero] at h
    norm_num [gmmInitMem, Mem.read, gmmDims, gmmBufs] at h
    exact h
  · have h := hval 1 (by decide) (by decide) 0 (by decide) (by decide) 2 (by decide)
    rw [jaxbenchGmmElem_exact, show gmmDims.tilesK * gmmDims.tk = 4 from rfl] at h
    simp only [Finset.sum_range_succ, Finset.sum_range_zero] at h
    norm_num [gmmInitMem, Mem.read, gmmDims, gmmBufs] at h
    exact h
  · have h := hval 3 (by decide) (by decide) 1 (by decide) (by decide) 0 (by decide)
    rw [jaxbenchGmmElem_exact, show gmmDims.tilesK * gmmDims.tk = 4 from rfl] at h
    simp only [Finset.sum_range_succ, Finset.sum_range_zero] at h
    norm_num [gmmInitMem, Mem.read, gmmDims, gmmBufs] at h
    exact h
  · have h := hval 3 (by decide) (by decide) 1 (by decide) (by decide) 1 (by decide)
    rw [jaxbenchGmmElem_exact, show gmmDims.tilesK * gmmDims.tk = 4 from rfl] at h
    simp only [Finset.sum_range_succ, Finset.sum_range_zero] at h
    norm_num [gmmInitMem, Mem.read, gmmDims, gmmBufs] at h
    exact h
  · have h := hval 3 (by decide) (by decide) 1 (by decide) (by decide) 2 (by decide)
    rw [jaxbenchGmmElem_exact, show gmmDims.tilesK * gmmDims.tk = 4 from rfl] at h
    simp only [Finset.sum_range_succ, Finset.sum_range_zero] at h
    norm_num [gmmInitMem, Mem.read, gmmDims, gmmBufs] at h
    exact h
  · have h := hval 3 (by decide) (by decide) 2 (by decide) (by decide) 0 (by decide)
    rw [jaxbenchGmmElem_exact, show gmmDims.tilesK * gmmDims.tk = 4 from rfl] at h
    simp only [Finset.sum_range_succ, Finset.sum_range_zero] at h
    norm_num [gmmInitMem, Mem.read, gmmDims, gmmBufs] at h
    exact h
  · have h := hval 3 (by decide) (by decide) 2 (by decide) (by decide) 1 (by decide)
    rw [jaxbenchGmmElem_exact, show gmmDims.tilesK * gmmDims.tk = 4 from rfl] at h
    simp only [Finset.sum_range_succ, Finset.sum_range_zero] at h
    norm_num [gmmInitMem, Mem.read, gmmDims, gmmBufs] at h
    exact h
  · have h := hval 3 (by decide) (by decide) 2 (by decide) (by decide) 2 (by decide)
    rw [jaxbenchGmmElem_exact, show gmmDims.tilesK * gmmDims.tk = 4 from rfl] at h
    simp only [Finset.sum_range_succ, Finset.sum_range_zero] at h
    norm_num [gmmInitMem, Mem.read, gmmDims, gmmBufs] at h
    exact h

end JaxbenchGmm

end

end TpuKernelLean.Tests.EndToEnd
