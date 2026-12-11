import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Logic.Relation
import Mathlib.Analysis.InnerProductSpace.PiL2
import Mathlib.Analysis.InnerProductSpace.Symmetric
import Mathlib.Tactic

/-!
# The pressure equations and their free values (design 5.7)

The pressure equations of a step have one unknown per equation cell. They are built from two kinds of connection:

* a weighted pair joins two cells: a connection between two equation cells, or a material face with an equation
  cell at both ends. Its weight is the flow per pressure, in m3/(Pa s), and is positive;
* a weighted single end joins one cell to something that is not an unknown: a connection to a reference end, the
  squeeze allowance of a cell, or a material face with an equation cell at one end only (the other end counts as a reference end). Its
  weight is also positive, in m3/(Pa s).

The equation of cell `i` is the sum, over the pairs, of the pair weight times the pressure difference, signed `+` at
the first cell and `-` at the second, plus the sum, over the single ends at `i`, of the end weight times the
pressure of `i`. A blob is a connected component of the graph of pairs. A blob is free when none of its cells has a
single end. The sealed gas elimination is not part of this model: the Schur test and the dense reference cover it.
The terms that join blobs through a cell pushing one free solid are not pairs or single ends either, so they are
outside the model too.

* `pressure_equations_symmetric`: the equations are symmetric: `x . action y = y . action x` for every two fields.
* `pressure_equations_positive_semidefinite`: the quadratic form of the equations never goes below zero.
* `pressure_equations_null_space_is_blob_constants`: the null space of the equations is exactly the pressures that
  are constant on each free blob and zero on every blob that has a single end.
* `pressure_equations_solvable_iff_blob_sums_vanish`: the equations have a solution exactly when the right side
  sums to zero on each free blob.

Step 16 relies on these claims for every possible grid, which tests can only try on some grids. The proof is
over exact real numbers. It has no pin theorem: a free blob is solved up to its constant and the solve fixes that constant
outside the proof.
-/

open scoped BigOperators
attribute [local instance] Classical.propDecidable

noncomputable section

namespace Fluidity

/-- The pressure equations of `cellCount` cells, `pairCount` weighted pairs and `endCount` weighted single ends.
Every weight is in m3/(Pa s). A pair may join a cell to itself, and several pairs or ends may meet at one cell. -/
structure PressureEquations (cellCount pairCount endCount : ℕ) where
  /-- The cell at the first (`+`) end of each pair. -/
  pairFirst : Fin pairCount → Fin cellCount
  /-- The cell at the second (`-`) end of each pair. -/
  pairSecond : Fin pairCount → Fin cellCount
  /-- The flow per pressure of each pair, m3/(Pa s). -/
  pairWeight : Fin pairCount → ℝ
  /-- The cell of each single end. -/
  endCell : Fin endCount → Fin cellCount
  /-- The flow per pressure of each single end, m3/(Pa s). -/
  endWeight : Fin endCount → ℝ
  pairWeight_pos : ∀ p, 0 < pairWeight p
  endWeight_pos : ∀ e, 0 < endWeight e

variable {cellCount pairCount endCount : ℕ}

/-- `+1` at the first cell of a pair, `-1` at its second cell, `0` elsewhere. -/
def PressureEquations.sign (equations : PressureEquations cellCount pairCount endCount)
    (cell : Fin cellCount) (pair : Fin pairCount) : ℝ :=
  (if cell = equations.pairFirst pair then 1 else 0) - (if cell = equations.pairSecond pair then 1 else 0)

/-- The sum of the weights of the single ends at one cell, m3/(Pa s). -/
def PressureEquations.endWeightSum (equations : PressureEquations cellCount pairCount endCount)
    (cell : Fin cellCount) : ℝ :=
  ∑ e, if equations.endCell e = cell then equations.endWeight e else 0

/-- The left side of the equation of `cell`, for the pressures `pressure`: the weighted pair differences plus the
weighted single ends, m3/s. -/
def PressureEquations.action (equations : PressureEquations cellCount pairCount endCount)
    (pressure : Fin cellCount → ℝ) (cell : Fin cellCount) : ℝ :=
  (∑ p, equations.sign cell p * equations.pairWeight p * (∑ j, equations.sign j p * pressure j)) +
    equations.endWeightSum cell * pressure cell

/-- The quadratic form `pressure^T A pressure` of the equations. -/
def PressureEquations.quadraticForm (equations : PressureEquations cellCount pairCount endCount)
    (pressure : Fin cellCount → ℝ) : ℝ :=
  ∑ i, pressure i * equations.action pressure i

/-- Two cells are in one blob: joined by a chain of pairs, in either direction. -/
def PressureEquations.SameBlob (equations : PressureEquations cellCount pairCount endCount) :
    Fin cellCount → Fin cellCount → Prop :=
  Relation.EqvGen (fun i j => ∃ p, equations.pairFirst p = i ∧ equations.pairSecond p = j)

/-- The blob of `cell` has a single end. -/
def PressureEquations.BlobHasEnd (equations : PressureEquations cellCount pairCount endCount)
    (cell : Fin cellCount) : Prop :=
  ∃ j, equations.SameBlob cell j ∧ ∃ e, equations.endCell e = j

/-- The blob of `cell` has no single end: it is free. -/
def PressureEquations.BlobIsFree (equations : PressureEquations cellCount pairCount endCount)
    (cell : Fin cellCount) : Prop :=
  ¬ equations.BlobHasEnd cell

/-- The pressures that are constant on every blob and zero on every blob that has a single end. -/
def PressureEquations.BlobConstants (equations : PressureEquations cellCount pairCount endCount)
    (pressure : Fin cellCount → ℝ) : Prop :=
  (∀ i j, equations.SameBlob i j → pressure i = pressure j) ∧
    ∀ i, equations.BlobHasEnd i → pressure i = 0

/-- The right side `rightSide` sums to zero on each free blob. -/
def PressureEquations.BlobSumsVanish (equations : PressureEquations cellCount pairCount endCount)
    (rightSide : Fin cellCount → ℝ) : Prop :=
  ∀ i, equations.BlobIsFree i → ∑ j, (if equations.SameBlob i j then rightSide j else 0) = 0

variable (equations : PressureEquations cellCount pairCount endCount)

private theorem sign_sum (pressure : Fin cellCount → ℝ) (pair : Fin pairCount) :
    (∑ i, equations.sign i pair * pressure i) =
      pressure (equations.pairFirst pair) - pressure (equations.pairSecond pair) := by
  simp [PressureEquations.sign, sub_mul, Finset.sum_sub_distrib]

private theorem endWeightSum_nonneg (cell : Fin cellCount) : 0 ≤ equations.endWeightSum cell := by
  unfold PressureEquations.endWeightSum
  refine Finset.sum_nonneg fun e _ => ?_
  split_ifs
  · exact (equations.endWeight_pos e).le
  · exact le_rfl

private theorem endWeightSum_pos_iff (cell : Fin cellCount) :
    0 < equations.endWeightSum cell ↔ ∃ e, equations.endCell e = cell := by
  constructor
  · intro positive
    by_contra none
    have none : ∀ e, equations.endCell e ≠ cell := fun e h => none ⟨e, h⟩
    have zero : equations.endWeightSum cell = 0 := by
      unfold PressureEquations.endWeightSum
      exact Finset.sum_eq_zero fun e _ => by simp [none e]
    linarith
  · rintro ⟨e, rfl⟩
    unfold PressureEquations.endWeightSum
    refine lt_of_lt_of_le (equations.endWeight_pos e) ?_
    have single : (if equations.endCell e = equations.endCell e then equations.endWeight e else 0) ≤
        ∑ f, if equations.endCell f = equations.endCell e then equations.endWeight f else 0 :=
      Finset.single_le_sum (f := fun f => if equations.endCell f = equations.endCell e
        then equations.endWeight f else 0)
        (fun f _ => by
          split_ifs
          · exact (equations.endWeight_pos f).le
          · exact le_rfl) (Finset.mem_univ e)
    simpa using single

/-- The quadratic form as a sum of squares: each pair gives its weight times the squared pressure difference, and
each cell gives its end weight sum times its squared pressure. -/
private theorem quadraticForm_eq (pressure : Fin cellCount → ℝ) :
    equations.quadraticForm pressure =
      (∑ p, equations.pairWeight p * (∑ i, equations.sign i p * pressure i) ^ 2) +
        ∑ i, equations.endWeightSum i * pressure i ^ 2 := by
  unfold PressureEquations.quadraticForm PressureEquations.action
  calc
    (∑ i, pressure i * ((∑ p, equations.sign i p * equations.pairWeight p *
          (∑ j, equations.sign j p * pressure j)) + equations.endWeightSum i * pressure i)) =
        (∑ i, ∑ p, (equations.pairWeight p * (∑ j, equations.sign j p * pressure j)) *
          (equations.sign i p * pressure i)) + ∑ i, equations.endWeightSum i * pressure i ^ 2 := by
      simp only [mul_add, Finset.sum_add_distrib]
      congr 1
      · apply Finset.sum_congr rfl
        intro i _
        rw [Finset.mul_sum]
        apply Finset.sum_congr rfl
        intro p _
        ring
      · apply Finset.sum_congr rfl
        intro i _
        ring
    _ = (∑ p, (equations.pairWeight p * (∑ j, equations.sign j p * pressure j)) *
          (∑ i, equations.sign i p * pressure i)) + ∑ i, equations.endWeightSum i * pressure i ^ 2 := by
      rw [Finset.sum_comm]
      simp only [Finset.mul_sum]
    _ = _ := by
      congr 1
      apply Finset.sum_congr rfl
      intro p _
      ring

/-- The equations are positive semidefinite: for every pressure field the quadratic form is at least zero. The
pairs and single ends of the model carry positive weights, so this holds for every grid, every mix of liquid and
blocking-material faces, and every set of reference ends and squeeze allowances. Backs design step 16. -/
theorem pressure_equations_positive_semidefinite (pressure : Fin cellCount → ℝ) :
    0 ≤ equations.quadraticForm pressure := by
  rw [quadraticForm_eq]
  exact add_nonneg
    (Finset.sum_nonneg fun p _ => mul_nonneg (equations.pairWeight_pos p).le (sq_nonneg _))
    (Finset.sum_nonneg fun i _ => mul_nonneg (endWeightSum_nonneg equations i) (sq_nonneg _))

-- A zero quadratic form forces every pair difference and every single-end cell pressure to vanish.
private theorem blobConstants_of_zero_form (pressure : Fin cellCount → ℝ)
    (zero : equations.quadraticForm pressure = 0) : equations.BlobConstants pressure := by
  rw [quadraticForm_eq] at zero
  have pairNonneg : ∀ p, 0 ≤ equations.pairWeight p * (∑ i, equations.sign i p * pressure i) ^ 2 :=
    fun p => mul_nonneg (equations.pairWeight_pos p).le (sq_nonneg _)
  have endNonneg : ∀ i, 0 ≤ equations.endWeightSum i * pressure i ^ 2 :=
    fun i => mul_nonneg (endWeightSum_nonneg equations i) (sq_nonneg _)
  have sums := (add_eq_zero_iff_of_nonneg
    (Finset.sum_nonneg fun p _ => pairNonneg p)
    (Finset.sum_nonneg fun i _ => endNonneg i)).mp zero
  have pairs : ∀ p, pressure (equations.pairFirst p) = pressure (equations.pairSecond p) := by
    intro p
    have term := (Finset.sum_eq_zero_iff_of_nonneg (fun p _ => pairNonneg p)).mp sums.1 p
      (Finset.mem_univ p)
    rw [sign_sum] at term
    exact sub_eq_zero.mp (sq_eq_zero_iff.mp
      ((mul_eq_zero.mp term).resolve_left (equations.pairWeight_pos p).ne'))
  have cells : ∀ i, (∃ e, equations.endCell e = i) → pressure i = 0 := by
    intro i hasEnd
    have term := (Finset.sum_eq_zero_iff_of_nonneg (fun i _ => endNonneg i)).mp sums.2 i
      (Finset.mem_univ i)
    exact sq_eq_zero_iff.mp ((mul_eq_zero.mp term).resolve_left
      ((endWeightSum_pos_iff equations i).mpr hasEnd).ne')
  have constant : ∀ i j, equations.SameBlob i j → pressure i = pressure j := by
    intro i j same
    induction same with
    | rel i j edge =>
      obtain ⟨p, rfl, rfl⟩ := edge
      exact pairs p
    | refl => rfl
    | symm _ _ _ ih => exact ih.symm
    | trans _ _ _ _ _ ih₁ ih₂ => exact ih₁.trans ih₂
  refine ⟨constant, ?_⟩
  rintro i ⟨j, same, hasEnd⟩
  exact (constant i j same).trans (cells j hasEnd)

/-- The null space of the equations is exactly the blob constants: a pressure field solves the equations with a
zero right side if and only if it is constant on each blob and zero on every blob that has a single end. So the
only free values are one constant for each free blob. The pin theorem is not part of this claim. Backs design
step 16. -/
theorem pressure_equations_null_space_is_blob_constants (pressure : Fin cellCount → ℝ) :
    (∀ i, equations.action pressure i = 0) ↔ equations.BlobConstants pressure := by
  constructor
  · intro nullSpace
    apply blobConstants_of_zero_form
    simp [PressureEquations.quadraticForm, nullSpace]
  · intro constant i
    have pairs : ∀ p, equations.pairWeight p * (∑ j, equations.sign j p * pressure j) = 0 := by
      intro p
      rw [sign_sum, constant.1 _ _ (Relation.EqvGen.rel _ _ ⟨p, rfl, rfl⟩)]
      ring
    have ends : equations.endWeightSum i * pressure i = 0 := by
      by_cases hasEnd : ∃ e, equations.endCell e = i
      · rw [constant.2 i ⟨i, Relation.EqvGen.refl _, hasEnd⟩, mul_zero]
      · have zero : equations.endWeightSum i = 0 := by
          refine le_antisymm (le_of_not_gt fun positive => hasEnd
            ((endWeightSum_pos_iff equations i).mp positive)) (endWeightSum_nonneg equations i)
        rw [zero, zero_mul]
    simp only [PressureEquations.action, mul_assoc, pairs, mul_zero, Finset.sum_const_zero, ends, add_zero]

private def blobSetoid : Setoid (Fin cellCount) where
  r := equations.SameBlob
  iseqv := Relation.EqvGen.is_equivalence _

-- Split a dot product by blob: a blob constant meets the right side only through the blob's sum.
private theorem blobConstants_orthogonal (rightSide pressure : Fin cellCount → ℝ)
    (vanish : equations.BlobSumsVanish rightSide) (constant : equations.BlobConstants pressure) :
    ∑ i, pressure i * rightSide i = 0 := by
  let blob := Quotient.mk (blobSetoid equations)
  let : Fintype (Quotient (blobSetoid equations)) := Fintype.ofFinite _
  rw [← Finset.sum_fiberwise Finset.univ blob (fun i => pressure i * rightSide i)]
  apply Finset.sum_eq_zero
  intro c _
  induction c using Quotient.inductionOn with
  | h i =>
    have fiber : ∀ j, blob j = blob i ↔ equations.SameBlob i j := by
      intro j
      constructor
      · intro equal
        exact Relation.EqvGen.symm _ _ (Quotient.exact equal)
      · intro same
        exact Quotient.sound (Relation.EqvGen.symm _ _ same)
    have factor : (∑ j ∈ Finset.univ with blob j = blob i, pressure j * rightSide j) =
        pressure i * (∑ j, if equations.SameBlob i j then rightSide j else 0) := by
      rw [Finset.sum_filter, Finset.mul_sum]
      apply Finset.sum_congr rfl
      intro j _
      simp only [fiber]
      by_cases same : equations.SameBlob i j
      · simp only [same, ite_true, constant.1 i j same]
      · simp [same]
    rw [factor]
    by_cases free : equations.BlobIsFree i
    · rw [vanish i free, mul_zero]
    · rw [constant.2 i (not_not.mp free), zero_mul]

-- The indicator of a free blob is a blob constant, so the equations map it to zero.
private theorem blob_indicator_null (i : Fin cellCount) (free : equations.BlobIsFree i) :
    ∀ j, equations.action (fun k => if equations.SameBlob i k then 1 else 0) j = 0 := by
  apply (pressure_equations_null_space_is_blob_constants equations _).mpr
  constructor
  · intro j k same
    have equivalent : equations.SameBlob i j ↔ equations.SameBlob i k :=
      ⟨fun h => Relation.EqvGen.trans _ _ _ h same,
        fun h => Relation.EqvGen.trans _ _ _ h (Relation.EqvGen.symm _ _ same)⟩
    simp only [equivalent]
  · intro j hasEnd
    obtain ⟨k, same, hasEndAt⟩ := hasEnd
    have unreachable : ¬ equations.SameBlob i j := by
      intro reachable
      exact free ⟨k, Relation.EqvGen.trans _ _ _ reachable same, hasEndAt⟩
    simp [unreachable]

private def actionMap : EuclideanSpace ℝ (Fin cellCount) →ₗ[ℝ] EuclideanSpace ℝ (Fin cellCount) where
  toFun x := WithLp.toLp 2 (equations.action x)
  map_add' x y := by
    ext i
    simp [PressureEquations.action, mul_add, Finset.sum_add_distrib]
    ring
  map_smul' c x := by
    ext i
    simp [PressureEquations.action, Finset.mul_sum, mul_add, mul_assoc, mul_left_comm, mul_comm]

-- The bilinear form of the equations, written with the pair and single end terms of both fields.
private theorem bilinear (x y : Fin cellCount → ℝ) :
    (∑ i, x i * equations.action y i) =
      (∑ p, equations.pairWeight p * (∑ i, equations.sign i p * x i) * (∑ j, equations.sign j p * y j)) +
      ∑ i, equations.endWeightSum i * x i * y i := by
  calc
    _ = (∑ i, ∑ p, (equations.pairWeight p * (∑ j, equations.sign j p * y j)) *
        (equations.sign i p * x i)) + ∑ i, equations.endWeightSum i * x i * y i := by
      simp only [PressureEquations.action, mul_add, Finset.sum_add_distrib]
      congr 1
      · apply Finset.sum_congr rfl
        intro i _
        rw [Finset.mul_sum]
        apply Finset.sum_congr rfl
        intro p _
        ring
      · apply Finset.sum_congr rfl
        intro i _
        ring
    _ = (∑ p, (equations.pairWeight p * (∑ j, equations.sign j p * y j)) *
        (∑ i, equations.sign i p * x i)) + ∑ i, equations.endWeightSum i * x i * y i := by
      rw [Finset.sum_comm]
      simp only [Finset.mul_sum]
    _ = _ := by
      congr 1
      apply Finset.sum_congr rfl
      intro p _
      ring

/-- The equations are symmetric: the dot product of `x` with the action on `y` equals the dot product of `y` with the
action on `x`, for every two pressure fields (units m3/s times Pa). Backs design step 16, whose solve relies on it. -/
theorem pressure_equations_symmetric (x y : Fin cellCount → ℝ) :
    ∑ i, x i * equations.action y i = ∑ i, y i * equations.action x i := by
  rw [bilinear, bilinear]
  congr 1 <;> apply Finset.sum_congr rfl <;> intro i _ <;> ring

private theorem actionMap_symmetric : (actionMap equations).IsSymmetric := by
  intro x y
  simp only [PiLp.inner_apply, RCLike.inner_apply, conj_trivial]
  change (∑ i, y i * equations.action x i) = ∑ i, equations.action y i * x i
  simp_rw [mul_comm (equations.action y _)]
  exact pressure_equations_symmetric equations y x

/-- The equations are solvable exactly when the right side sums to zero on each free blob: a pressure field with
`action pressure = rightSide` exists if and only if, for every free blob, the sum of `rightSide` over its cells is
zero. A blob with a single end is always solvable. The right side of the cell equations is in m3/s. Backs
design step 16. -/
theorem pressure_equations_solvable_iff_blob_sums_vanish (rightSide : Fin cellCount → ℝ) :
    (∃ pressure, ∀ i, equations.action pressure i = rightSide i) ↔ equations.BlobSumsVanish rightSide := by
  let map := actionMap equations
  let target : EuclideanSpace ℝ (Fin cellCount) := WithLp.toLp 2 rightSide
  have rangeNull : (LinearMap.ker map)ᗮ = LinearMap.range map := by
    rw [← (actionMap_symmetric equations).orthogonal_range]
    exact (LinearMap.range map).orthogonal_orthogonal
  have rangeIff : (∃ pressure, ∀ i, equations.action pressure i = rightSide i) ↔
      target ∈ LinearMap.range map := by
    constructor
    · rintro ⟨p, solves⟩
      refine ⟨WithLp.toLp 2 p, ?_⟩
      ext i
      exact solves i
    · rintro ⟨p, solves⟩
      refine ⟨fun i => p i, ?_⟩
      intro i
      exact congrArg (fun x : EuclideanSpace ℝ (Fin cellCount) => x i) solves
  rw [rangeIff, ← rangeNull, Submodule.mem_orthogonal]
  constructor
  · intro orthogonal i free
    let indicator : EuclideanSpace ℝ (Fin cellCount) :=
      WithLp.toLp 2 (fun j => if equations.SameBlob i j then 1 else 0)
    have inNull : indicator ∈ LinearMap.ker map := by
      apply LinearMap.mem_ker.mpr
      ext j
      exact blob_indicator_null equations i free j
    have zero := orthogonal indicator inNull
    simpa [PiLp.inner_apply, RCLike.inner_apply, indicator, target, mul_ite] using zero
  · intro vanish x inNull
    have actionZero : ∀ i, equations.action x i = 0 := by
      intro i
      exact congrArg (fun y : EuclideanSpace ℝ (Fin cellCount) => y i) (LinearMap.mem_ker.mp inNull)
    have zero := blobConstants_orthogonal equations rightSide x vanish
      ((pressure_equations_null_space_is_blob_constants equations x).mp actionZero)
    simpa [PiLp.inner_apply, RCLike.inner_apply, target, mul_comm] using zero

end Fluidity
