import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Tactic

/-!
# Merging two to eight particles into one (design 5.5)

`n` particles of one material and one size level, with small cell width `smallWidth`, are replaced by one particle
of width `2 * smallWidth`. Positions, velocities and fitted velocity changes are the data of the particles; the
formulas below are the ones of `ComputeMergedParticle` in `src/fluidity/particles/split_and_merge_math.h`, with the
single quadratic spread `spread(width) = width^2 / 4` for every axis and every velocity component.

* `merge_preserves_moments_and_bounds_energy`: the merged particle keeps mass, momentum and the second moment
  `mass * (position_j * velocity_a + spread * change_aj)` (whose antisymmetric part is the angular momentum including
  the fitted part). When the gap is positive, it has no more energy than the children together.
* `merge_preserves_volume_inventories`: the merged rest volume, volume ratio and ingredient fractions keep the rest
  volume, the current volume and each ingredient volume.

The proof is over exact real numbers. It does not cover floating-point rounding: the merge test of the code
(`gap > kMergeGapFloor`) covers that, with the unit tests. The proof uses absolute positions and velocities where the
code works relative to the first particle, which gives the same result in exact arithmetic.
-/

open scoped BigOperators

noncomputable section

namespace Fluidity

/-- A vector of three real numbers: a position or a velocity. -/
abbrev Vec3 := Fin 3 → ℝ

/-- A 3x3 matrix, entry `[a][j]`: velocity component `a`, position axis `j`. -/
abbrev Mat3 := Fin 3 → Fin 3 → ℝ

/-- The spread of a particle of cell width `width`: the mean squared distance its weights reach. -/
def spread (width : ℝ) : ℝ := width ^ 2 / 4

/-- The mass-weighted mean of one value per particle, taken for one axis `j`: a position or a velocity. -/
def mergeMean {n : ℕ} (mass : Fin n → ℝ) (value : Fin n → Vec3) (j : Fin 3) : ℝ :=
  (∑ i, mass i * value i j) / ∑ i, mass i

/-- The matrix `S` of the design: `sum w_c r_c r_c^T / h^2`, with `r_c` the offset of a particle from the mean
position and `w_c` its mass fraction. No unit. -/
def positionSpreadMatrix {n : ℕ} (smallWidth : ℝ) (mass : Fin n → ℝ) (position : Fin n → Vec3) :
    Mat3 :=
  fun a b =>
    (∑ i, mass i / (∑ k, mass k) *
      ((position i a - mergeMean mass position a) * (position i b - mergeMean mass position b))) /
      smallWidth ^ 2

/-- The largest-line-sum bound of a matrix on axis `a`: `S_aa + sum over b != a of |S_ab|`. -/
def lineSum (matrix : Mat3) (a : Fin 3) : ℝ :=
  matrix a a + ∑ b ∈ Finset.univ.erase a, |matrix a b|

/-- The gap of a merge: `(spread(2h) - spread(h)) / h^2` minus the largest line sum over the three axes. -/
def mergeGap {n : ℕ} (smallWidth : ℝ) (mass : Fin n → ℝ) (position : Fin n → Vec3) : ℝ :=
  (spread (2 * smallWidth) - spread smallWidth) / smallWidth ^ 2 -
    Finset.univ.sup' Finset.univ_nonempty (lineSum (positionSpreadMatrix smallWidth mass position))

/-- The fitted velocity change of the merged particle:
`sum m_c (v_c - mean_v) r_c^T / (M spread(2h)) + spread(h) / spread(2h) * sum w_c C_c`. -/
def mergeFittedChange {n : ℕ} (smallWidth : ℝ) (mass : Fin n → ℝ) (position velocity : Fin n → Vec3)
    (change : Fin n → Mat3) : Mat3 :=
  fun a j =>
    (∑ i, mass i * ((velocity i a - mergeMean mass velocity a) *
        (position i j - mergeMean mass position j))) /
        ((∑ i, mass i) * spread (2 * smallWidth)) +
      spread smallWidth / spread (2 * smallWidth) * ∑ i, mass i / (∑ k, mass k) * change i a j

/-- The energy of one particle: `m / 2 (|v|^2 + spread(width) * sum of the squares of the entries of C)`. -/
def particleEnergy (mass : ℝ) (velocity : Vec3) (change : Mat3) (width : ℝ) : ℝ :=
  mass / 2 * (∑ a, velocity a ^ 2 + spread width * ∑ a, ∑ j, change a j ^ 2)

/-- The second moment of one particle, entry `[a][j]`: `m (x_j v_a + spread(width) C_aj)`. -/
def particleMoment (mass : ℝ) (position velocity : Vec3) (change : Mat3) (width : ℝ) (a j : Fin 3) : ℝ :=
  mass * (position j * velocity a + spread width * change a j)

/-! ### Sums that vanish around a mean -/

private theorem mean_moment {n : ℕ} (mass : Fin n → ℝ) (value : Fin n → Vec3)
    (massSumPositive : 0 < ∑ i, mass i) (j : Fin 3) :
    (∑ i, mass i) * mergeMean mass value j = ∑ i, mass i * value i j := by
  unfold mergeMean
  field_simp [massSumPositive.ne']

private theorem centered_sum {n : ℕ} (mass : Fin n → ℝ) (value : Fin n → Vec3)
    (massSumPositive : 0 < ∑ i, mass i) (j : Fin 3) :
    ∑ i, mass i * (value i j - mergeMean mass value j) = 0 := by
  simp_rw [mul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul, mean_moment mass value massSumPositive]
  simp

private theorem velocity_square {n : ℕ} (mass : Fin n → ℝ) (velocity : Fin n → Vec3)
    (massSumPositive : 0 < ∑ i, mass i) (a : Fin 3) :
    ∑ i, mass i * velocity i a ^ 2 =
      (∑ i, mass i) * mergeMean mass velocity a ^ 2 +
        ∑ i, mass i * (velocity i a - mergeMean mass velocity a) ^ 2 := by
  set center := mergeMean mass velocity a with hcenter
  have expand (i : Fin n) : mass i * velocity i a ^ 2 =
      mass i * center ^ 2 + (2 * center * (mass i * (velocity i a - center)) +
        mass i * (velocity i a - center) ^ 2) := by ring
  simp_rw [expand, Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.sum_mul]
  rw [hcenter, centered_sum mass velocity massSumPositive a]
  ring

/-! ### The line-sum bound gives a bound on the quadratic form of the spread -/

private theorem quadratic_form_le {matrix : Mat3} (symmetric : ∀ a b, matrix a b = matrix b a)
    (bound : ℝ) (lineBound : ∀ a, ∑ b, |matrix a b| ≤ bound) (direction : Vec3) :
    ∑ a, ∑ b, matrix a b * direction a * direction b ≤ bound * ∑ a, direction a ^ 2 := by
  have entry (a b : Fin 3) : matrix a b * direction a * direction b ≤
      |matrix a b| * (direction a ^ 2 / 2) + |matrix b a| * (direction b ^ 2 / 2) := by
    rw [← symmetric a b]
    rcases le_total 0 (matrix a b) with sign | sign
    · rw [abs_of_nonneg sign]
      nlinarith [mul_nonneg sign (sq_nonneg (direction a - direction b))]
    · rw [abs_of_nonpos sign]
      nlinarith [mul_nonneg (neg_nonneg.2 sign) (sq_nonneg (direction a + direction b))]
  have summed := Finset.sum_le_sum (s := Finset.univ) fun a _ =>
    Finset.sum_le_sum (s := Finset.univ) fun b _ => entry a b
  have second : ∑ a, ∑ b, |matrix b a| * (direction b ^ 2 / 2) =
      ∑ a, ∑ b, |matrix a b| * (direction a ^ 2 / 2) := Finset.sum_comm
  have first : ∑ a, ∑ b, |matrix a b| * (direction a ^ 2 / 2) =
      ∑ a, (∑ b, |matrix a b|) * (direction a ^ 2 / 2) :=
    Finset.sum_congr rfl fun a _ => by rw [Finset.sum_mul]
  have bounded : ∑ a, (∑ b, |matrix a b|) * (direction a ^ 2 / 2) ≤
      ∑ a, bound * (direction a ^ 2 / 2) :=
    Finset.sum_le_sum fun a _ => mul_le_mul_of_nonneg_right (lineBound a) (by positivity)
  have final : ∑ a, bound * (direction a ^ 2 / 2) = bound / 2 * ∑ a, direction a ^ 2 := by
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl fun a _ => by ring
  simp only [Finset.sum_add_distrib] at summed
  rw [second, first] at summed
  linarith

/-- The mass-weighted offsets from the mean position, projected on one direction, have a mean square bounded by
the spread that the merged particle has beyond the children's own, when the gap is positive. -/
private theorem offset_projection_bound {n : ℕ} (smallWidth : ℝ) (widthPositive : 0 < smallWidth)
    (mass : Fin n → ℝ) (massPositive : ∀ i, 0 < mass i) (massSumPositive : 0 < ∑ i, mass i)
    (position : Fin n → Vec3) (gapPositive : 0 < mergeGap smallWidth mass position) (direction : Vec3) :
    ∑ i, mass i * (∑ j, (position i j - mergeMean mass position j) * direction j) ^ 2 ≤
      (∑ i, mass i) * (spread (2 * smallWidth) - spread smallWidth) * ∑ j, direction j ^ 2 := by
  have widthSquaredPositive : 0 < smallWidth ^ 2 := by positivity
  have symmetric (a b : Fin 3) : positionSpreadMatrix smallWidth mass position a b =
      positionSpreadMatrix smallWidth mass position b a := by
    simp only [positionSpreadMatrix]
    congr 1
    exact Finset.sum_congr rfl fun i _ => by ring
  have diagonalNonnegative (a : Fin 3) : 0 ≤ positionSpreadMatrix smallWidth mass position a a := by
    simp only [positionSpreadMatrix]
    apply div_nonneg _ widthSquaredPositive.le
    exact Finset.sum_nonneg fun i _ =>
      mul_nonneg (div_nonneg (massPositive i).le massSumPositive.le) (mul_self_nonneg _)
  have lineBound (a : Fin 3) : ∑ b, |positionSpreadMatrix smallWidth mass position a b| ≤
      (spread (2 * smallWidth) - spread smallWidth) / smallWidth ^ 2 := by
    have split := Finset.add_sum_erase Finset.univ
      (fun b => |positionSpreadMatrix smallWidth mass position a b|) (Finset.mem_univ a)
    have lineLe : lineSum (positionSpreadMatrix smallWidth mass position) a ≤
        (spread (2 * smallWidth) - spread smallWidth) / smallWidth ^ 2 := by
      have le := Finset.le_sup' (lineSum (positionSpreadMatrix smallWidth mass position)) (Finset.mem_univ a)
      unfold mergeGap at gapPositive
      linarith
    unfold lineSum at lineLe
    rw [← split, abs_of_nonneg (diagonalNonnegative a)]
    exact lineLe
  have form := quadratic_form_le symmetric _ lineBound direction
  have entryEq (a b : Fin 3) : (∑ i, mass i) * smallWidth ^ 2 * positionSpreadMatrix smallWidth mass position a b =
      ∑ i, mass i * ((position i a - mergeMean mass position a) * (position i b - mergeMean mass position b)) := by
    simp only [positionSpreadMatrix]
    calc (∑ i, mass i) * smallWidth ^ 2 * ((∑ i, mass i / (∑ k, mass k) *
          ((position i a - mergeMean mass position a) * (position i b - mergeMean mass position b))) /
          smallWidth ^ 2) =
        (∑ i, mass i) * ∑ i, mass i / (∑ k, mass k) *
          ((position i a - mergeMean mass position a) * (position i b - mergeMean mass position b)) := by
          field_simp
      _ = _ := by
        rw [Finset.mul_sum]
        exact Finset.sum_congr rfl fun i _ => by field_simp
  have expand : ∑ i, mass i * (∑ j, (position i j - mergeMean mass position j) * direction j) ^ 2 =
      ∑ a, ∑ b, (∑ i, mass i * ((position i a - mergeMean mass position a) *
        (position i b - mergeMean mass position b))) * direction a * direction b := by
    calc _ = ∑ i, ∑ a, ∑ b, mass i * ((position i a - mergeMean mass position a) *
          (position i b - mergeMean mass position b)) * direction a * direction b := by
          refine Finset.sum_congr rfl fun i _ => ?_
          rw [sq, Finset.sum_mul_sum, Finset.mul_sum]
          refine Finset.sum_congr rfl fun a _ => ?_
          rw [Finset.mul_sum]
          exact Finset.sum_congr rfl fun b _ => by ring
      _ = ∑ a, ∑ i, ∑ b, mass i * ((position i a - mergeMean mass position a) *
          (position i b - mergeMean mass position b)) * direction a * direction b := Finset.sum_comm
      _ = ∑ a, ∑ b, ∑ i, mass i * ((position i a - mergeMean mass position a) *
          (position i b - mergeMean mass position b)) * direction a * direction b :=
        Finset.sum_congr rfl fun a _ => Finset.sum_comm
      _ = _ := Finset.sum_congr rfl fun a _ => Finset.sum_congr rfl fun b _ => by
        rw [Finset.sum_mul, Finset.sum_mul]
  rw [expand]
  have roomEq : (spread (2 * smallWidth) - spread smallWidth) / smallWidth ^ 2 * smallWidth ^ 2 =
      spread (2 * smallWidth) - spread smallWidth := by
    field_simp
  have scaled := mul_le_mul_of_nonneg_left form (by positivity : 0 ≤ (∑ i, mass i) * smallWidth ^ 2)
  calc _ = ∑ a, ∑ b, ((∑ i, mass i) * smallWidth ^ 2 * positionSpreadMatrix smallWidth mass position a b) *
        direction a * direction b :=
        Finset.sum_congr rfl fun a _ => Finset.sum_congr rfl fun b _ => by rw [entryEq]
    _ = (∑ i, mass i) * smallWidth ^ 2 * ∑ a, ∑ b, positionSpreadMatrix smallWidth mass position a b *
        direction a * direction b := by
        rw [Finset.mul_sum]
        refine Finset.sum_congr rfl fun a _ => ?_
        rw [Finset.mul_sum]
        refine Finset.sum_congr rfl fun b _ => ?_
        ring
    _ ≤ (∑ i, mass i) * smallWidth ^ 2 *
        ((spread (2 * smallWidth) - spread smallWidth) / smallWidth ^ 2 * ∑ a, direction a ^ 2) := scaled
    _ = (∑ i, mass i) * ((spread (2 * smallWidth) - spread smallWidth) / smallWidth ^ 2 * smallWidth ^ 2) *
        ∑ a, direction a ^ 2 := by ring
    _ = _ := by rw [roomEq]

/-- The fitted velocity change of the merged particle, entry `[a][j]`, times `M * spread(2h)`. -/
private theorem fitted_change_balance {n : ℕ} (smallWidth : ℝ) (widthPositive : 0 < smallWidth)
    (mass : Fin n → ℝ) (massSumPositive : 0 < ∑ i, mass i) (position velocity : Fin n → Vec3)
    (change : Fin n → Mat3) (a j : Fin 3) :
    (∑ i, mass i) * spread (2 * smallWidth) * mergeFittedChange smallWidth mass position velocity change a j =
      ∑ i, mass i * ((velocity i a - mergeMean mass velocity a) * (position i j - mergeMean mass position j) +
        spread smallWidth * change i a j) := by
  have spreadPositive : 0 < spread (2 * smallWidth) := by unfold spread; positivity
  have weighted : (∑ i, mass i) * ∑ i, mass i / (∑ k, mass k) * change i a j = ∑ i, mass i * change i a j := by
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl fun i _ => by field_simp
  simp only [mergeFittedChange]
  calc (∑ i, mass i) * spread (2 * smallWidth) *
        ((∑ i, mass i * ((velocity i a - mergeMean mass velocity a) *
          (position i j - mergeMean mass position j))) / ((∑ i, mass i) * spread (2 * smallWidth)) +
        spread smallWidth / spread (2 * smallWidth) * ∑ i, mass i / (∑ k, mass k) * change i a j) =
      (∑ i, mass i * ((velocity i a - mergeMean mass velocity a) * (position i j - mergeMean mass position j))) +
        spread smallWidth * ((∑ i, mass i) * ∑ i, mass i / (∑ k, mass k) * change i a j) := by
        field_simp
    _ = _ := by
        rw [weighted, Finset.mul_sum, ← Finset.sum_add_distrib]
        exact Finset.sum_congr rfl fun i _ => by ring

/-- One velocity component: the merged particle's fitted energy is at most the children's centered kinetic energy
plus their fitted energy, when the gap is positive. -/
private theorem component_energy_bound {n : ℕ} (smallWidth : ℝ) (widthPositive : 0 < smallWidth)
    (mass : Fin n → ℝ) (massPositive : ∀ i, 0 < mass i) (massSumPositive : 0 < ∑ i, mass i)
    (position velocity : Fin n → Vec3) (change : Fin n → Mat3)
    (gapPositive : 0 < mergeGap smallWidth mass position) (a : Fin 3) :
    (∑ i, mass i) * spread (2 * smallWidth) *
        ∑ j, mergeFittedChange smallWidth mass position velocity change a j ^ 2 ≤
      ∑ i, mass i * (velocity i a - mergeMean mass velocity a) ^ 2 +
        spread smallWidth * ∑ i, mass i * ∑ j, change i a j ^ 2 := by
  have spreadPositive : 0 < spread smallWidth := by unfold spread; positivity
  have balance := fitted_change_balance smallWidth widthPositive mass massSumPositive position velocity change a
  set merged := fun j => mergeFittedChange smallWidth mass position velocity change a j with hmerged
  have projection := offset_projection_bound smallWidth widthPositive mass massPositive massSumPositive position
    gapPositive merged
  set total := ∑ i, mass i with htotal
  set wide := spread (2 * smallWidth) with hwide
  set narrow := spread smallWidth with hnarrow
  set centeredVelocity := fun i => velocity i a - mergeMean mass velocity a with hcentered
  set offset := fun i j => position i j - mergeMean mass position j with hoffset
  have linked : total * wide * ∑ j, merged j ^ 2 =
      ∑ i, mass i * (centeredVelocity i * ∑ j, offset i j * merged j +
        narrow * ∑ j, change i a j * merged j) := by
    calc total * wide * ∑ j, merged j ^ 2 = ∑ j, merged j * (total * wide * merged j) := by
          rw [Finset.mul_sum]
          exact Finset.sum_congr rfl fun j _ => by ring
      _ = ∑ j, ∑ i, mass i * (centeredVelocity i * (offset i j * merged j) +
            narrow * (change i a j * merged j)) := by
          refine Finset.sum_congr rfl fun j _ => ?_
          rw [balance j, Finset.mul_sum]
          exact Finset.sum_congr rfl fun i _ => by simp only [hcentered, hoffset]; ring
      _ = ∑ i, ∑ j, mass i * (centeredVelocity i * (offset i j * merged j) +
            narrow * (change i a j * merged j)) := Finset.sum_comm
      _ = _ := by
          refine Finset.sum_congr rfl fun i _ => ?_
          rw [← Finset.mul_sum]
          congr 1
          rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum]
  have child (i : Fin n) : ∑ j, change i a j * merged j ≤
      (∑ j, change i a j ^ 2 + ∑ j, merged j ^ 2) / 2 := by
    rw [le_div_iff₀ (by norm_num), ← Finset.sum_add_distrib, Finset.sum_mul]
    exact Finset.sum_le_sum fun j _ => by nlinarith [sq_nonneg (change i a j - merged j)]
  have term (i : Fin n) : mass i * (2 * (centeredVelocity i * ∑ j, offset i j * merged j +
        narrow * ∑ j, change i a j * merged j)) ≤
      mass i * (centeredVelocity i ^ 2 + (∑ j, offset i j * merged j) ^ 2 +
        narrow * ∑ j, change i a j ^ 2 + narrow * ∑ j, merged j ^ 2) := by
    apply mul_le_mul_of_nonneg_left _ (massPositive i).le
    nlinarith [sq_nonneg (centeredVelocity i - ∑ j, offset i j * merged j),
      mul_le_mul_of_nonneg_left (child i) spreadPositive.le]
  have summed := Finset.sum_le_sum (s := Finset.univ) fun i _ => term i
  have left : ∑ i, mass i * (2 * (centeredVelocity i * ∑ j, offset i j * merged j +
        narrow * ∑ j, change i a j * merged j)) = 2 * (total * wide * ∑ j, merged j ^ 2) := by
    rw [linked, Finset.mul_sum]
    exact Finset.sum_congr rfl fun i _ => by ring
  have right : ∑ i, mass i * (centeredVelocity i ^ 2 + (∑ j, offset i j * merged j) ^ 2 +
        narrow * ∑ j, change i a j ^ 2 + narrow * ∑ j, merged j ^ 2) =
      ∑ i, mass i * centeredVelocity i ^ 2 + ∑ i, mass i * (∑ j, offset i j * merged j) ^ 2 +
        narrow * ∑ i, mass i * ∑ j, change i a j ^ 2 + narrow * total * ∑ j, merged j ^ 2 := by
    have each (i : Fin n) : mass i * (centeredVelocity i ^ 2 + (∑ j, offset i j * merged j) ^ 2 +
        narrow * ∑ j, change i a j ^ 2 + narrow * ∑ j, merged j ^ 2) =
        mass i * centeredVelocity i ^ 2 + mass i * (∑ j, offset i j * merged j) ^ 2 +
        narrow * (mass i * ∑ j, change i a j ^ 2) + (narrow * ∑ j, merged j ^ 2) * mass i := by ring
    simp_rw [each, Finset.sum_add_distrib, ← Finset.mul_sum]
    rw [htotal]
    ring
  rw [left, right] at summed
  have projection' : ∑ i, mass i * (∑ j, offset i j * merged j) ^ 2 ≤
      total * (wide - narrow) * ∑ j, merged j ^ 2 := projection
  have final : ∑ i, mass i * centeredVelocity i ^ 2 + narrow * ∑ i, mass i * ∑ j, change i a j ^ 2 ≥
      total * wide * ∑ j, merged j ^ 2 := by
    nlinarith [summed, projection']
  exact final

private theorem merge_mean_moment {n : ℕ} (mass : Fin n → ℝ) (value : Fin n → Vec3)
    (massSumPositive : 0 < ∑ i, mass i) (j : Fin 3) :
    (∑ i, mass i) * mergeMean mass value j = ∑ i, mass i * value i j :=
  mean_moment mass value massSumPositive j

/-- Design 5.5. A merge of `n` particles of positive mass keeps the mass-weighted position and velocity, keeps the
second moment `m (x_j v_a + spread C_aj)` of every entry (so the angular momentum with its fitted part), and, when the
gap is positive, the merged particle's energy is at most the children's together: the kinetic energy lost is not
negative. The only hypothesis on the positions is a positive gap. -/
theorem merge_preserves_moments_and_bounds_energy {n : ℕ} (nonempty : 0 < n) (smallWidth : ℝ)
    (widthPositive : 0 < smallWidth) (mass : Fin n → ℝ) (massPositive : ∀ i, 0 < mass i)
    (position velocity : Fin n → Vec3) (change : Fin n → Mat3)
    (gapPositive : 0 < mergeGap smallWidth mass position) :
    let totalMass := ∑ i, mass i
    let center := mergeMean mass position
    let meanVelocity := mergeMean mass velocity
    let mergedChange := mergeFittedChange smallWidth mass position velocity change
    (∀ j, totalMass * center j = ∑ i, mass i * position i j) ∧
    (∀ a, totalMass * meanVelocity a = ∑ i, mass i * velocity i a) ∧
    (∀ a j, particleMoment totalMass center meanVelocity mergedChange (2 * smallWidth) a j =
      ∑ i, particleMoment (mass i) (position i) (velocity i) (change i) smallWidth a j) ∧
    particleEnergy totalMass meanVelocity mergedChange (2 * smallWidth) ≤
      ∑ i, particleEnergy (mass i) (velocity i) (change i) smallWidth := by
  dsimp only
  have : NeZero n := ⟨nonempty.ne'⟩
  have positive : 0 < ∑ i, mass i := Finset.sum_pos (fun i _ => massPositive i) Finset.univ_nonempty
  refine ⟨merge_mean_moment mass position positive, merge_mean_moment mass velocity positive, ?_, ?_⟩
  · intro a j
    have balance := fitted_change_balance smallWidth widthPositive mass positive position velocity change a j
    have centeredPosition := centered_sum mass position positive j
    have centeredVelocity := centered_sum mass velocity positive a
    simp only [particleMoment]
    have expand (i : Fin n) : mass i * (position i j * velocity i a + spread smallWidth * change i a j) =
        mass i * (mergeMean mass position j * mergeMean mass velocity a) +
          (mergeMean mass velocity a * (mass i * (position i j - mergeMean mass position j)) +
            mergeMean mass position j * (mass i * (velocity i a - mergeMean mass velocity a)) +
            mass i * ((velocity i a - mergeMean mass velocity a) * (position i j - mergeMean mass position j) +
              spread smallWidth * change i a j)) := by ring
    calc (∑ i, mass i) * (mergeMean mass position j * mergeMean mass velocity a +
          spread (2 * smallWidth) * mergeFittedChange smallWidth mass position velocity change a j) =
        (∑ i, mass i) * (mergeMean mass position j * mergeMean mass velocity a) +
          (∑ i, mass i) * spread (2 * smallWidth) *
            mergeFittedChange smallWidth mass position velocity change a j := by ring
      _ = _ := by
        simp_rw [expand, Finset.sum_add_distrib, ← Finset.mul_sum]
        rw [← Finset.sum_mul, centeredPosition, centeredVelocity, balance]
        ring
  · have componentSum : (∑ i, mass i) * spread (2 * smallWidth) *
          ∑ a, ∑ j, mergeFittedChange smallWidth mass position velocity change a j ^ 2 ≤
        ∑ a, (∑ i, mass i * (velocity i a - mergeMean mass velocity a) ^ 2 +
          spread smallWidth * ∑ i, mass i * ∑ j, change i a j ^ 2) := by
      rw [Finset.mul_sum]
      exact Finset.sum_le_sum fun a _ =>
        component_energy_bound smallWidth widthPositive mass massPositive positive position velocity change gapPositive a
    have swap (F : Fin n → Fin 3 → ℝ) : ∑ i, mass i * ∑ a, F i a = ∑ a, ∑ i, mass i * F i a := by
      simp_rw [Finset.mul_sum]
      exact Finset.sum_comm
    have squares : ∑ a, ∑ i, mass i * velocity i a ^ 2 =
        (∑ i, mass i) * ∑ a, mergeMean mass velocity a ^ 2 +
          ∑ a, ∑ i, mass i * (velocity i a - mergeMean mass velocity a) ^ 2 := by
      rw [Finset.mul_sum, ← Finset.sum_add_distrib]
      exact Finset.sum_congr rfl fun a _ => velocity_square mass velocity positive a
    have children : ∑ i, particleEnergy (mass i) (velocity i) (change i) smallWidth =
        (∑ a, ∑ i, mass i * velocity i a ^ 2 +
          spread smallWidth * ∑ a, ∑ i, mass i * ∑ j, change i a j ^ 2) / 2 := by
      have each (i : Fin n) : particleEnergy (mass i) (velocity i) (change i) smallWidth =
          (mass i * ∑ a, velocity i a ^ 2 +
            spread smallWidth * (mass i * ∑ a, ∑ j, change i a j ^ 2)) / 2 := by
        unfold particleEnergy
        ring
      simp_rw [each, ← Finset.sum_div, Finset.sum_add_distrib, ← Finset.mul_sum]
      rw [swap (fun i a => velocity i a ^ 2), swap (fun i a => ∑ j, change i a j ^ 2)]
    rw [children]
    unfold particleEnergy
    rw [Finset.sum_add_distrib] at componentSum
    rw [← Finset.mul_sum] at componentSum
    rw [squares]
    nlinarith [componentSum]

/-- Design 5.5. The merged rest volume, volume ratio and ingredient fractions keep the rest volume, the current
volume and the volume of each ingredient. The fractions are weighted by current volumes `ratio * rest volume`, even
when the mass fractions differ. -/
theorem merge_preserves_volume_inventories {n ingredients : ℕ}
    (restVolume volumeRatio : Fin n → ℝ) (fraction : Fin n → Fin ingredients → ℝ)
    (positiveRestVolume : 0 < ∑ i, restVolume i)
    (positiveCurrentVolume : 0 < ∑ i, volumeRatio i * restVolume i) :
    let mergedRestVolume := ∑ i, restVolume i
    let mergedCurrentVolume := ∑ i, volumeRatio i * restVolume i
    let mergedVolumeRatio := mergedCurrentVolume / mergedRestVolume
    let mergedFraction (k : Fin ingredients) :=
      (∑ i, fraction i k * (volumeRatio i * restVolume i)) / mergedCurrentVolume
    mergedVolumeRatio * mergedRestVolume = mergedCurrentVolume ∧
    (∀ k, mergedFraction k * (mergedVolumeRatio * mergedRestVolume) =
      ∑ i, fraction i k * (volumeRatio i * restVolume i)) := by
  intro mergedRestVolume mergedCurrentVolume mergedVolumeRatio mergedFraction
  have currentBalance : mergedVolumeRatio * mergedRestVolume = mergedCurrentVolume := by
    dsimp [mergedVolumeRatio]
    exact div_mul_cancel₀ mergedCurrentVolume positiveRestVolume.ne'
  refine ⟨currentBalance, ?_⟩
  intro k
  rw [currentBalance]
  dsimp [mergedFraction]
  exact div_mul_cancel₀ _ positiveCurrentVolume.ne'

end Fluidity
