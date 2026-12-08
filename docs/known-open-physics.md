# Known open physics

- A driven solid receiving volume: a driven solid pushes through the whole blocked area of a surface cell, the air side included. Test `PressureScenesOnePiece.DISABLED_DrivenSolidReceivingVolume_KnownOpen` (`tests/pressure/pressure_scenes_one_piece.test.cc`, run by the `WILL_FAIL` ctest entry `PressureScenesOnePiece.DrivenSolidReceivingVolume_KnownOpen`): a plane driven at 0.1 m/s into a bath of liquid 0.27 m deep and 0.4 m wide pushes out 0.0108 m3/s, but 0.012 m3/s leaves through the air ends.
- A curvature read from the particle field: the curvature of the liquid surface is read from the distance field that the particles give, and that field is not a distance field inside the liquid. Test `PressureScenesOnePiece.DISABLED_DropFromParticles_InsidePressureIsTwoSigmaOverRadius_KnownOpen` (`tests/pressure/pressure_scenes_one_piece.test.cc`, run by the `WILL_FAIL` ctest entry `PressureScenesOnePiece.DropFromParticles_InsidePressureIsTwoSigmaOverRadius_KnownOpen`): a static drop of radius 8 cell widths (w) in air, with 8 particles in each cell inside it and particle radius 0.5 w, must have an inside pressure of 2 sigma / R within 2 %, the design target that the drops built from the formula |x| - R meet. Measured, with the lattice of 2 x 2 x 2 particles per cell and then with each coordinate moved by up to 0.2 w (seed 20261208), where the curvature over 2 / R is 1 for the exact field:

  | | lattice | jittered |
  | --- | --- | --- |
  | liquid surface cells | 632 | 637 |
  | gradient length of their distance field, mean (smallest) | 0.27 (0.20) | 0.28 (0.047) |
  | their curvature over 2 / R, mean (farthest from 1) | 3.87 (8.49) | 4.17 (21.7) |
  | air cells beside the surface | 744 | 746 |
  | of those, passing the 0.9 guard | 0 | 0 |
  | gradient length of those, mean (largest) | 0.53 (0.70) | 0.57 (0.88) |
  | inside pressure over 2 sigma / R, mean | 3.51 | 4.07 |
  | inside pressure, worst error against 2 sigma / R | 669 % | 1,459 % |

  The cause in plain words: the particle field is the distance to the nearest particle minus its radius. The particles of a cell overlap (8 per cell, half a cell apart, radius half a cell), so deep inside the liquid that value stays between -0.5 w and -0.07 w and never reaches the -8 w of the exact field. The field is nearly flat inside and drops to 0 only near the surface, so at a liquid surface cell the gradient has length near 0.3 where a distance field has 1, and the curvature, which divides by that length, comes out 3 to 4 times too large (the jittered cloud spreads it far wider). The guard `kMinAirGradientLength` of 0.9 (`src/fluidity/pressure/surface_tension.h`) was set on an exact field, and here it rejects every air cell beside the surface, so each liquid-to-air connection falls back to the liquid cell's own curvature, which is the too large one. The pressure inside follows it. Every curvature test that builds its field from a formula, the 2 % and 0.5 % targets and the second order check among them, holds only for such a field. The owner decides how to give the second differences a field they can read, for example a field redistanced from the particles, or the curvature taken from the corner and centre values near the zero level only. This changes the field, not a constant.
