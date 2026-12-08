# Known open physics

- A driven solid receiving volume: a driven solid pushes through the whole blocked area of a surface cell, the air side included. Test `PressureScenesOnePiece.DISABLED_DrivenSolidReceivingVolume_KnownOpen` (`tests/pressure/pressure_scenes_one_piece.test.cc`, run by the `WILL_FAIL` ctest entry `PressureScenesOnePiece.DrivenSolidReceivingVolume_KnownOpen`): a plane driven at 0.1 m/s into a bath of liquid 0.27 m deep and 0.4 m wide pushes out 0.0108 m3/s, but 0.012 m3/s leaves through the air ends.
