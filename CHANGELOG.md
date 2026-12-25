## [Unreleased]

- Fixed: weights made from Numo could be read after Ruby had freed them, if the GC ran while they were being made
  (on the CPU). They are copied first now; the values are unchanged.

## [0.3.0] - 2026-12-25

- `TorchMotionEnergy` on the CPU: `sum` adds the squares instead of calling LibTorch's norm (much faster; values agree
  to float32 rounding, other devices are unchanged).
- Moved from `core/` of the `spwf_rb` repository to its own repository.

## [0.2.0] - 2026-11-18

- `GammaCascadeFilter#stream` and `MotionEnergy#stream`: process a video in chunks.
- `TorchMotionEnergy` (`require "spwf/torch"`) and `Levels`.

## [0.1.0] - 2026-11-09

- Split from `spwf_rb`: filter banks, quadrature pairs, MOGMRA and motion energy on Numo.
