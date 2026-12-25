## [Unreleased]

## [0.4.0] - 2026-12-25

- `TorchChannelSums` (`require "spwf/torch"`): sums of `sum` and `opponent` over the pairs, weighted, without computing
  the pairs. Each is a quadratic form of the pixels under the filters, so for n = 5 one sum over 48 pairs takes 35
  filters instead of 96. On the GPU and on the CPU one sum is 2 to 3 times faster than weighting the output of
  `TorchMotionEnergy#push`, and one opponent over 3 times (the same up to float32 rounding); several at once gain less,
  three or more nothing. `#at` computes them at given pixels only.
- `TorchMotionEnergy::Stream#responses`: the temporal responses without the pairs, which `TorchChannelSums` takes.
- `ChannelForms` (`require "spwf/core"`): those forms and their filters, on Numo.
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
