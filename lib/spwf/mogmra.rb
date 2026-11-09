# frozen_string_literal: true

require "numo/narray"
require "numo/pocketfft"
require_relative "decimation_matrix"

module Spwf
  # Maximal Overlap Generalized Multiresolution Analysis (MOGMRA), Arai &
  # Arai (2009) Section 3: a multi-level, shift-invariant (undecimated)
  # decomposition built from a FilterBank's periodized taps. Defined only
  # for M = M_r (rectangular decimation); the paper does not give a
  # construction for M_q/M_h.
  class Mogmra
    attr_reader :bank, :n1, :n2

    def initialize(bank:, size:)
      unless bank.matrix == DecimationMatrices::RECTANGULAR
        raise ArgumentError, "Mogmra requires the rectangular decimation matrix M_r"
      end

      @n1, @n2 = size
      raise ArgumentError, "size must be even in both dimensions" if n1.odd? || n2.odd?

      @bank = bank
      @t_cache = {}
    end

    # Periodization p(h): place a filter's spatial taps (index nu, lambda
    # ranging over [-r, r+r_n]) into an n1 x n2 array via modular
    # placement, summing on collision.
    def periodize(tensor)
      out = Numo::DFloat.zeros(n1, n2)
      spatial_idx.each_with_index do |nu, i|
        spatial_idx.each_with_index { |lam, j| out[nu % n1, lam % n2] += tensor[i, j] }
      end
      out
    end

    # Fold x (n1 x n2) down to its n1/2 x n2/2 quadrant sum, i.e. sum the
    # 4 translates of x by the sampling sublattice {0, N1/2} x {0, N2/2}
    # (Arai & Arai 2009 Section 3 prints only the diagonal term
    # x°[m] = x[m] + x[m1+N1/2, m2+N2/2]; a literal reading of that single
    # term discards the other 2 of 4 quadrant-block combinations entirely
    # -- verified both by direct inspection of a level-2 kernel's nonzero
    # entries, and by comparing against an independent Python reference
    # implementation, built from the paper's own "insert 2^(j-1)-1 zeros
    # between taps" (a trous) description, that reproduces Fig.1 with high
    # fidelity: summing all 4 translates here matches that reference
    # bit-for-bit, while the single-diagonal-term reading does not and
    # produces a visibly asymmetric F_0,0 response inconsistent with
    # Fig.1). This is the standard periodization needed to avoid losing
    # (not just aliasing) content under 2x-in-both-axes upsampling.
    def fold(x)
      h1 = n1 / 2
      h2 = n2 / 2
      x[0...h1, 0...h2] + x[h1...n1, 0...h2] + x[0...h1, h2...n2] + x[h1...n1, h2...n2]
    end

    # arr^M for M = M_r: zero-stuffed 2x upsample, arr^M[2i, 2j] = arr[i, j].
    # Vectorized via Numo::NArray's orthogonal indexing (see
    # Visualization#resample for the same pattern): idx1/idx2 select every
    # other row/column, so this one indexed assignment already scatters arr
    # onto the doubled-size zero grid, with no explicit i/j loop needed.
    def upsample2(arr)
      h1, h2 = arr.shape
      out = Numo::DFloat.zeros(h1 * 2, h2 * 2)
      idx1 = Numo::Int32.new(h1).seq * 2
      idx2 = Numo::Int32.new(h2).seq * 2
      out[idx1, idx2] = arr
      out
    end

    # S(x) = (x°)^M: the maximal-overlap fold/upsample operator. Keeps
    # x's shape fixed (n1 x n2) at every MOGMRA level.
    def s(x)
      upsample2(fold(x))
    end

    # T^j(h) = S^(j-1)(p(h)), memoized per (filter name, level).
    def t(filter, level)
      @t_cache[[filter.name, level]] ||= level == 1 ? periodize(filter.tensor) : s(t(filter, level - 1))
    end

    # kernel∨ * x (cyclic correlation) via the DFT correlation theorem:
    # since kernel is real, fft(kernel-flipped) = conj(fft(kernel)).
    def cyclic_correlate(kernel, x)
      Numo::Pocketfft.ifft2(Numo::Pocketfft.fft2(kernel).conj * Numo::Pocketfft.fft2(x)).real
    end

    # Decompose x (n1 x n2) into `level` MOGMRA stages (Arai & Arai 2009
    # Section 3). Returns an Array of length `level`; element j-1 is a
    # Hash{String => Numo::DFloat} mapping every filter name to its
    # stage-j output. Stage j's input is x for j=1, otherwise stage
    # (j-1)'s low-pass ("F_0_0") output.
    def decompose(x, level:)
      raise ArgumentError, "x must have shape [#{n1}, #{n2}]" unless x.shape == [n1, n2]

      stage_input = x
      (1..level).map do |j|
        decompose_stage(stage_input, j).tap { |outputs| stage_input = outputs[bank.low_filter.name] }
      end
    end

    private

    def decompose_stage(stage_input, level)
      bank.filters.to_h { |f| [f.name, cyclic_correlate(t(f, level), stage_input)] }
    end

    def spatial_idx
      (-bank.r..(bank.r + bank.r_n)).to_a
    end
  end
end
