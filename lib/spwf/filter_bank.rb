# frozen_string_literal: true

require "numo/narray"
require "numo/pocketfft"
require_relative "filter_math"
require_relative "decimation_matrix"

module Spwf
  # Simple Pinwheel Framelet filter bank of degree n for a given decimation
  # matrix (default M_r = diag(2, 2)). Arai & Arai (2009).
  class FilterBank
    LOW_PASS_NAME = "F_0_0"

    Filter = Data.define(:name, :tensor)

    attr_reader :n, :r, :r_n, :matrix, :det_m, :c_m

    def initialize(n:, matrix: DecimationMatrices::RECTANGULAR)
      raise ArgumentError, "n must be >= 2" if n < 2

      @n = n
      @r, @r_n = FilterMath.degree_params(n)
      @matrix = matrix
      @det_m = matrix.det_abs
      @c_m = Math.sqrt(det_m)
    end

    def filters
      @filters ||= corner_filters + axis_filters + diagonal_filters
    end

    def num_filters
      filters.size
    end

    def taps
      n + 1
    end

    def names
      filters.map(&:name)
    end

    # The single true low-pass/scaling filter (F_0_0). Of the 4 Lambda_f
    # "corner" filters, only F_0_0 has nonzero DC response H(0,0); the
    # other 3 are high-frequency terms despite the Lambda_f grouping name.
    def low_filter
      filters.find { |f| f.name == LOW_PASS_NAME }
    end

    # Every filter except F_0_0: the other 3 Lambda_f corners plus all of
    # Lambda_g and Lambda_a. Together with low_filter, this accounts for
    # every filter in the bank -- nothing is discarded.
    def detail_filters
      filters.reject { |f| f.name == LOW_PASS_NAME }
    end

    # The Fig.1 arrangement of Arai & Arai (2009) Section 3, generalized
    # from n=5 to any n: a ragged (n+1)-row layout with Lambda_f/Lambda_g
    # filters bracketing each row and Lambda_a filters filling the middle
    # rows. Row 0 and row n have n+1 filters each; rows 1..n-1 have 2n.
    def pinwheel_layout
      [edge_row(0)] + (1...n).map { |l| middle_row(l) } + [edge_row(n)]
    end

    # Stack all filters into shape (num_filters, taps, taps).
    def as_array
      stack(filters.map(&:tensor))
    end

    # as_array, zero-padded from (num_filters, taps, taps) to
    # (num_filters, target_taps, target_taps), keeping every filter's
    # original support centered at the same offset. Padding never changes
    # H(w) at any frequency, so tight-frame conditions are exactly
    # preserved; this only changes the declared kernel size (e.g. to match
    # a larger Conv2d) while keeping the same filters and underlying math.
    def as_array_padded(target_taps)
      pad(as_array, target_taps)
    end

    # low_filter, zero-padded to (1, target_taps, target_taps).
    def low_array_padded(target_taps)
      pad(stack([low_filter.tensor]), target_taps)
    end

    # detail_filters, stacked and zero-padded to
    # (num_filters - 1, target_taps, target_taps).
    def detail_array_padded(target_taps)
      pad(stack(detail_filters.map(&:tensor)), target_taps)
    end

    # The filters named `names`, in that order, stacked and zero-padded to
    # (names.size, target_taps, target_taps). For selecting an arbitrary
    # fan-in menu (e.g. Spwf::PyramidCascade/QuadratureS2's lambda_1 list)
    # rather than every detail filter.
    def named_array_padded(names, target_taps)
      missing = names - self.names
      raise ArgumentError, "not filters of the degree-#{n} bank: #{missing}" unless missing.empty?

      pad(stack(names.map { |name| filter_named(name).tensor }), target_taps)
    end

    # H(w1, w2) for a single frequency point w=(w1,w2) in [0,1)^2. filter has
    # spatial index (nu, lambda) ranging over [-r, r+r_n].
    def frequency_response(filter, omega)
      w1, w2 = omega
      phase = Numo::NMath.exp(Complex(0, -2 * Math::PI) * phase_arg(w1, w2))
      (filter * phase).sum
    end

    # The dominant orientation of filter's frequency response |H(w)|^2, in
    # degrees mod 180: Arai & Arai's filters are real-valued, so
    # H(-w) = conj(H(w)) makes +theta and -theta (equivalently 180+theta)
    # indistinguishable -- this reports the undirected line the response
    # peaks along, not a signed vector. Found by sampling |H|^2 over a
    # grid_size x grid_size grid of w in [0,1)^2 (this class's DTFT
    # convention), centering each point to (-0.5, 0.5] cycles/sample, and
    # taking the centered point with the largest energy, restricted to the
    # fy>0 half-plane (plus fy==0 && fx>0) so the search lands on one of
    # the two mirrored peaks instead of an arbitrary one.
    def principal_direction(filter, grid_size: 64)
      fx, fy = peak_frequency(filter, grid_size)
      (Math.atan2(fy, fx) * 180 / Math::PI) % 180
    end

    # Numerically verify condition (1): sum_s |H_s(w)|^2 = |det M| for w on
    # a grid over [0,1)^2. Returns stats on the residual.
    def check_tight_frame(grid_size: 21)
      vals = tight_frame_values(grid_size)
      {
        det_m: det_m,
        mean: vals.sum / vals.size,
        min: vals.min,
        max: vals.max,
        max_abs_error: vals.map { |v| (v - det_m).abs }.max
      }
    end

    # Numerically verify condition (2): sum_s H_s(w) * conj(H_s(w + r M^-1))
    # = 0 for every nonzero r in N(matrix), for w on a grid over [0,1)^2.
    # Returns stats on the residual (Theorem 1: holds only for some (n,
    # matrix) combinations -- see check_orthogonality's test cases).
    def check_orthogonality(grid_size: 21)
      shifts = matrix.nonzero_lattice_points.map { |r| matrix.apply_inverse(r).to_f }
      ws = Array.new(grid_size) { |i| i.to_f / grid_size }
      max_abs_error = ws.flat_map { |w1| ws.map { |w2| max_cross_energy([w1, w2], shifts) } }.max
      { num_shifts: shifts.size, max_abs_error: max_abs_error }
    end

    # Spatial-domain analogue of check_tight_frame: for random test images x
    # (circularly extended), verify sum_s ||filt_s(x)||^2 == det_M * ||x||^2
    # (Parseval's theorem applied to condition (1)), using circular
    # convolution via FFT so there is no boundary truncation to account
    # for.
    def check_tight_frame_spatial(size: 64, trials: 5, seed: 0)
      Numo::NArray.srand(seed)
      max_rel_error = trials.times.map { spatial_trial_rel_error(size) }.max
      { det_m: det_m, max_rel_error: max_rel_error }
    end

    private

    def spatial_trial_rel_error(size)
      x = Numo::DFloat.new(size, size).rand_norm
      total_energy = filters.sum { |f| spatial_energy(f.tensor, x, size) }
      rhs = det_m * (x**2).sum
      (total_energy - rhs).abs / (rhs.abs + 1e-12)
    end

    def spatial_energy(tensor, x, size)
      kernel = embed_kernel(tensor, size)
      y = Numo::Pocketfft.ifft2(Numo::Pocketfft.fft2(kernel) * Numo::Pocketfft.fft2(x))
      (y.abs**2).sum
    end

    def embed_kernel(tensor, size)
      kernel = Numo::DFloat.zeros(size, size)
      spatial_idx.each_with_index do |nu, i|
        spatial_idx.each_with_index do |lam, j|
          kernel[nu % size, lam % size] = tensor[i, j]
        end
      end
      kernel
    end

    def spatial_idx
      (-r..(r + r_n)).to_a
    end

    def tight_frame_values(grid_size)
      ws = Array.new(grid_size) { |i| i.to_f / grid_size }
      ws.flat_map { |w1| ws.map { |w2| total_energy(w1, w2) } }
    end

    def total_energy(w1, w2)
      filters.sum { |f| frequency_response(f.tensor, [w1, w2]).abs2 }
    end

    def max_cross_energy(omega, shifts)
      shifts.map { |shift| cross_energy(omega, shift).abs }.max
    end

    def cross_energy(omega, shift)
      shifted = [omega[0] + shift.x, omega[1] + shift.y]
      filters.sum { |f| frequency_response(f.tensor, omega) * frequency_response(f.tensor, shifted).conjugate }
    end

    # (fx, fy) in (-0.5, 0.5] cycles/sample of the grid_size x grid_size
    # point with the largest |H(w)|^2, searched only over fy>0 (plus
    # fy==0 && fx>0) -- see #principal_direction.
    def peak_frequency(filter, grid_size)
      best = candidate_frequencies(grid_size).max_by { |w1, w2, *| frequency_response(filter, [w1, w2]).abs2 }
      best ? best.last(2) : [0.0, 0.0]
    end

    # [w1, w2, fx, fy] for every point of a grid_size x grid_size grid of
    # w in [0,1)^2, restricted to the fy>0 half-plane (plus fy==0 &&
    # fx>0), where (fx, fy) is w centered to (-0.5, 0.5].
    def candidate_frequencies(grid_size)
      fracs = Array.new(grid_size) { |i| i.to_f / grid_size }
      fracs.product(fracs).filter_map do |w1, w2|
        fx = centered_freq(w1)
        fy = centered_freq(w2)
        [w1, w2, fx, fy] if fy.positive? || (fy.zero? && fx.positive?)
      end
    end

    def centered_freq(frac)
      frac <= 0.5 ? frac : frac - 1.0
    end

    def phase_arg(w1, w2)
      idx = Numo::DFloat[*(-r..(r + r_n))]
      (idx.expand_dims(1) * w1) + (idx.expand_dims(0) * w2)
    end

    def stack(tensors)
      Numo::DFloat.concatenate(tensors.map { |t| t.expand_dims(0) }, axis: 0)
    end

    # Row l=0 and l=n of pinwheel_layout: F_n_l, G_{n-1}_l, ..., G_1_l, F_0_l.
    def edge_row(l)
      [filter_named("F_#{n}_#{l}")] +
        (n - 1).downto(1).map { |k| filter_named("G_#{k}_#{l}") } +
        [filter_named("F_0_#{l}")]
    end

    # Rows l=1..n-1 of pinwheel_layout: G_n_l, A1_{n-1,l}, ..., A1_{1,l},
    # G_0_l, A2_{1,l}, ..., A2_{n-1,l} -- literal (k,l) order (k first,
    # matching Lemma 1's own subscript order), NOT k/l-swapped, per the
    # explicit row-by-row arrangement rule Arai & Arai 2009 print in
    # Section 3 (p.12, right after Fig.3): "F^2_{5,0}, G^2_{4,0}, ...,
    # G^2_{5,1}, A^{1,2}_{4,1}, A^{1,2}_{3,1}, ..., A^{1,2}_{1,1}, G^2_{0,1},
    # A^{2,2}_{4,1}, A^{2,2}_{3,1}, ..., A^{2,2}_{1,1}, G^2_{5,2}, ...".
    #
    # Note this printed rule lists A2 (kappa=2) descending (4,3,2,1), same
    # as A1 -- but that does not match the real Fig.1 image: the A2 half
    # is mirrored ASCENDING here (1,2,...,n-1) instead, treated as a
    # transcription typo (see docs/spwf_mogmra_grid_algorithm.md section
    # 2's "A2 typo" note, an independent pixel-verified port reaching the
    # same conclusion). An earlier revision of this method also swapped k
    # and l for both A1 and A2, based on a since-retracted pixel-brightness
    # comparison; that section's "block transpose" was independently tried
    # and rejected (SUPERSEDED) by that same port for not matching the
    # real figure, and is not used here either.
    def middle_row(l)
      [filter_named("G_#{n}_#{l}")] +
        (n - 1).downto(1).map { |k| filter_named("A1_#{k}_#{l}") } +
        [filter_named("G_0_#{l}")] +
        1.upto(n - 1).map { |k| filter_named("A2_#{k}_#{l}") }
    end

    def filter_named(name)
      filters_by_name[name]
    end

    def filters_by_name
      @filters_by_name ||= filters.to_h { |f| [f.name, f] }
    end

    def pad(arr, target_taps)
      raise ArgumentError, "target_taps (#{target_taps}) must be >= current taps (#{taps})" if target_taps < taps

      pad_before = (target_taps - taps) / 2
      span = pad_before...(pad_before + taps)
      out = Numo::DFloat.zeros(arr.shape[0], target_taps, target_taps)
      out[true, span, span] = arr
      out
    end

    # binomial(n, k) for k = 0..n.
    def alpha
      @alpha ||= (0..n).to_h { |k| [k, FilterMath.safe_comb(n, k)] }
    end

    # binomial(n-2, k-1) for k = 1..n-1.
    def beta
      @beta ||= (1...n).to_h { |k| [k, FilterMath.safe_comb(n - 2, k - 1)] }
    end

    def delta
      @delta ||= (0..n).to_h { |k| [k, FilterMath.delta_seq(n, k)] }
    end

    def gamma_padded
      @gamma_padded ||= (1...n).to_h { |k| [k, FilterMath.gamma_seq_padded(n, k)] }
    end

    # Lambda_f: 4 corner (low-pass-like) filters.
    def corner_filters
      [[0, 0], [0, n], [n, 0], [n, n]].map { |k, l| corner_filter(k, l) }
    end

    def corner_filter(k, l)
      tensor = (c_m / (2**(2 * n))) * delta[k].outer(delta[l])
      Filter.new(name: "F_#{k}_#{l}", tensor: tensor)
    end

    # Lambda_g: axis-direction filters.
    def axis_filters
      axis_pairs.map { |k, l| axis_filter(k, l) }
    end

    def axis_pairs
      [0, n].flat_map { |k| (1...n).map { |l| [k, l] } } +
        [0, n].flat_map { |l| (1...n).map { |k| [k, l] } }
    end

    def axis_filter(k, l)
      Filter.new(name: "G_#{k}_#{l}", tensor: axis_coef(k, l) * delta[k].outer(delta[l]))
    end

    def axis_coef(k, l)
      c_m * Math.sqrt(alpha[k] * alpha[l]) / (2**((2 * n) + 0.5))
    end

    # Lambda_a: diagonal-direction filters, kappa = 1, 2.
    def diagonal_filters
      (1...n).flat_map do |k|
        (1...n).flat_map do |l|
          [1, 2].map { |kappa| diagonal_filter(k, l, kappa) }
        end
      end
    end

    def diagonal_filter(k, l, kappa)
      tensor = (c_m / (2**((2 * n) - 1))) * diagonal_terms(k, l, kappa)
      Filter.new(name: "A#{kappa}_#{k}_#{l}", tensor: tensor)
    end

    def diagonal_terms(k, l, kappa)
      diagonal_term1(k, l) + diagonal_term2(k, l, kappa)
    end

    def diagonal_term1(k, l)
      Math.sqrt(alpha[l] * beta[k]) * gamma_padded[k].outer(delta[l])
    end

    def diagonal_term2(k, l, kappa)
      ((-1)**kappa) * Math.sqrt(alpha[k] * beta[l]) * delta[k].outer(gamma_padded[l])
    end
  end
end
