# frozen_string_literal: true

require "numo/narray"
require "numo/pocketfft"
require_relative "filter_math"
require_relative "dtft"

module Spwf
  # A quadrature pair (p, q) of real 2D FIR filters, on the lag grid
  # nu_range(n) x nu_range(n). psi = phat - i*qhat is the (approximately)
  # one-sided response. Built directly from FilterMath.delta_seq: Arai &
  # Arai (2009) Lemma 1 gives delta^{n,k+1}(x) = i*tan(pi*x)*delta^{n,k}(x),
  # so pairing adjacent k's produces psi = h_e - i*h_o, an approximately
  # one-sided (analytic) filter. Ported from Python implementation in
  # spwf_quadrature_from_delta.py (reporting/diagnostic-only functions are
  # not ported since they are not needed by any caller in this project).
  class QuadraturePair
    attr_reader :n, :name, :p, :q, :kind, :osc_axis, :meta

    def initialize(n:, name:, p:, q:, kind:, osc_axis:, meta:)
      @n = n
      @name = name
      @p = p
      @q = q
      @kind = kind
      @osc_axis = osc_axis
      @meta = meta
    end

    # [x, psi]: the frequency axis and complex response over a
    # grid_size x grid_size grid of [-0.5, 0.5)^2.
    def response(grid_size: 256)
      nu = self.class.nu_range(n)
      Dtft.response(p, nu, q, nu, grid_size)
    end

    # Residual energy in the half-plane this pair's construction is meant
    # to suppress (see QuadraturePair.rho_halfplane_2d).
    def rho(grid_size: 256)
      x, psi = response(grid_size: grid_size)
      self.class.rho_halfplane_2d(psi, x, osc_axis, mirror: meta.fetch(:mirror, false))
    end

    # Energy fraction in each of the 4 (sign x, sign y) quadrants.
    def quadrants(grid_size: 256)
      x, psi = response(grid_size: grid_size)
      self.class.quadrant_energy(psi, x)
    end

    class << self
      # Raises ArgumentError unless pairs can go through one computation.
      def check_set!(pairs)
        raise ArgumentError, "pairs must not be empty" if pairs.empty?
        raise ArgumentError, "pairs must share one degree n" unless pairs.map(&:n).uniq.size == 1
      end

      # Lag indices nu = -r .. r+r_n (length n+1), Lemma 1's own index range.
      def nu_range(n)
        r, r_n = FilterMath.degree_params(n)
        (-r..(r + r_n)).to_a
      end

      # t0 = ||delta^{n,k+1}|| / ||delta^{n,k}|| -- the Parseval scaling that
      # makes quadrature_pair_1d's psi one-sided.
      def parseval_t0(n, k)
        den_norm = Math.sqrt((FilterMath.delta_seq(n, k)**2).sum)
        num_norm = Math.sqrt((FilterMath.delta_seq(n, k + 1)**2).sum)
        raise ArgumentError, "delta^{#{n},#{k}} is identically zero" if den_norm.zero?
        if num_norm.zero?
          raise ArgumentError,
                "delta^{#{n},#{k + 1}} is identically zero: no quadrature partner exists for " \
                "k=#{k} at degree n=#{n} (k=n is the Nyquist boundary)."
        end

        num_norm / den_norm
      end

      # (h_e, h_o, t0) with h_e = delta^{n,k}, h_o = delta^{n,k+1}/t0.
      # psi = h_e - i*h_o has a zero on the negative frequency axis, exactly,
      # via the tan(pi*x) identity -- no fitting involved.
      def quadrature_pair_1d(n, k)
        t0 = parseval_t0(n, k)
        [FilterMath.delta_seq(n, k), FilterMath.delta_seq(n, k + 1) / t0, t0]
      end

      # The 4-quadrant dual-tree pair (interior indices only, i.e. Lambda_a):
      #   p = d_k (x) d_l - (1/(tx*ty)) d_{k+1} (x) d_{l+1}
      #   q = (1/tx) d_{k+1} (x) d_l + (1/ty) d_k (x) d_{l+1}
      # Raises for k == n or l == n: delta^{n,n+1} is identically zero, so
      # this form has no Nyquist-boundary case (use quadrature_pair_lambda_g).
      def quadrature_pair_2d_full(n, k, l, name: nil, mirror: false)
        validate_interior_indices!(n, k, l)
        p, q, tx, ty = full2d_tensors(n, k, l, mirror)
        new(n: n, name: name || "full2d_#{k}_#{l}#{"m" if mirror}", p: p, q: q,
            kind: :full_2d, osc_axis: :both,
            meta: { k: k, l: l, tx: tx, ty: ty, mirror: mirror })
      end

      # The degenerate pair for a Lambda_g filter: the boundary axis
      # (k_bdry, 0 or n) is a common real envelope on both p and q, and the
      # 1D analytic pair (pair_start, pair_start+1) is applied to the
      # oscillation axis l only. osc_axis 'y' builds g_{k_bdry,l}
      # (oscillates along y); 'x' builds g_{l,k_bdry}.
      def quadrature_pair_lambda_g(n, k_bdry, l, osc_axis: :y, pair_start: nil)
        validate_lambda_g_args!(n, k_bdry, l, osc_axis)
        pair_idx = pair_start || l
        raise ArgumentError, "pair_start must be in 0..n-1 (got #{pair_idx})" unless (0..(n - 1)).cover?(pair_idx)

        env = FilterMath.delta_seq(n, k_bdry)
        h_e, h_o, t0 = quadrature_pair_1d(n, pair_idx)
        p, q, name = lambda_g_tensors(env, h_e, h_o, [k_bdry, l], osc_axis)

        new(n: n, name: name, p: p, q: q, kind: :lambda_g_degenerate, osc_axis: osc_axis,
            meta: lambda_g_meta(n, [k_bdry, l], pair_idx, t0, osc_axis))
      end

      # Analyticity residual of an arbitrary 1D frequency response: the
      # fraction of energy at negative frequencies. 0.5 means "no
      # analyticity at all" (a purely real filter).
      def rho_from_response_1d(psi, x)
        power = psi.abs**2
        power[x < 0].sum / power.sum
      end

      # Analyticity residual of the 1D SPwF pair (k, k+1).
      def rho_1d(n, k, grid_size: 8192)
        h_e, h_o, = quadrature_pair_1d(n, k)
        nu = nu_range(n)
        x = Dtft.freq_axis(grid_size)
        psi = Dtft.dtft_1d(h_e, nu, x) - (Complex(0, 1) * Dtft.dtft_1d(h_o, nu, x))
        rho_from_response_1d(psi, x)
      end

      # Energy fraction in the half-plane a pair's construction is meant to
      # suppress. osc_axis 'x' -> analytic in x, suppressed half is x<0;
      # 'y' -> analytic in y, suppressed half is y<0; 'both' -> the full 2D
      # form, reported against the y axis (flipped when mirror is set).
      def rho_halfplane_2d(psi, x, osc_axis, mirror: false)
        power = psi.abs**2
        total = power.sum
        return power[x < 0, true].sum / total if osc_axis == :x

        sel = mirror ? (x > 0) : (x < 0)
        power[true, sel].sum / total
      end

      # Energy fraction in each of the 4 (sign x, sign y) quadrants.
      def quadrant_energy(psi, x)
        power = psi.abs**2
        total = power.sum
        xp = x >= 0
        xn = x < 0
        { "++" => quadrant_sum(power, xp, xp) / total, "+-" => quadrant_sum(power, xp, xn) / total,
          "-+" => quadrant_sum(power, xn, xp) / total, "--" => quadrant_sum(power, xn, xn) / total }
      end

      # (fx, fy) of the maximum of |Ahat|^2 over [-0.5, 0.5)^2, for a plain
      # (nu_range(n) x nu_range(n)) filter tensor.
      def peak_frequency(tensor, n, grid_size: 512)
        x = Dtft.freq_axis(grid_size)
        power = Dtft.dtft_2d(tensor, nu_range(n), x).abs**2
        i, j = power.max_index.divmod(grid_size)
        [x[i], x[j]]
      end

      # Orientation of a frequency-domain peak, in degrees mod 180.
      def orientation_deg(fx, fy)
        (Math.atan2(fy, fx) * 180 / Math::PI) % 180.0
      end

      # Modulus ripple of a pair (p, q), sharing lag positions nu, under a
      # grating matched to its own centre frequency (fx, fy), synthesized at
      # a resolution x resolution deployment grid. rho is an integral over
      # the whole suppressed region; a deployed channel is instead probed
      # only at whatever discrete frequencies its own grid lands on, at its
      # own centre frequency -- which is what this measures directly. An
      # exactly analytic pair gives a constant modulus (the quadrature
      # pair's phase-invariance), so ripple is 0 for a perfect pair and
      # (max-min)/mean of the surviving carrier otherwise. The border is
      # cropped since a circular convolution's wrap-around is not what a
      # deployed stage sees at its edges.
      def ripple(p, q, nu, fx, fy, resolution)
        core = crop_ripple_core(ripple_modulus(p, q, nu, fx, fy, resolution), resolution)
        (core.max - core.min) / core.mean
      end

      # The (uncropped) resolution x resolution complex-cell modulus
      # E = sqrt((matched_grating*p)^2 + (matched_grating*q)^2) that #ripple
      # reduces to a single number. Public so a caller can render it (e.g.
      # Visualization.render_grid) rather than only read the scalar --
      # visible banding IS the ripple #ripple reports as (max-min)/mean; a
      # flat field is a perfectly analytic pair.
      def ripple_modulus(p, q, nu, fx, fy, resolution)
        spectrum = Numo::Pocketfft.fft2(matched_grating(fx, fy, resolution))
        Numo::NMath.sqrt([p, q].sum { |tensor| channel_response_energy(tensor, nu, resolution, spectrum) })
      end

      private

      def matched_grating(fx, fy, resolution)
        kx = rounded_frequency(fx, resolution)
        ky = rounded_frequency(fy, resolution)
        rr, cc = grid_axes(resolution)
        Numo::NMath.cos(2 * Math::PI * ((kx * rr) + (ky * cc)))
      end

      def rounded_frequency(freq, resolution)
        # half: :even matches Python's round() (round-half-to-even); Ruby's
        # Float#round default (half-away-from-zero) disagrees exactly at
        # fx*resolution == an integer + 0.5, which happens for at least one
        # registered channel (g_2_0 at resolution 48).
        (freq * resolution).round(half: :even) / resolution.to_f
      end

      def grid_axes(resolution)
        axis = Numo::DFloat.new(resolution).seq
        [axis.expand_dims(1), axis.expand_dims(0)]
      end

      def channel_response_energy(tensor, nu, resolution, spectrum)
        kernel = periodic_kernel(tensor, nu, resolution)
        (Numo::Pocketfft.ifft2(spectrum * Numo::Pocketfft.fft2(kernel).conj).real**2)
      end

      # Wraps the (nu x nu) tensor onto a resolution x resolution grid by
      # lag position modulo resolution, accumulating collisions -- needed
      # whenever resolution is small enough that distinct lags alias onto
      # the same grid point.
      def periodic_kernel(tensor, nu, resolution)
        kernel = Numo::DFloat.zeros(resolution, resolution)
        nu.each_with_index do |nu_a, i|
          nu.each_with_index do |nu_b, j|
            kernel[nu_a % resolution, nu_b % resolution] += tensor[i, j]
          end
        end
        kernel
      end

      def crop_ripple_core(modulus, resolution)
        margin = [4, resolution / 8].max
        return modulus if resolution <= (2 * margin)

        modulus[margin...(resolution - margin), margin...(resolution - margin)]
      end

      def quadrant_sum(power, row_sel, col_sel)
        power[row_sel.expand_dims(1) & col_sel.expand_dims(0)].sum
      end

      def validate_interior_indices!(n, k, l)
        return unless k >= n || l >= n

        raise ArgumentError,
              "quadrature_pair_2d_full is undefined at the Nyquist boundary (k=#{k}, l=#{l}, " \
              "n=#{n}): delta^{#{n},#{n + 1}} == 0. Use quadrature_pair_lambda_g() for boundary indices."
      end

      def full2d_tensors(n, k, l, mirror)
        tx = parseval_t0(n, k)
        ty = parseval_t0(n, l)
        d = full2d_deltas(n, k, l)
        sign = mirror ? -1.0 : 1.0
        [full2d_p(d, tx, ty, sign), full2d_q(d, tx, ty, sign), tx, ty]
      end

      def full2d_deltas(n, k, l)
        { dk: FilterMath.delta_seq(n, k), dk1: FilterMath.delta_seq(n, k + 1),
          dl: FilterMath.delta_seq(n, l), dl1: FilterMath.delta_seq(n, l + 1) }
      end

      def full2d_p(deltas, tx, ty, sign)
        deltas[:dk].outer(deltas[:dl]) - ((sign / (tx * ty)) * deltas[:dk1].outer(deltas[:dl1]))
      end

      def full2d_q(deltas, tx, ty, sign)
        (deltas[:dk1].outer(deltas[:dl]) / tx) + ((sign / ty) * deltas[:dk].outer(deltas[:dl1]))
      end

      def validate_lambda_g_args!(n, k_bdry, l, osc_axis)
        raise ArgumentError, "k_bdry must be 0 or n (got #{k_bdry})" unless [0, n].include?(k_bdry)
        raise ArgumentError, "l must be in 1..n-1 (got #{l})" unless (1..(n - 1)).cover?(l)
        raise ArgumentError, "osc_axis must be :x or :y" unless %i[x y].include?(osc_axis)
      end

      def lambda_g_tensors(env, h_e, h_o, k_bdry_l, osc_axis)
        k_bdry, l = k_bdry_l
        if osc_axis == :y
          [env.outer(h_e), env.outer(h_o), "g_#{k_bdry}_#{l}"]
        else
          [h_e.outer(env), h_o.outer(env), "g_#{l}_#{k_bdry}"]
        end
      end

      def lambda_g_meta(n, k_bdry_l, pair_idx, scale, osc_axis)
        k_bdry, l = k_bdry_l
        duplicate_of =
          if pair_idx == l
            nil
          else
            osc_axis == :y ? "g_#{k_bdry}_#{pair_idx}" : "g_#{pair_idx}_#{k_bdry}"
          end
        { k_bdry: k_bdry, l: l, pair: [pair_idx, pair_idx + 1], t0: scale,
          boundary_touching_pair: [0, n - 1].include?(pair_idx),
          nyquist_envelope: k_bdry == n, duplicate_of: duplicate_of }
      end
    end
  end
end
