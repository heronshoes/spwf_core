# frozen_string_literal: true

require "numo/narray"
require_relative "levels"

module Spwf
  # The sums of motion energies over the channels (quadrature pairs p, q) at
  # one level, as forms of the N = (n + 1)^2 pixels under the filters. With
  # f and s those pixels of the fast and the slow temporal response,
  #
  #   sum_i w_i sum_i      = f' A f + s' A s,  A = sum_i 2 w_i (p_i p_i' + q_i q_i')
  #   sum_i w_i opponent_i = f' B s,           B = sum_i 4 w_i (p_i q_i' - q_i p_i')
  #
  # (sum = preferred + opposite, opponent = preferred - opposite of
  # Spwf::MotionEnergy). However many the channels, A is at most N signed
  # squares and B at most N / 2 planes: a sum over the 48 pairs of n = 5
  # takes 35 filters (a constant has no energy) in place of 96. The weights
  # may have any sign.
  #
  # A pixel vector is the frame's [y, x] patch over QuadraturePair.nu_range(n)
  # on both axes, flattened.
  class ChannelForms
    # Of the largest eigenvalue or pivot: what is below is rounding.
    NEGLIGIBLE = 1e-12
    MAX_SWEEPS = 30

    # p, q: the filters as rows of pixels (P x N), scaled by sqrt(2), and by
    # 1 / Levels.norm of p if normalized.
    attr_reader :p, :q

    # level, normalize: as TorchMotionEnergy's.
    def initialize(pairs, level: 1, normalize: false)
      QuadraturePair.check_set!(pairs)
      scales = pairs.map { |pair| Math.sqrt(2) / (normalize ? Levels.norm(pair.p, level, n: pair.n) : 1.0) }
      @p, @q = %i[p q].map do |part|
        # tensors are indexed [x, y], the pixels [y, x]
        rows = pairs.zip(scales).map { |pair, scale| (pair.public_send(part) * scale).transpose.flatten.to_a }
        Numo::DFloat.cast(rows)
      end
    end

    def num_pairs = p.shape[0]

    # A (N x N, symmetric) of weights, one per pair.
    def sum(weights)
      column = column(weights)
      (p * column).transpose.dot(p) + (q * column).transpose.dot(q)
    end

    # B (N x N, antisymmetric) of weights, one per pair.
    def opponent(weights)
      product = (p * column(weights) * 2).transpose.dot(q)
      product - product.transpose
    end

    # The filters that give #sum of each of a list of weights: [rows (R x N),
    # factors (K x R)], the k-th being
    #   sum_r factors[k, r] ((rows_r f)^2 + (rows_r s)^2).
    # The squares of each form side by side, or the filters of the pairs
    # themselves where those are fewer.
    def squares(weights_list)
      own = weights_list.map { |weights| self.class.squares(sum(weights)) }
      return beside(own) if own.sum { |rows, _| rows.shape[0] } <= 2 * num_pairs

      [Numo::DFloat.vstack([p, q]), Numo::DFloat.cast(weights_list.map { |weights| weights.to_a * 2 })]
    end

    # The same of #opponent: [a (J x N), b (J x N), factors (K x J)], the
    # k-th being sum_j factors[k, j] ((a_j f)(b_j s) - (b_j f)(a_j s)).
    def planes(weights_list)
      own = weights_list.map { |weights| self.class.planes(opponent(weights)) }
      return [p, q, Numo::DFloat.cast(weights_list.map(&:to_a)) * 2] if own.sum { |a, _| a.shape[0] } > num_pairs

      a, factors = beside(own.map { |rows, _| [rows, [1.0] * rows.shape[0]] })
      [a, Numo::DFloat.vstack(own.map(&:last)), factors]
    end

    class << self
      # A symmetric form as signed squares, form = sum_r sign_r u_r u_r':
      # [the rows u (R x N), the signs (R)], from its eigenvectors (one row
      # of zeros for a form of zeros).
      def squares(form)
        values, vectors = eigen(form)
        least = NEGLIGIBLE * values.abs.max
        kept = values.size.times.select { |k| values[k].abs > least }
        kept = [0] if kept.empty?
        [Numo::DFloat.cast(kept.map { |k| (vectors[k, true] * Math.sqrt(values[k].abs)).to_a }),
         kept.map { |k| values[k].negative? ? -1.0 : 1.0 }]
      end

      # An antisymmetric form as planes, form = sum_j (a_j b_j' - b_j a_j'):
      # [the rows a, the rows b] (J x N each), by elimination with the
      # largest entry as the pivot (one plane of zeros for a form of zeros).
      def planes(form)
        least = NEGLIGIBLE * form.abs.max
        rest = form
        planes = []
        while planes.size < form.shape[0] / 2 && rest.abs.max > least
          a, b = plane(rest)
          rest -= a.outer(b) - b.outer(a)
          planes << [a.to_a, b.to_a]
        end
        planes << ([[0.0] * form.shape[0]] * 2) if planes.empty?
        planes.transpose.map { |rows| Numo::DFloat.cast(rows) }
      end

      private

      # The plane that holds all of the rows and columns of the largest
      # entry of an antisymmetric form.
      def plane(form)
        row, column = form.abs.max_index.divmod(form.shape[0])
        pivot = form[row, column]
        scale = Math.sqrt(pivot.abs)
        [form[column, true] / -scale, form[row, true] * (pivot / (pivot.abs * scale))]
      end

      # [eigenvalues, eigenvectors as rows] of a symmetric matrix, by cyclic
      # Jacobi rotations (Numo alone has no eigensolver).
      def eigen(symmetric)
        rest = symmetric.dup
        vectors = Numo::DFloat.eye(rest.shape[0])
        scale = Math.sqrt((rest**2).sum)
        MAX_SWEEPS.times do
          break if off_diagonal(rest) <= 1e-14 * scale

          rest.shape[0].times.to_a.combination(2) do |k, l|
            rotate(rest, vectors, k, l) if rest[k, l].abs > 1e-17 * scale
          end
        end
        [rest.diagonal.dup, vectors]
      end

      def off_diagonal(square)
        rest = square.dup
        rest[rest.diag_indices] = 0
        Math.sqrt((rest**2).sum)
      end

      # The rotation of rows and columns k and l that makes square[k, l] zero.
      def rotate(square, vectors, k, l)
        theta = (square[l, l] - square[k, k]) / (2 * square[k, l])
        tangent = (theta.negative? ? -1 : 1) / (theta.abs + Math.hypot(theta, 1))
        cosine = 1 / Math.hypot(tangent, 1)
        # transpose is a view: its rows are the columns
        [square, square.transpose, vectors].each { |rows| rotate_rows(rows, [k, l], cosine, tangent * cosine) }
      end

      def rotate_rows(rows, places, cosine, sine)
        first, second = places.map { |place| rows[place, true].dup }
        rows[places[0], true] = (first * cosine) - (second * sine)
        rows[places[1], true] = (first * sine) + (second * cosine)
      end
    end

    private

    # [[rows, factors], ...] of several forms as one: the rows below each
    # other, each form's factors zero at the others' rows.
    def beside(forms)
      factors = Numo::DFloat.zeros(forms.size, forms.sum { |rows, _| rows.shape[0] })
      start = 0
      forms.map(&:last).each_with_index do |own, k|
        factors[k, start...(start + own.size)] = own
        start += own.size
      end
      [Numo::DFloat.vstack(forms.map(&:first)), factors]
    end

    def column(weights)
      unless weights.size == num_pairs
        raise ArgumentError, "a weight per pair is needed (#{num_pairs}, got #{weights.size})"
      end

      Numo::DFloat.cast(weights).reshape(num_pairs, 1)
    end
  end
end
