# frozen_string_literal: true

require "numo/narray"
require_relative "filter_bank"
require_relative "quadrature_pair"

module Spwf
  # The levels of the SPwF multiresolution analysis, as Spwf::Mogmra builds
  # them: a filter at level j is the filter dilated by 2^(j-1) (zeros between
  # its taps), applied after j-1 low-passes F_0_0, the k-th of them dilated
  # by 2^(k-1). F_0_0 is FilterBank#low_filter (gain 2 at DC, the tight-frame
  # convention), so a level-j response is 2^(j-1) times what a unit-gain
  # low-pass would give.
  #
  # The pyramid (Spwf::TorchMotionEnergy with decimate: true) keeps every
  # 2^(j-1)-th sample of these responses: after each low-pass it keeps the
  # even rows and columns, then applies the undilated filter.
  #
  # Taps are correlation offsets QuadraturePair.nu_range(n) (-2..3 for n = 5)
  # on both axes, zeros outside the frame, as Spwf::MotionEnergy uses them.
  module Levels
    module_function

    # The full-resolution kernel of tensor (a filter or pair tensor, indexed
    # [x, y] over nu_range(n)^2) at `level`. Returns [kernel, origin]:
    # kernel[i, j] is the tap at correlation offset (x, y) = (i + origin,
    # j + origin), and the response at a pixel is
    # sum_{ox, oy} kernel[ox - origin, oy - origin] * frame[y + oy, x + ox].
    def effective_kernel(tensor, level, n:)
      check_level!(level)
      origin = QuadraturePair.nu_range(n).min
      low = low_filter(n)
      lows = (1...level).reduce([Numo::DFloat[[1.0]], 0]) do |acc, j|
        compose(acc, dilate(low, origin, 2**(j - 1)))
      end
      compose(lows, dilate(tensor, origin, 2**(level - 1)))
    end

    # The L2 norm of effective_kernel: the RMS response to unit white noise.
    def norm(tensor, level, n:)
      Math.sqrt((effective_kernel(tensor, level, n: n)[0]**2).sum)
    end

    # The full-resolution x (or y) position of output index `index` at
    # `level`. Each low-pass's taps (-2..3) are centered half a pixel after
    # the output pixel, so the j-1 low-passes shift the level-j responses
    # by (2^(j-1) - 1)/2; a pyramid's index m is the a trous index
    # m * 2^(j-1). Level 1 is the identity (Spwf::MotionEnergy's own pixels).
    def position(index, level, decimate:, n: 5)
      check_level!(level)
      nu = QuadraturePair.nu_range(n)
      center = (nu.min + nu.max) / 2.0
      step = 2**(level - 1)
      shift = center * (step - 1)
      decimate ? (index * step) + shift : index + shift
    end

    # FilterBank#low_filter's tensor (F_0_0) for degree n, memoized.
    def low_filter(n)
      @low_filters ||= {}
      @low_filters[n] ||= FilterBank.new(n: n).low_filter.tensor
    end

    # tensor's taps (offsets origin..) spread `dilation` apart, as
    # [dense kernel, origin].
    def dilate(tensor, origin, dilation)
      size = ((tensor.shape[0] - 1) * dilation) + 1
      out = Numo::DFloat.zeros(size, size)
      out[(0...size).step(dilation), (0...size).step(dilation)] = tensor
      [out, origin * dilation]
    end

    # Correlating with first and then with second is correlating with the
    # (full) convolution of the two kernels.
    def compose((a, a_origin), (b, b_origin))
      out = Numo::DFloat.zeros(*a.shape.zip(b.shape).map { |sizes| sizes.sum - 1 })
      nonzero(a).each { |i, j| out[*footprint(i, j, b.shape)] += a[i, j] * b }
      [out, a_origin + b_origin]
    end

    # The ranges a kernel of `shape` covers when placed at (row, column).
    def footprint(row, column, shape) = [row...(row + shape[0]), column...(column + shape[1])]

    # [row, column] of every nonzero entry of a 2D array.
    def nonzero(array) = array.ne(0).where.to_a.map { |flat| flat.divmod(array.shape[1]) }

    def check_level!(level)
      return if level.is_a?(Integer) && level.positive?

      raise ArgumentError, "level must be a positive Integer (got #{level.inspect})"
    end
  end
end
