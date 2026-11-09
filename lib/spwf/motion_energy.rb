# frozen_string_literal: true

require "numo/narray"
require_relative "quadrature_pair"
require_relative "gamma_cascade_filter"

module Spwf
  # Adelson & Bergen (1985) spatiotemporal motion-energy model: a
  # direction-opponent energy response built from a spatial quadrature pair
  # (a Spwf::QuadraturePair's (p, q), playing G_even/G_odd) and a temporal
  # quadrature pair (fast/slow Spwf::GammaCascadeFilter), combined as:
  #   L1 = G_even*T_fast + G_odd*T_slow,  L2 = G_odd*T_fast - G_even*T_slow
  # for the preferred direction, and with the odd-term sign flipped for the
  # opposite direction (context/motion_energy_detailed.md section 1).
  class MotionEnergy
    attr_reader :spatial, :fast, :slow

    def initialize(spatial:, fast:, slow:)
      @spatial = spatial
      @fast = fast
      @slow = slow
    end

    # frames: Numo::DFloat, shape (T, H, W). Returns a Hash of (T, H, W)
    # Numo::DFloat: :preferred and :opposite direction energy, and their
    # difference :opponent (the direction-selective response R).
    def energy(frames)
      stream.push(frames)
    end

    # A stateful run over a video arriving in chunks; see Stream.
    def stream(init: :zero)
      Stream.new(self, init: init)
    end

    # frames correlated with the spatial pair: [G_even, G_odd], each (T, H, W).
    # Frame-independent, so it needs no state across chunks.
    def spatial_responses(frames)
      [spatial_correlate(frames, spatial.p), spatial_correlate(frames, spatial.q)]
    end

    # The temporal-filter state of one video. Pushing frames in chunks of any
    # size gives exactly what #energy gives for the whole video. init: is
    # GammaCascadeFilter::Stream's: :zero matches #energy, :first_frame avoids
    # the start-up transient of a scene that is already bright.
    class Stream
      def initialize(motion_energy, init: :zero)
        @motion_energy = motion_energy
        fast = motion_energy.fast
        slow = motion_energy.slow
        @fast_even = fast.stream(init: init)
        @fast_odd = fast.stream(init: init)
        @slow_even = slow.stream(init: init)
        @slow_odd = slow.stream(init: init)
      end

      # frames: (T, H, W), the next T frames. Returns #energy's Hash for them.
      def push(frames)
        even, odd = @motion_energy.spatial_responses(frames)
        quad = { fast_even: @fast_even.push(even), fast_odd: @fast_odd.push(odd),
                 slow_even: @slow_even.push(even), slow_odd: @slow_odd.push(odd) }
        preferred = direction_energy(quad, sign: 1)
        opposite = direction_energy(quad, sign: -1)
        { preferred: preferred, opposite: opposite, opponent: preferred - opposite }
      end

      private

      # sign: 1 for the preferred direction (L1 = fast_even + slow_odd,
      # L2 = fast_odd - slow_even), -1 for the opposite direction (the
      # odd-term sign flipped, context/motion_energy_detailed.md section 1).
      def direction_energy(quad, sign:)
        l1 = quad[:fast_even] + (sign * quad[:slow_odd])
        l2 = quad[:fast_odd] - (sign * quad[:slow_even])
        (l1**2) + (l2**2)
      end
    end

    private

    # kernel correlated against every frame independently, zero-padded so
    # the output keeps frames' own (H, W) shape. kernel is indexed by
    # QuadraturePair.nu_range(spatial.n) x itself on both axes (the same
    # not-necessarily-symmetric [-r, r+r_n] lag range FilterBank/
    # QuadraturePair tensors use elsewhere in this project), so
    # out[t,y,x] = sum_{ox,oy in nu_range} kernel[ox,oy] * frame[t,y+oy,x+ox].
    # kernel's axis 0 is nu (x) and axis 1 is lambda (y) -- the same
    # convention frequency_response/Visualization use (see
    # visualization.rb's #resample comment) -- while frames are indexed
    # [t, y, x], so the two loops below intentionally read the kernel as
    # [x-offset index, y-offset index], not [row index, col index].
    def spatial_correlate(frames, kernel)
      nu = QuadraturePair.nu_range(spatial.n)
      pad_before = -nu.min
      padded = pad_frames(frames, pad_before, nu.max)
      accumulate_taps(padded, kernel, nu, pad_before, frames.shape)
    end

    def pad_frames(frames, pad_before, pad_after)
      t, h, w = frames.shape
      padded = Numo::DFloat.zeros(t, h + pad_before + pad_after, w + pad_before + pad_after)
      padded[true, pad_before...(pad_before + h), pad_before...(pad_before + w)] = frames
      padded
    end

    def accumulate_taps(padded, kernel, nu, pad_before, shape)
      t, h, w = shape
      out = Numo::DFloat.zeros(t, h, w)
      nu.each_with_index do |ox, i|
        col0 = pad_before + ox
        nu.each_with_index do |oy, j|
          row0 = pad_before + oy
          out += kernel[i, j] * padded[true, row0...(row0 + h), col0...(col0 + w)]
        end
      end
      out
    end
  end
end
