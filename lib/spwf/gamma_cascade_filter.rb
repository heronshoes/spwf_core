# frozen_string_literal: true

require "numo/narray"

module Spwf
  # The Adelson & Bergen (1985) gamma-difference temporal impulse response
  #   h_n(t) = (t/tau)^n * exp(-t/tau) * [1/n! - (t/tau)^2/(n+2)!]
  # realized exactly as the difference of two leaky-integrator cascades
  # sharing the same time constant tau but different stage counts:
  #   h_n(t) = tau * [g_(n+1)(t) - g_(n+3)(t)]
  # where g_k is the impulse response of a k-stage cascade of identical
  # first-order leaky integrators (an Erlang(k, tau) density). This gives an
  # O(signal length) recursive filter, independent of how long a temporal
  # window is needed, instead of a direct convolution against a sampled
  # kernel (whose cost grows with window length).
  class GammaCascadeFilter
    attr_reader :n, :tau, :dt

    def initialize(n:, tau:, dt:)
      raise ArgumentError, "n must be a positive Integer (got #{n})" unless n.is_a?(Integer) && n.positive?
      raise ArgumentError, "tau must be positive (got #{tau})" unless tau.positive?
      raise ArgumentError, "dt must be positive (got #{dt})" unless dt.positive?

      @n = n
      @tau = tau.to_f
      @dt = dt.to_f
      @alpha = Math.exp(-@dt / @tau)
    end

    # Filters `signal` causally along its leading axis. signal may be a
    # plain 1D time series (shape (T,)) or a spatiotemporal volume (shape
    # (T, ...), e.g. (T, H, W)); every trailing element (pixel) is filtered
    # independently and in lockstep. Starts from rest, as a fresh #stream does.
    def apply(signal)
      stream.push(signal)
    end

    # A stateful run of this filter over a signal arriving in chunks; see
    # Stream. The filter itself stays stateless, so one filter can serve any
    # number of concurrent streams.
    def stream(init: :zero)
      Stream.new(self, init: init)
    end

    class << self
      # The closed-form impulse response itself (t may be negative: h_n is
      # causal, so it is 0 there). No discretization involved -- this is
      # the reference `apply` is checked against.
      def analytic(n, tau, t)
        return 0.0 if t.negative?

        u = t / tau
        Math.exp(-u) * (u**n) * ((1.0 / factorial(n)) - ((u**2) / factorial(n + 2)))
      end

      private

      def factorial(k)
        (1..k).reduce(1, :*)
      end
    end

    # The cascade state of one signal. Pushing a signal in chunks of any size
    # gives exactly what #apply gives for the whole signal.
    #
    # init: :zero starts every stage at rest, matching #apply (a nonzero
    # first sample then rings as a start-up transient). :first_frame starts
    # in the steady state of the first sample held forever (each stage has
    # unit DC gain, so every stage equals it), so a static scene gives ~0.
    class Stream
      INITS = %i[zero first_frame].freeze

      def initialize(filter, init: :zero)
        raise ArgumentError, "init must be one of #{INITS} (got #{init.inspect})" unless INITS.include?(init)

        @filter = filter
        @init = init
        @alpha = Math.exp(-filter.dt / filter.tau)
        @stages = nil
        @sample_shape = nil
      end

      # signal: shape (T, ...), the next T samples. Returns the same shape.
      # Raises ArgumentError, leaving the state untouched, if the trailing
      # shape differs from the earlier chunks'.
      def push(signal)
        check_sample_shape(signal.shape[1..])
        out = Numo::DFloat.zeros(*signal.shape)
        signal.shape[0].times { |i| out[i, false] = step(signal[i, false]) }
        out
      end

      private

      def check_sample_shape(shape)
        @sample_shape ||= shape
        return if shape == @sample_shape

        raise ArgumentError, "sample shape changed mid-stream: #{@sample_shape} -> #{shape}"
      end

      # Advances the n+3 stages by one sample: stage[k] = alpha*stage[k] +
      # (1-alpha)*input, each stage fed by the one before it. The output is
      # tau*[g_(n+1) - g_(n+3)], and g_(n+1) is just the cascade's stage n+1.
      def step(sample)
        @stages ||= initial_stages(sample)
        short = nil
        input = sample
        @stages.each_index do |k|
          input = (@alpha * @stages[k]) + ((1 - @alpha) * input)
          @stages[k] = input
          short = input if k == @filter.n
        end
        @filter.tau * (short - input)
      end

      def initial_stages(sample)
        rest = @init == :zero ? sample * 0.0 : sample
        Array.new(@filter.n + 3, rest)
      end
    end
  end
end
