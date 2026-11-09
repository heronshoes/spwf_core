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
    # (T, ...), e.g. (T, H, W)) -- leaky_integrate advances only the
    # leading axis via Numo's `false` (keep-axis) index, so the same code
    # filters every trailing element (pixel) independently and in lockstep.
    def apply(signal)
      tau * (cascade(signal, n + 1) - cascade(signal, n + 3))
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

    private

    def cascade(signal, stages)
      y = signal
      stages.times { y = leaky_integrate(y) }
      y
    end

    # One stage: y[i] = alpha*y[i-1] + (1-alpha)*x[i] along the leading
    # (time) axis, alpha = exp(-dt/tau). Unit DC gain per stage, so a
    # cascade's impulse response integrates (in continuous time) to 1.
    def leaky_integrate(x)
      y = Numo::DFloat.zeros(*x.shape)
      prev = x[0, false] * 0.0
      x.shape[0].times do |i|
        prev = (@alpha * prev) + ((1 - @alpha) * x[i, false])
        y[i, false] = prev
      end
      y
    end
  end
end
