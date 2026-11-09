# frozen_string_literal: true

require "numo/narray"

module Spwf
  # Math functions from Arai & Arai (2009) Section 2.
  module FilterMath
    module_function

    # Safer binomial coefficient.
    # Returns 0 outside the domain (n<0, k<0, k>n).
    def safe_comb(n, k)
      return 0 if n.negative? || k.negative? || k > n

      binomial_coefficient(n, k)
    end

    # r and r_n such that n = 2r + r_n (r_n in {0,1}).
    def degree_params(n)
      r_n = n.odd? ? 1 : 0
      r = (n - r_n) / 2
      [r, r_n]
    end

    # delta^{n,k}_nu for nu = -r .. r+r_n (length n+1).
    def delta_seq(n, k)
      r, r_n = degree_params(n)
      nus = (-r..(r + r_n))
      Numo::DFloat[*nus.map { |nu| delta_term(n, k, r, nu) }]
    end

    # gamma^{n,l}_nu for nu = -r+1 .. r-1+r_n (length n-1).
    def gamma_seq(n, l)
      r, r_n = degree_params(n)
      nus = ((-r + 1)..(r - 1 + r_n))
      Numo::DFloat[*nus.map { |nu| gamma_term(n, l, r, nu) }]
    end

    # gamma_seq embedded into the full delta index range [-r, r+r_n]
    # (zero-padded by one entry on each side), so it can be combined with
    # delta sequences via outer products of matching shape.
    def gamma_seq_padded(n, l)
      zero = Numo::DFloat[0.0]
      zero.concatenate(gamma_seq(n, l), zero)
    end

    # unit-impulse signal.
    def impulse(size)
      impulse = Numo::DFloat.zeros(size, size)
      impulse[size / 2, size / 2] = 1.0
      impulse
    end

    # Private module functions -----

    def binomial_coefficient(n, k)
      k = n - k if k > n - k # Reduce calculation amount
      return 1 if k.zero?

      numerator = ((n - k + 1)..n).reduce(:*)
      denominator = (1..k).reduce(:*)
      numerator / denominator
    end

    def delta_term(n, k, r, nu)
      lo = [nu + r - k, 0].max
      hi = [nu + r, n - k].min
      (lo..hi).sum { |mu| delta_summand(n, k, r, nu, mu) }.to_f
    end

    def delta_summand(n, k, r, nu, mu)
      ((-1)**(nu + mu)) * safe_comb(n - k, mu) * safe_comb(k, nu + r - mu)
    end

    def gamma_term(n, l, r, nu)
      lo = [nu + r - l, 0].max
      hi = [nu + r - 1, n - l - 1].min
      (lo..hi).sum { |mu| gamma_summand(n, l, r, nu, mu) }.to_f
    end

    def gamma_summand(n, l, r, nu, mu)
      ((-1)**(nu + mu)) * safe_comb(n - l - 1, mu) * safe_comb(l - 1, nu + r - 1 - mu)
    end

    private_class_method :binomial_coefficient, :delta_term, :delta_summand, :gamma_term, :gamma_summand
  end
end
