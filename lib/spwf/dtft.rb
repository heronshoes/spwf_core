# frozen_string_literal: true

require "numo/narray"

module Spwf
  # The discrete-time Fourier transform primitives shared by QuadraturePair
  # and the KKT-based optimal-partner designs in
  # QuadratureOptimalLambdaG/A: a frequency axis, the shared exponential
  # basis matrix, and the 1D/2D transforms built from it.
  module Dtft
    module_function

    # Frequency samples over the fundamental domain [-0.5, 0.5).
    def freq_axis(grid_size)
      (Numo::DFloat.new(grid_size).seq / grid_size) - 0.5
    end

    # exp(-2*pi*i*nu[p]*x[i]), shape (x.size, nu.size) -- the shared basis
    # matrix behind dtft_1d/dtft_2d.
    def basis(nu, x)
      nu_a = Numo::DFloat[*nu]
      Numo::NMath.exp(Complex(0, -2 * Math::PI) * (x.expand_dims(1) * nu_a.expand_dims(0)))
    end

    # H(x[i]) = sum_p h[p] * exp(-2*pi*i*(nu[p]*x[i])) for a 1D filter h
    # over lag positions nu, at every point of x.
    def dtft_1d(filt, nu, x)
      basis(nu, x).dot(Numo::DComplex.cast(filt))
    end

    # H[i, j] = Ahat(x[i], x[j]) for a 2D filter tensor over lag positions
    # nu x nu.
    def dtft_2d(tensor, nu, x)
      basis_matrix = basis(nu, x)
      basis_matrix.dot(Numo::DComplex.cast(tensor)).dot(basis_matrix.transpose)
    end

    # [x, psi]: the frequency axis and one-sided complex response
    # psi = Phat - i*Qhat of a quadrature pair (p, q), over a
    # grid_size x grid_size grid of [-0.5, 0.5)^2. p and q are given their
    # own lag positions (nu_p, nu_q) since they need not match -- e.g.
    # QuadratureOptimalLambdaA's p/q pairs, which live on distinct nu_e/nu_o.
    def response(p, nu_p, q, nu_q, grid_size)
      x = freq_axis(grid_size)
      psi = dtft_2d(p, nu_p, x) - (Complex(0, 1) * dtft_2d(q, nu_q, x))
      [x, psi]
    end
  end
end
