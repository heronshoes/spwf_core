# frozen_string_literal: true

module Spwf
  # A point (x, y) in R^2 -- e.g. lattice_point * M^{-1} as computed by
  # DecimationMatrix#apply_inverse.
  Point = Data.define(:x, :y) do
    def to_f
      Point.new(x: x.to_f, y: y.to_f)
    end
  end

  # A 2x2 integer decimation matrix M (Arai & Arai 2009, Section 1):
  # M_r (rectangular), M_q (quincunx), M_h (hexagonal).
  # Matrix is represented as [a b; c d] with integer entries a, b, c, d.
  DecimationMatrix = Data.define(:name, :a, :b, :c, :d) do
    def det
      (a * d) - (b * c)
    end

    def det_abs
      det.abs
    end

    # lattice_point * M^{-1} for an integer vector lattice_point = [r1, r2],
    # as a Point of Rational.
    def apply_inverse(lattice_point)
      denom = Rational(det, 1)
      Point.new(x: inverse_x(lattice_point, denom), y: inverse_y(lattice_point, denom))
    end

    # N(M) = {(x1,x2)M : x1,x2 in [0,1)} ∩ Z^2, as [r1, r2] Integer pairs.
    # Equivalently: integer lattice points p with p * M^{-1} in [0,1)^2
    # (checked in exact Rational arithmetic). Includes [0, 0]; size == det_abs.
    def lattice_points
      candidates.select { |lattice_point| in_unit_square?(apply_inverse(lattice_point)) }
    end

    def nonzero_lattice_points
      lattice_points.reject { |p| p == [0, 0] }
    end

    private

    def candidates
      range = (-search_bound..search_bound).to_a
      range.product(range)
    end

    def search_bound
      a.abs + b.abs + c.abs + d.abs + 1
    end

    def in_unit_square?(point)
      (0...1).cover?(point.x) && (0...1).cover?(point.y)
    end

    def inverse_x(lattice_point, denom)
      r1, r2 = lattice_point
      Rational((r1 * d) - (r2 * c), 1) / denom
    end

    def inverse_y(lattice_point, denom)
      r1, r2 = lattice_point
      Rational((r2 * a) - (r1 * b), 1) / denom
    end
  end

  # The three decimation matrices considered in Arai & Arai (2009).
  module DecimationMatrices
    RECTANGULAR = DecimationMatrix.new(name: "M_r", a: 2, b: 0, c: 0, d: 2)
    QUINCUNX = DecimationMatrix.new(name: "M_q", a: 1, b: 1, c: -1, d: 1)
    HEXAGONAL = DecimationMatrix.new(name: "M_h", a: 1, b: 1, c: 2, d: -2)
  end
end
