# frozen_string_literal: true

require "test_helper"

class SpwfFilterMathTest < Test::Unit::TestCase
  sub_test_case ".safe_comb" do
    test "Binomial coeff. in the domain" do
      assert_equal(10, Spwf::FilterMath.safe_comb(5, 2))
      assert_equal(1, Spwf::FilterMath.safe_comb(5, 0))
      assert_equal(1, Spwf::FilterMath.safe_comb(5, 5))
      assert_equal(1, Spwf::FilterMath.safe_comb(0, 0))
    end

    test "Binomial coeff. folded on k > n" do
      assert_equal(0, Spwf::FilterMath.safe_comb(5, 6))
    end

    test "Binomial coeff. outside: n < 0" do
      assert_equal(0, Spwf::FilterMath.safe_comb(-1, 2))
    end

    test "Binomial coeff. outside: k < 0" do
      assert_equal(0, Spwf::FilterMath.safe_comb(5, -1))
    end
  end

  sub_test_case ".degree_params" do
    test "even n splits evenly with r_n = 0" do
      assert_equal([3, 0], Spwf::FilterMath.degree_params(6))
    end

    test "odd n leaves a remainder with r_n = 1" do
      assert_equal([3, 1], Spwf::FilterMath.degree_params(7))
    end
  end

  sub_test_case ".delta_seq" do
    test "returns a Numo::DFloat of length n+1" do
      out = Spwf::FilterMath.delta_seq(3, 1)
      assert_true(out.is_a?(Numo::DFloat))
      assert_equal(4, out.size)
    end

    test "matches the Python reference values" do
      # Values captured from the Python reference's delta_seq(n, k).
      assert_equal([-1.0, -2.0, -1.0], Spwf::FilterMath.delta_seq(2, 0).to_a)
      assert_equal([-1.0, 0.0, 1.0], Spwf::FilterMath.delta_seq(2, 1).to_a)
      assert_equal([-1.0, 2.0, -1.0], Spwf::FilterMath.delta_seq(2, 2).to_a)
      assert_equal([-1.0, -3.0, -3.0, -1.0], Spwf::FilterMath.delta_seq(3, 0).to_a)
      assert_equal([-1.0, -1.0, 1.0, 1.0], Spwf::FilterMath.delta_seq(3, 1).to_a)
      assert_equal([-1.0, 1.0, 1.0, -1.0], Spwf::FilterMath.delta_seq(3, 2).to_a)
      assert_equal([-1.0, 3.0, -3.0, 1.0], Spwf::FilterMath.delta_seq(3, 3).to_a)
      assert_equal([1.0, 1.0, -2.0, -2.0, 1.0, 1.0], Spwf::FilterMath.delta_seq(5, 2).to_a)
      assert_equal([-1.0, 1.0, 3.0, -3.0, -3.0, 3.0, 1.0, -1.0], Spwf::FilterMath.delta_seq(7, 4).to_a)
    end
  end

  sub_test_case ".gamma_seq" do
    test "returns a Numo::DFloat of length n-1" do
      out = Spwf::FilterMath.gamma_seq(4, 2)
      assert_true(out.is_a?(Numo::DFloat))
      assert_equal(3, out.size)
    end

    test "matches the Python reference values" do
      # Values captured from the Python reference's gamma_seq(n, l). The n=3
      # pair is gamma's own base case (delta_seq(1, .) is below the reference
      # table's range), and n=7 is the widest the bank builds; the rows in
      # between were the delta_seq table above re-indexed, which the identity
      # test below now covers for every (n, l) rather than for nine of them.
      assert_equal([1.0, 1.0], Spwf::FilterMath.gamma_seq(3, 1).to_a)
      assert_equal([1.0, -1.0], Spwf::FilterMath.gamma_seq(3, 2).to_a)
      assert_equal([1.0, 1.0, -2.0, -2.0, 1.0, 1.0], Spwf::FilterMath.gamma_seq(7, 3).to_a)
    end

    test "is delta_seq two degrees down, one order over" do
      # Not a coincidence worth pinning by hand row by row: gamma_summand is
      # (-1)^(nu+mu) C(n-l-1, mu) C(l-1, nu+r-1-mu) and delta_summand is
      # (-1)^(nu+mu) C(n-k, mu) C(k, nu+r-mu), so substituting n-2 for n and
      # l-1 for k makes them the same expression -- degree_params(n-2)'s r is
      # degree_params(n)'s r minus 1, which absorbs the index shift, and r_n
      # is unchanged because n-2 keeps n's parity. The nu ranges coincide for
      # the same reason.
      (3..12).each do |n|
        (1...n).each do |l|
          assert_equal(Spwf::FilterMath.delta_seq(n - 2, l - 1).to_a,
                       Spwf::FilterMath.gamma_seq(n, l).to_a, "n=#{n} l=#{l}")
        end
      end
    end
  end

  sub_test_case ".gamma_seq_padded" do
    test "zero-pads gamma_seq by one entry on each side" do
      assert_equal([0.0, 1.0, 1.0, 0.0], Spwf::FilterMath.gamma_seq_padded(3, 1).to_a)
    end

    test "returns a Numo::DFloat of length n+1, matching delta_seq" do
      out = Spwf::FilterMath.gamma_seq_padded(4, 2)
      assert_true(out.is_a?(Numo::DFloat))
      assert_equal(5, out.size)
    end
  end

  sub_test_case ".impulse" do
    test "has a single 1.0 at the center and 0.0 elsewhere" do
      out = Spwf::FilterMath.impulse(4).to_a
      expected = [
        [0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 0.0]
      ]
      assert_equal(expected, out)
    end
  end
end
