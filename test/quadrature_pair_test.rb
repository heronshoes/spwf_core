# frozen_string_literal: true

require "test_helper"

class SpwfQuadraturePairTest < Test::Unit::TestCase
  Q = Spwf::QuadraturePair

  sub_test_case ".nu_range" do
    test "matches degree_params' [-r, r+r_n] range" do
      assert_equal([-1, 0, 1, 2], Q.nu_range(3))
      assert_equal([-2, -1, 0, 1, 2, 3], Q.nu_range(5))
    end
  end

  sub_test_case ".quadrature_pair_1d" do
    test "matches the Python reference (n=5, k=2)" do
      h_e, h_o, t0 = Q.quadrature_pair_1d(5, 2)
      assert_equal([1.0, 1.0, -2.0, -2.0, 1.0, 1.0], h_e.to_a)
      assert_equal([1.0, -1.0, -2.0, 2.0, 1.0, -1.0], h_o.to_a)
      assert_in_delta(1.0, t0, 1e-9)
    end
  end

  sub_test_case ".rho_1d" do
    test "matches the Python reference rho table (n=3)" do
      assert_in_delta(0.120296, Q.rho_1d(3, 0), 1e-5)
      assert_in_delta(0.075587, Q.rho_1d(3, 1), 1e-5)
      assert_in_delta(0.120491, Q.rho_1d(3, 2), 1e-5)
    end

    test "matches the Python reference rho table (n=5)" do
      assert_in_delta(0.111841, Q.rho_1d(5, 0), 1e-5)
      assert_in_delta(0.05545, Q.rho_1d(5, 1), 1e-5)
      assert_in_delta(0.047293, Q.rho_1d(5, 2), 1e-5)
      assert_in_delta(0.05545, Q.rho_1d(5, 3), 1e-5)
      assert_in_delta(0.112089, Q.rho_1d(5, 4), 1e-5)
    end
  end

  sub_test_case ".quadrature_pair_2d_full" do
    test "raises at the Nyquist boundary (k == n)" do
      assert_raise(ArgumentError) { Q.quadrature_pair_2d_full(5, 5, 1) }
    end

    test "raises at the Nyquist boundary (l == n)" do
      assert_raise(ArgumentError) { Q.quadrature_pair_2d_full(5, 1, 5) }
    end

    test "concentrates energy in the main quadrant, matching the Python reference (n=5,k=1,l=1)" do
      pair = Q.quadrature_pair_2d_full(5, 1, 1)
      quadrants = pair.quadrants
      assert_in_delta(0.892174, quadrants["++"], 1e-5)
      assert_in_delta(0.052375, quadrants["+-"], 1e-5)
      assert_in_delta(0.052375, quadrants["-+"], 1e-5)
      assert_in_delta(0.003075, quadrants["--"], 1e-5)
      assert_in_delta(0.05545, pair.rho, 1e-5)
    end

    test "mirror flips which half-plane the pair concentrates energy in" do
      pair = Q.quadrature_pair_2d_full(5, 1, 1, mirror: true)
      mirrored_main = pair.quadrants["+-"]
      assert_operator(mirrored_main, :>, 0.8)
    end
  end

  sub_test_case ".quadrature_pair_lambda_g" do
    test "osc_axis 'y' names the filter g_{k_bdry}_{l} and matches the Python reference rho" do
      pair = Q.quadrature_pair_lambda_g(5, 0, 2, osc_axis: :y)
      assert_equal("g_0_2", pair.name)
      assert_in_delta(0.047293, pair.rho, 1e-5)
    end

    test "osc_axis 'x' names the filter g_{l}_{k_bdry} with the same rho" do
      pair = Q.quadrature_pair_lambda_g(5, 0, 2, osc_axis: :x)
      assert_equal("g_2_0", pair.name)
      assert_in_delta(0.047293, pair.rho, 1e-5)
    end

    test "raises for an out-of-range k_bdry" do
      assert_raise(ArgumentError) { Q.quadrature_pair_lambda_g(5, 1, 2) }
    end

    test "raises for an out-of-range l" do
      assert_raise(ArgumentError) { Q.quadrature_pair_lambda_g(5, 0, 5) }
    end
  end

  sub_test_case ".orientation_deg" do
    test "matches FilterBank#principal_direction's convention (0/90/135 degrees)" do
      assert_in_delta(0.0, Q.orientation_deg(1.0, 0.0), 1e-9)
      assert_in_delta(90.0, Q.orientation_deg(0.0, 1.0), 1e-9)
      assert_in_delta(135.0, Q.orientation_deg(-1.0, 1.0), 1e-9)
    end
  end

  sub_test_case ".ripple" do
    # These cases pin a value that .peak_frequency's 512-point argmax picks,
    # which quadrature_selection_test documents as flipping between BLAS
    # backends when two grid points nearly tie. It does not bite here: the
    # peak of 2d_full(5,1,1) and of the Lambda_g pairs stands 4e-5 to 7e-5
    # (relative) above the nearest distinct competitor, against the 2e-16 --
    # one double ulp -- that separates a_3_1's. Both peaks are attained
    # twice exactly, but that is the spectrum's own +/- symmetry, and the
    # two cells give the same |f|.
    test "matches the Python reference for a full 2D pair (n=5, k=1, l=1), at every resolution" do
      nu = Q.nu_range(5)
      pair = Q.quadrature_pair_2d_full(5, 1, 1)
      fx, fy = Q.peak_frequency(pair.p, 5)
      ripples = [16, 32, 64].map { |resolution| Q.ripple(pair.p, pair.q, nu, fx, fy, resolution) }

      # ../SPwF/scripts/s2_quadrature_design.py's ripple() on this pair, whose
      # value is the same to 12 digits at all three resolutions (it prints
      # 0.000209070544015 / ...0165 / ...0179 at N=16/32/64). Pinning each
      # resolution to its own 17-digit literal spent three constants to say
      # that once, at a tolerance five orders of magnitude too loose to see
      # the difference between them -- so pin the value once, and check the
      # resolution-independence directly, where the spread is 3e-15.
      ripples.each { |ripple| assert_in_delta(0.000209070544015, ripple, 1e-10) }
      assert_in_delta(0.0, ripples.max - ripples.min, 1e-12)
    end

    test "ripple_modulus exposes the resolution x resolution array #ripple reduces to a scalar" do
      nu = Q.nu_range(5)
      pair = Q.quadrature_pair_2d_full(5, 1, 1)
      fx, fy = Q.peak_frequency(pair.p, 5)
      resolution = 32

      modulus = Q.ripple_modulus(pair.p, pair.q, nu, fx, fy, resolution)
      assert_equal([resolution, resolution], modulus.shape)

      # #ripple crops a margin = max(4, resolution/8) border before taking
      # (max-min)/mean -- reproducing that crop from the public array must
      # match the pinned #ripple value above bit-for-bit.
      margin = [4, resolution / 8].max
      core = modulus[margin...(resolution - margin), margin...(resolution - margin)]
      assert_in_delta(Q.ripple(pair.p, pair.q, nu, fx, fy, resolution), (core.max - core.min) / core.mean, 1e-12)
    end

    test "matches the Python reference for a degenerate Lambda_g pair (n=5, k_bdry=0, l=2)" do
      nu = Q.nu_range(5)
      pair = Q.quadrature_pair_lambda_g(5, 0, 2, osc_axis: :y)
      a = Spwf::FilterMath.delta_seq(5, 0).outer(Spwf::FilterMath.delta_seq(5, 2))
      fx, fy = Q.peak_frequency(a, 5)

      # At N=16 the crop margin (max(4, N/8)=4) leaves an 8x8 core that
      # happens to see a constant modulus on this grid: ripple collapses to
      # ~0, an artifact of the grid landing well rather than of analyticity
      # -- exactly the grid-quantization sensitivity rho (an integral) does
      # not see, and why this metric exists alongside it.
      assert_in_delta(0.0, Q.ripple(pair.p, pair.q, nu, fx, fy, 16), 1e-9)
      assert_in_delta(0.19189309845919805, Q.ripple(pair.p, pair.q, nu, fx, fy, 32), 1e-9)
      assert_in_delta(0.19269425233554366, Q.ripple(pair.p, pair.q, nu, fx, fy, 64), 1e-9)
    end

    test "rounds a matched frequency of exactly N.5 to even, like Python's round() (n=5, g_2_0, N=48)" do
      # fx*48 == -10.5 exactly for this channel: Ruby's Float#round default
      # (half-away-from-zero) would give kx=-11/48, disagreeing with
      # Python's round() (half-to-even, kx=-10/48) and the reference value
      # below (from ../SPwF/scripts/s2_quadrature_design.py's report_ripple).
      nu = Q.nu_range(5)
      pair = Q.quadrature_pair_lambda_g(5, 0, 2, osc_axis: :x)
      fx, fy = Q.peak_frequency(pair.p, 5)
      assert_in_delta(-10.5, fx * 48, 1e-9)

      assert_in_delta(0.2530853212162755, Q.ripple(pair.p, pair.q, nu, fx, fy, 48), 1e-9)
    end
  end
end
