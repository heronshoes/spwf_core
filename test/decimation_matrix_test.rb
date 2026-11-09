# frozen_string_literal: true

require "test_helper"

class DecimationMatrixTest < Test::Unit::TestCase
  sub_test_case "#det_abs" do
    test "matches |det M| for the three matrices in the paper" do
      assert_equal(4, Spwf::DecimationMatrices::RECTANGULAR.det_abs)
      assert_equal(2, Spwf::DecimationMatrices::QUINCUNX.det_abs)
      assert_equal(4, Spwf::DecimationMatrices::HEXAGONAL.det_abs)
    end
  end

  sub_test_case "#lattice_points" do
    test "N(M_r) matches the hand-derived rectangular coset representatives" do
      points = Spwf::DecimationMatrices::RECTANGULAR.lattice_points
      assert_equal([[0, 0], [0, 1], [1, 0], [1, 1]].sort, points.sort)
    end

    test "N(M_q) matches the hand-derived quincunx coset representatives" do
      points = Spwf::DecimationMatrices::QUINCUNX.lattice_points
      assert_equal([[0, 0], [0, 1]].sort, points.sort)
    end

    test "N(M_h) matches the hand-derived hexagonal coset representatives" do
      points = Spwf::DecimationMatrices::HEXAGONAL.lattice_points
      assert_equal([[0, 0], [1, -1], [1, 0], [2, -1]].sort, points.sort)
    end

    test "size always equals det_abs" do
      [Spwf::DecimationMatrices::RECTANGULAR, Spwf::DecimationMatrices::QUINCUNX,
       Spwf::DecimationMatrices::HEXAGONAL].each do |matrix|
        assert_equal(matrix.det_abs, matrix.lattice_points.size)
      end
    end
  end

  sub_test_case "#nonzero_lattice_points" do
    test "excludes [0, 0]" do
      points = Spwf::DecimationMatrices::HEXAGONAL.nonzero_lattice_points
      assert_false(points.include?([0, 0]))
      assert_equal(3, points.size)
    end
  end

  sub_test_case "#apply_inverse" do
    test "returns exact Rational coordinates in [0, 1) for lattice points" do
      matrix = Spwf::DecimationMatrices::HEXAGONAL
      point = matrix.apply_inverse([1, -1])
      assert_equal(Rational(0), point.x)
      assert_equal(Rational(1, 2), point.y)
    end
  end
end
