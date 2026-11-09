# frozen_string_literal: true

require "test_helper"

class MogmraTest < Test::Unit::TestCase
  sub_test_case ".new" do
    test "raises ArgumentError for a non-rectangular decimation matrix" do
      bank = Spwf::FilterBank.new(n: 3, matrix: Spwf::DecimationMatrices::QUINCUNX)
      assert_raise(ArgumentError) { Spwf::Mogmra.new(bank: bank, size: [8, 8]) }
    end

    test "raises ArgumentError for an odd size" do
      bank = Spwf::FilterBank.new(n: 3)
      assert_raise(ArgumentError) { Spwf::Mogmra.new(bank: bank, size: [7, 8]) }
      assert_raise(ArgumentError) { Spwf::Mogmra.new(bank: bank, size: [8, 7]) }
    end

    test "accepts the default (rectangular) matrix" do
      bank = Spwf::FilterBank.new(n: 3)
      assert_nothing_raised { Spwf::Mogmra.new(bank: bank, size: [8, 8]) }
    end
  end

  sub_test_case "#fold and #s" do
    test "sums all 4 quadrant-block translates of a hand-worked 4x4 example" do
      bank = Spwf::FilterBank.new(n: 2)
      mogmra = Spwf::Mogmra.new(bank: bank, size: [4, 4])
      x = Numo::DFloat[[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16]]

      # fold[m] = x[m] + x[m1+2,m2] + x[m1,m2+2] + x[m1+2,m2+2] for m in {0,1}x{0,1}:
      # fold[0,0]=x[0,0]+x[2,0]+x[0,2]+x[2,2]=1+9+3+11=24
      # fold[0,1]=x[0,1]+x[2,1]+x[0,3]+x[2,3]=2+10+4+12=28
      # fold[1,0]=x[1,0]+x[3,0]+x[1,2]+x[3,2]=5+13+7+15=40
      # fold[1,1]=x[1,1]+x[3,1]+x[1,3]+x[3,3]=6+14+8+16=44
      assert_equal([[24.0, 28.0], [40.0, 44.0]], mogmra.fold(x).to_a)

      # S(x) = (x°)^M zero-stuffs x° back to 4x4 at even indices.
      assert_equal(
        [[24.0, 0.0, 28.0, 0.0], [0.0, 0.0, 0.0, 0.0], [40.0, 0.0, 44.0, 0.0], [0.0, 0.0, 0.0, 0.0]],
        mogmra.s(x).to_a
      )
    end
  end

  sub_test_case "#periodize and #cyclic_correlate" do
    test "sums on collision when taps exceed the target size" do
      bank = Spwf::FilterBank.new(n: 2) # taps = 3, spatial index nu in [-1, 1]
      mogmra = Spwf::Mogmra.new(bank: bank, size: [2, 2])
      tensor = Numo::DFloat[[1, 2, 3], [4, 5, 6], [7, 8, 9]]
      out = mogmra.periodize(tensor)

      # nu=-1 and nu=1 both map to index 1 (mod 2); nu=0 maps to index 0.
      assert_equal(5.0, out[0, 0])              # nu=0,   lambda=0   -> tensor[1,1]
      assert_equal(4.0 + 6.0, out[0, 1])        # nu=0,   lambda=-1/1 -> tensor[1,0]+tensor[1,2]
      assert_equal(2.0 + 8.0, out[1, 0])        # nu=-1/1, lambda=0   -> tensor[0,1]+tensor[2,1]
      assert_equal(1.0 + 3.0 + 7.0 + 9.0, out[1, 1]) # nu,lambda in {-1,1} -> the 4 corners
    end

    test "cyclic_correlate against a unit impulse recovers the circularly flipped kernel" do
      bank = Spwf::FilterBank.new(n: 2)
      mogmra = Spwf::Mogmra.new(bank: bank, size: [8, 8])
      kernel = mogmra.t(bank.low_filter, 1)
      impulse = Numo::DFloat.zeros(8, 8)
      impulse[0, 0] = 1.0

      out = mogmra.cyclic_correlate(kernel, impulse)
      expected = Numo::DFloat.zeros(8, 8)
      8.times { |i| 8.times { |j| expected[i, j] = kernel[(-i) % 8, (-j) % 8] } }
      assert_true((out - expected).abs.max < 1e-10)
    end
  end

  sub_test_case "#decompose" do
    test "raises ArgumentError when x's shape doesn't match size" do
      bank = Spwf::FilterBank.new(n: 3)
      mogmra = Spwf::Mogmra.new(bank: bank, size: [8, 8])
      assert_raise(ArgumentError) { mogmra.decompose(Numo::DFloat.zeros(4, 4), level: 1) }
    end

    test "level 1 of a unit impulse recovers each filter's flipped, periodized taps" do
      bank = Spwf::FilterBank.new(n: 3)
      mogmra = Spwf::Mogmra.new(bank: bank, size: [8, 8])
      impulse = Numo::DFloat.zeros(8, 8)
      impulse[0, 0] = 1.0

      stage1 = mogmra.decompose(impulse, level: 1).first
      bank.filters.each do |f|
        kernel = mogmra.t(f, 1)
        expected = Numo::DFloat.zeros(8, 8)
        8.times { |i| 8.times { |j| expected[i, j] = kernel[(-i) % 8, (-j) % 8] } }
        assert_true((stage1[f.name] - expected).abs.max < 1e-10, "mismatch for #{f.name}")
      end
    end

    test "returns level stages, each shaped [n1, n2] for every filter name" do
      bank = Spwf::FilterBank.new(n: 3)
      mogmra = Spwf::Mogmra.new(bank: bank, size: [16, 16])
      Numo::DFloat.srand(0)
      x = Numo::DFloat.new(16, 16).rand_norm

      stages = mogmra.decompose(x, level: 2)
      assert_equal(2, stages.size)
      stages.each do |stage|
        assert_equal(bank.names.sort, stage.keys.sort)
        stage.each_value { |arr| assert_equal([16, 16], arr.shape) }
      end
    end

    test "stage 2's low-pass input is stage 1's low-pass output, correlated with T^2" do
      bank = Spwf::FilterBank.new(n: 3)
      mogmra = Spwf::Mogmra.new(bank: bank, size: [16, 16])
      Numo::DFloat.srand(1)
      x = Numo::DFloat.new(16, 16).rand_norm

      stages = mogmra.decompose(x, level: 2)
      expected = mogmra.cyclic_correlate(mogmra.t(bank.low_filter, 2), stages[0][bank.low_filter.name])
      assert_true((stages[1][bank.low_filter.name] - expected).abs.max < 1e-10)
    end
  end
end
