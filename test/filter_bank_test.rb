# frozen_string_literal: true

require "test_helper"

class FilterBankTest < Test::Unit::TestCase
  # The three decimation matrices of the paper, keyed by their own names so
  # a failing data case says which one it was.
  EVERY_MATRIX = [Spwf::DecimationMatrices::RECTANGULAR, Spwf::DecimationMatrices::QUINCUNX,
                  Spwf::DecimationMatrices::HEXAGONAL].to_h { |matrix| [matrix.name, matrix] }.freeze

  sub_test_case ".new" do
    test "raises ArgumentError when n < 2" do
      assert_raise(ArgumentError) { Spwf::FilterBank.new(n: 1) }
      assert_raise(ArgumentError) { Spwf::FilterBank.new(n: 0) }
    end

    test "derives r/r_n/det_m/c_m for an odd n" do
      bank = Spwf::FilterBank.new(n: 7)
      assert_equal(7, bank.n)
      assert_equal(3, bank.r)
      assert_equal(1, bank.r_n)
      assert_equal(4, bank.det_m)
      assert_equal(2.0, bank.c_m)
    end

    test "derives r/r_n for an even n" do
      bank = Spwf::FilterBank.new(n: 6)
      assert_equal(3, bank.r)
      assert_equal(0, bank.r_n)
    end

    test "defaults to the rectangular decimation matrix M_r" do
      bank = Spwf::FilterBank.new(n: 7)
      assert_equal(Spwf::DecimationMatrices::RECTANGULAR, bank.matrix)
    end

    test "det_m/c_m follow the given decimation matrix" do
      quincunx = Spwf::FilterBank.new(n: 7, matrix: Spwf::DecimationMatrices::QUINCUNX)
      assert_equal(2, quincunx.det_m)
      assert_equal(Math.sqrt(2), quincunx.c_m)

      hexagonal = Spwf::FilterBank.new(n: 7, matrix: Spwf::DecimationMatrices::HEXAGONAL)
      assert_equal(4, hexagonal.det_m)
      assert_equal(2.0, hexagonal.c_m)
    end
  end

  sub_test_case "#filters" do
    test "num_filters matches 4 + 4*(n-1) + 2*(n-1)**2" do
      [2, 3, 5, 7].each do |n|
        bank = Spwf::FilterBank.new(n: n)
        expected = 4 + (4 * (n - 1)) + (2 * ((n - 1)**2))
        assert_equal(expected, bank.num_filters)
        assert_equal(expected, bank.names.size)
      end
    end

    test "taps is n+1" do
      assert_equal(4, Spwf::FilterBank.new(n: 3).taps)
    end

    test "each filter is a Filter with a Numo::DFloat tensor" do
      bank = Spwf::FilterBank.new(n: 3)
      filt = bank.filters.first
      assert_true(filt.is_a?(Spwf::FilterBank::Filter))
      assert_true(filt.tensor.is_a?(Numo::DFloat))
    end

    test "names and F_0_0/G_0_1/A1_1_1/A2_2_2 tensors match the Python reference (n=3)" do
      bank = Spwf::FilterBank.new(n: 3)
      # Values captured from the Python reference's SPwFFilterBank(n=3).filters.
      assert_equal(
        %w[F_0_0  F_0_3  F_3_0  F_3_3] + # rubocop:disable Layout/SpaceInsideArrayPercentLiteral
        %w[G_0_1  G_0_2  G_3_1  G_3_2  G_1_0  G_2_0  G_1_3  G_2_3] + # rubocop:disable Layout/SpaceInsideArrayPercentLiteral
        %w[A1_1_1 A2_1_1 A1_1_2 A2_1_2 A1_2_1 A2_2_1 A1_2_2 A2_2_2],
        bank.names
      )

      f00 = bank.filters.find { |f| f.name == "F_0_0" }
      assert_equal(
        [[0.03125, 0.09375, 0.09375, 0.03125],
         [0.09375, 0.28125, 0.28125, 0.09375],
         [0.09375, 0.28125, 0.28125, 0.09375],
         [0.03125, 0.09375, 0.09375, 0.03125]],
        f00.tensor.to_a
      )

      # F_0_0 above is compared for equality because its taps are dyadic
      # (1/32, 3/32, 9/32), exact in binary. G_0_1 and A1_1_1 carry a factor
      # of sqrt(3), so their taps are whatever the construction's multiply
      # order rounds to -- the same reason #frequency_response's test below
      # reaches for assert_in_delta. The literals still name the exact
      # doubles this repo produces, and 1e-15 is a few ulp on them: enough
      # that reordering the construction is allowed to move them, far too
      # little for a transposed row or a wrong factor to slip through.
      g01 = bank.filters.find { |f| f.name == "G_0_1" }
      expected_g01 = [
        [0.038273277230987154, 0.038273277230987154, -0.038273277230987154, -0.038273277230987154],
        [0.11481983169296146, 0.11481983169296146, -0.11481983169296146, -0.11481983169296146],
        [0.11481983169296146, 0.11481983169296146, -0.11481983169296146, -0.11481983169296146],
        [0.038273277230987154, 0.038273277230987154, -0.038273277230987154, -0.038273277230987154]
      ]
      assert_in_delta(0.0, (g01.tensor - Numo::DFloat[*expected_g01]).abs.max, 1e-15)

      a111 = bank.filters.find { |f| f.name == "A1_1_1" }
      expected_a111 = [
        [0.0, 0.10825317547305482, 0.10825317547305482, 0.0],
        [-0.10825317547305482, 0.0, 0.21650635094610965, 0.10825317547305482],
        [-0.10825317547305482, -0.21650635094610965, 0.0, 0.10825317547305482],
        [-0.0, -0.10825317547305482, -0.10825317547305482, 0.0]
      ]
      assert_in_delta(0.0, (a111.tensor - Numo::DFloat[*expected_a111]).abs.max, 1e-15)
    end
  end

  sub_test_case "#low_filter and #detail_filters" do
    test "low_filter is F_0_0" do
      bank = Spwf::FilterBank.new(n: 7)
      assert_equal("F_0_0", bank.low_filter.name)
    end

    test "detail_filters excludes F_0_0" do
      bank = Spwf::FilterBank.new(n: 7)
      assert_false(bank.detail_filters.any? { |f| f.name == "F_0_0" })
    end

    test "low_filter and detail_filters partition the whole bank" do
      bank = Spwf::FilterBank.new(n: 7)
      assert_equal(bank.num_filters, 1 + bank.detail_filters.size)
      assert_equal(bank.filters.map(&:name).sort, ([bank.low_filter] + bank.detail_filters).map(&:name).sort)
    end
  end

  sub_test_case "#pinwheel_layout" do
    test "row lengths are [n+1, 2n (x n-1), n+1] and totals num_filters" do
      bank = Spwf::FilterBank.new(n: 5)
      rows = bank.pinwheel_layout
      assert_equal([6, 10, 10, 10, 10, 6], rows.map(&:size))
      assert_equal(bank.num_filters, rows.sum(&:size))
    end

    test "every filter appears exactly once" do
      bank = Spwf::FilterBank.new(n: 5)
      names = bank.pinwheel_layout.flatten.map(&:name)
      assert_equal(bank.names.sort, names.sort)
    end

    test "matches the real Fig.1 ordering for n=5 (literal k,l order, A2 mirrored ascending)" do
      bank = Spwf::FilterBank.new(n: 5)
      rows = bank.pinwheel_layout.map { |row| row.map(&:name) }

      assert_equal(%w[F_5_0 G_4_0 G_3_0 G_2_0 G_1_0 F_0_0], rows[0])
      assert_equal(
        %w[G_5_1 A1_4_1 A1_3_1 A1_2_1 A1_1_1 G_0_1 A2_1_1 A2_2_1 A2_3_1 A2_4_1],
        rows[1]
      )
      assert_equal(%w[F_5_5 G_4_5 G_3_5 G_2_5 G_1_5 F_0_5], rows[5])
    end
  end

  sub_test_case "#as_array" do
    test "stacks all filters into shape (num_filters, taps, taps)" do
      bank = Spwf::FilterBank.new(n: 3)
      arr = bank.as_array
      assert_true(arr.is_a?(Numo::DFloat))
      assert_equal([bank.num_filters, bank.taps, bank.taps], arr.shape)
    end

    test "each slice matches the corresponding filter's tensor, in filters order" do
      bank = Spwf::FilterBank.new(n: 3)
      arr = bank.as_array
      bank.filters.each_with_index do |filt, i|
        assert_equal(filt.tensor.to_a, arr[i, true, true].to_a)
      end
    end
  end

  sub_test_case "zero-padded arrays" do
    test "as_array_padded centers the original taps and zeros elsewhere" do
      bank = Spwf::FilterBank.new(n: 5)
      arr = bank.as_array_padded(11)
      assert_equal([bank.num_filters, 11, 11], arr.shape)

      pad_before = (11 - bank.taps) / 2
      span = pad_before...(pad_before + bank.taps)
      bank.filters.each_with_index do |filt, i|
        assert_equal(filt.tensor.to_a, arr[i, span, span].to_a)
      end

      outside = arr.copy
      outside[true, span, span] = 0
      assert_equal(0.0, outside.sum)
    end

    test "low_array_padded and detail_array_padded split the padded bank" do
      bank = Spwf::FilterBank.new(n: 5)
      low = bank.low_array_padded(11)
      detail = bank.detail_array_padded(11)
      assert_equal([1, 11, 11], low.shape)
      assert_equal([bank.num_filters - 1, 11, 11], detail.shape)
      assert_equal(low.to_a.first, bank.as_array_padded(11)[0, true, true].to_a)
    end

    test "target_taps below current taps raises ArgumentError" do
      bank = Spwf::FilterBank.new(n: 5)
      assert_raise(ArgumentError) { bank.as_array_padded(bank.taps - 1) }
    end

    test "named_array_padded selects and orders an arbitrary filter subset" do
      bank = Spwf::FilterBank.new(n: 5)
      names = %w[G_0_2 F_0_0 G_2_0]
      arr = bank.named_array_padded(names, 11)
      assert_equal([3, 11, 11], arr.shape)

      pad_before = (11 - bank.taps) / 2
      span = pad_before...(pad_before + bank.taps)
      names.each_with_index do |name, i|
        assert_equal(bank.filters.find { |f| f.name == name }.tensor.to_a, arr[i, span, span].to_a)
      end
    end

    test "named_array_padded raises ArgumentError for a name outside the bank" do
      bank = Spwf::FilterBank.new(n: 5)
      assert_raise(ArgumentError) { bank.named_array_padded(["NOT_A_FILTER"], 11) }
    end
  end

  sub_test_case "#frequency_response" do
    test "matches the Python reference for F_0_0 (n=3)" do
      bank = Spwf::FilterBank.new(n: 3)
      f00 = bank.low_filter.tensor
      # Values captured from the Python reference's frequency_response(F_0_0, w).
      assert_equal(Complex(2.0, 0.0), bank.frequency_response(f00, [0.0, 0.0]))
      # assert_in_delta (not assert_equal): these two involve exp/cos/sin,
      # whose last-bit rounding can differ by platform/libm, unlike the
      # w=[0,0] case above which reduces to an exact integer sum.
      h1 = bank.frequency_response(f00, [0.25, 0.1])
      assert_in_delta(0.276153621937, h1.real, 1e-10)
      assert_in_delta(-0.541981999547, h1.imag, 1e-10)
      h2 = bank.frequency_response(f00, [0.3, 0.45])
      assert_in_delta(-0.001099432011, h2.real, 1e-10)
      assert_in_delta(-0.001099432011, h2.imag, 1e-10)
    end

    test "H(0,0) equals c_M for the low-pass filter" do
      bank = Spwf::FilterBank.new(n: 7)
      h0 = bank.frequency_response(bank.low_filter.tensor, [0.0, 0.0])
      assert_in_delta(bank.c_m, h0.real, 1e-10)
      assert_in_delta(0.0, h0.imag, 1e-10)
    end
  end

  sub_test_case "#principal_direction" do
    test "an x-oscillating axis filter (G_1_0, n=3) points along 0 degrees" do
      bank = Spwf::FilterBank.new(n: 3)
      g10 = bank.filters.find { |f| f.name == "G_1_0" }.tensor
      assert_in_delta(0.0, bank.principal_direction(g10), 1e-6)
    end

    test "a y-oscillating axis filter (G_0_1, n=3) points along 90 degrees" do
      bank = Spwf::FilterBank.new(n: 3)
      g01 = bank.filters.find { |f| f.name == "G_0_1" }.tensor
      assert_in_delta(90.0, bank.principal_direction(g01), 1e-6)
    end

    test "a diagonal filter (A1_1_1, n=3) points along 135 degrees" do
      bank = Spwf::FilterBank.new(n: 3)
      a111 = bank.filters.find { |f| f.name == "A1_1_1" }.tensor
      assert_in_delta(135.0, bank.principal_direction(a111), 1e-6)
    end

    test "is stable across grid_size (n=3, A1_1_1)" do
      bank = Spwf::FilterBank.new(n: 3)
      a111 = bank.filters.find { |f| f.name == "A1_1_1" }.tensor
      [32, 64, 128].each do |grid_size|
        assert_in_delta(135.0, bank.principal_direction(a111, grid_size: grid_size), 1e-6)
      end
    end
  end

  sub_test_case "#check_tight_frame" do
    test "matches the Python reference stats (n=3, grid_size=5)" do
      bank = Spwf::FilterBank.new(n: 3)
      stats = bank.check_tight_frame(grid_size: 5)
      # Values captured from the Python reference's check_tight_frame(grid_size=5).
      assert_equal(4, stats[:det_m])
      assert_in_delta(4.0, stats[:mean], 1e-10)
      assert_in_delta(4.0, stats[:min], 1e-10)
      assert_in_delta(4.0, stats[:max], 1e-10)
      assert_in_delta(0.0, stats[:max_abs_error], 1e-10)
    end

    data(
      [3, 7].product(EVERY_MATRIX.values)
            .to_h { |n, matrix| ["n=#{n} #{matrix.name}", { n: n, matrix: matrix }] }
    )
    test "condition (1) holds for every decimation matrix in the paper" do |cell|
      bank = Spwf::FilterBank.new(n: cell[:n], matrix: cell[:matrix])
      stats = bank.check_tight_frame(grid_size: 15)
      assert_in_delta(0.0, stats[:max_abs_error], 1e-10)
    end
  end

  sub_test_case "#check_orthogonality" do
    data(EVERY_MATRIX)
    test "condition (2) holds when n is odd (Theorem 1(i))" do |matrix|
      bank = Spwf::FilterBank.new(n: 7, matrix: matrix)
      stats = bank.check_orthogonality(grid_size: 9)
      assert_in_delta(0.0, stats[:max_abs_error], 1e-10)
    end

    test "condition (2) holds for M_r/M_q but fails for M_h when n is even >= 4 (Theorem 1(ii))" do
      bank_r = Spwf::FilterBank.new(n: 6, matrix: Spwf::DecimationMatrices::RECTANGULAR)
      bank_q = Spwf::FilterBank.new(n: 6, matrix: Spwf::DecimationMatrices::QUINCUNX)
      bank_h = Spwf::FilterBank.new(n: 6, matrix: Spwf::DecimationMatrices::HEXAGONAL)

      assert_in_delta(0.0, bank_r.check_orthogonality(grid_size: 9)[:max_abs_error], 1e-10)
      assert_in_delta(0.0, bank_q.check_orthogonality(grid_size: 9)[:max_abs_error], 1e-10)
      assert_true(bank_h.check_orthogonality(grid_size: 9)[:max_abs_error] > 1e-3)
    end

    data(EVERY_MATRIX)
    test "condition (2) fails when n = 2 (Theorem 1(ii))" do |matrix|
      bank = Spwf::FilterBank.new(n: 2, matrix: matrix)
      stats = bank.check_orthogonality(grid_size: 9)
      assert_true(stats[:max_abs_error] > 0.1)
    end

    test "num_shifts equals matrix.nonzero_lattice_points.size" do
      bank = Spwf::FilterBank.new(n: 3, matrix: Spwf::DecimationMatrices::HEXAGONAL)
      assert_equal(3, bank.check_orthogonality(grid_size: 5)[:num_shifts])
    end
  end

  sub_test_case "#check_tight_frame_spatial" do
    test "max_rel_error is negligible (Parseval identity holds exactly)" do
      bank = Spwf::FilterBank.new(n: 3)
      stats = bank.check_tight_frame_spatial(size: 32, trials: 3, seed: 0)
      assert_equal(4, stats[:det_m])
      assert_in_delta(0.0, stats[:max_rel_error], 1e-9)
    end

    test "is reproducible for a given seed" do
      bank = Spwf::FilterBank.new(n: 3)
      first = bank.check_tight_frame_spatial(size: 16, trials: 2, seed: 42)
      second = bank.check_tight_frame_spatial(size: 16, trials: 2, seed: 42)
      assert_equal(first, second)
    end
  end
end
