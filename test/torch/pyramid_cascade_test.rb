# frozen_string_literal: true

require "test_helper"
require "spwf/torch"

class PyramidCascadeTest < Test::Unit::TestCase
  sub_test_case ".new" do
    test "raises ArgumentError for an invalid max_order" do
      assert_raise(ArgumentError) { Spwf::PyramidCascade.new(in_channels: 3, j: 2, degree: 5, max_order: 3) }
    end

    test "raises ArgumentError for an invalid rectify" do
      assert_raise(ArgumentError) { Spwf::PyramidCascade.new(in_channels: 3, j: 2, degree: 5, rectify: :relu) }
    end
  end

  sub_test_case "#call" do
    data(
      Spwf::PyramidCascade::RECTIFIERS.product([1, 2])
        .to_h { |rectify, max_order| ["#{rectify} order #{max_order}", { rectify: rectify, max_order: max_order }] }
    )
    test "output channel count matches out_channels" do |cell|
      cascade = Spwf::PyramidCascade.new(in_channels: 3, j: 3, degree: 5, max_order: cell[:max_order],
                                         rectify: cell[:rectify])
      y = cascade.call(Torch.randn(2, 3, 64, 64))
      assert_equal(cascade.out_channels, y.shape[1])
    end

    test "order-1 coefficient energy decays with pyramid depth" do
      Torch.manual_seed(0)
      x = Torch.randn(4, 3, 128, 128)
      x /= x.norm
      cascade = Spwf::PyramidCascade.new(in_channels: 3, j: 4, degree: 5, max_order: 1)
      cur = x
      energies = cascade.j.times.map do
        band = cascade.send(:detail, cur).abs
        cur = cascade.send(:low, cur)
        (band**2).sum.item
      end
      energies.each_cons(2) { |earlier, later| assert_operator(earlier, :>=, later) }
    end
  end

  sub_test_case "#out_channels" do
    test "formula matches the forward pass for order 1" do
      c = 3
      levels = 3
      cascade = Spwf::PyramidCascade.new(in_channels: c, j: levels, degree: 5, max_order: 1)
      expected = c + (levels * cascade.send(:num_detail) * c)
      assert_equal(expected, cascade.out_channels)
    end

    test "relu_pair doubles order 1 and squares the factor at order 2" do
      counts = lambda do |rectify|
        one = Spwf::PyramidCascade.new(in_channels: 3, j: 3, degree: 5, max_order: 1, rectify: rectify).out_channels
        two = Spwf::PyramidCascade.new(in_channels: 3, j: 3, degree: 5, max_order: 2, rectify: rectify).out_channels
        [one - 3, two - one] # (order 1, order 2); order 0 is never rectified
      end
      o1_abs, o2_abs = counts.call(:abs)
      o1_pair, o2_pair = counts.call(:relu_pair)
      assert_equal(2 * o1_abs, o1_pair)
      assert_equal(4 * o2_abs, o2_pair)
    end
  end

  sub_test_case "rho = :relu_pair (gen2.1 sec.2.1(3))" do
    test "splits the band into a nonnegative sign pair that recovers |x| and x" do
      cascade = Spwf::PyramidCascade.new(in_channels: 3, j: 1, degree: 5, max_order: 1, rectify: :relu_pair)
      raw = cascade.send(:detail, Torch.randn(2, 3, 32, 32))
      pair = cascade.send(:rho, raw)

      assert_equal(2 * raw.shape[1], pair.shape[1])
      assert(pair.ge(0).all.item)

      split = pair.reshape([raw.shape[0], raw.shape[1], 2, raw.shape[2], raw.shape[3]])
      assert(Torch.allclose(split.select(2, 0) + split.select(2, 1), raw.abs, atol: 1e-6))
      assert(Torch.allclose(split.select(2, 0) - split.select(2, 1), raw, atol: 1e-6))
    end

    test "agrees with :abs after summing the sign pair back together" do
      x = Torch.randn(2, 2, 64, 64)
      y_abs = Spwf::PyramidCascade.new(in_channels: 2, j: 3, degree: 5, max_order: 1, rectify: :abs).call(x)
      y_pair = Spwf::PyramidCascade.new(in_channels: 2, j: 3, degree: 5, max_order: 1, rectify: :relu_pair).call(x)

      n_order1 = y_abs.shape[1] - 2 # order 0 (in_channels=2) is the tail
      pair_order1 = y_pair.narrow(1, 0, 2 * n_order1).reshape([2, n_order1, 2, y_abs.shape[2], y_abs.shape[3]])
      summed = pair_order1.select(2, 0) + pair_order1.select(2, 1)
      assert(Torch.allclose(summed, y_abs.narrow(1, 0, n_order1), atol: 1e-5))

      order0_pair = y_pair.narrow(1, 2 * n_order1, y_pair.shape[1] - (2 * n_order1))
      assert(Torch.allclose(order0_pair, y_abs.narrow(1, n_order1, y_abs.shape[1] - n_order1), atol: 1e-6))
    end
  end

  sub_test_case "order-2 channel-count regression" do
    test "the second detail conv's groups come from the band's own channel count" do
      cascade = Spwf::PyramidCascade.new(in_channels: 3, j: 2, degree: 5, max_order: 2)
      band = cascade.send(:detail, Torch.randn(2, 3, 32, 32)).abs
      band2 = cascade.send(:detail2, band)
      assert_equal(band.shape[1] * cascade.send(:num_detail2), band2.shape[1])
    end
  end
end
