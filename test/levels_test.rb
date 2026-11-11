# frozen_string_literal: true

require "test_helper"
require_relative "levels_correlate"

class SpwfLevelsTest < Test::Unit::TestCase
  N = 5

  sub_test_case ".effective_kernel" do
    test "level 1 is the tensor itself at offsets nu_range" do
      pair = Spwf::QuadraturePair.quadrature_pair_2d_full(N, 2, 3)
      kernel, origin = Spwf::Levels.effective_kernel(pair.p, 1, n: N)
      assert_equal(Spwf::QuadraturePair.nu_range(N).min, origin)
      assert_equal(pair.p.to_a, kernel.to_a)
    end

    test "correlating with it matches Spwf::Mogmra#decompose away from the border, levels 1-3" do
      bank = Spwf::FilterBank.new(n: N)
      size = 96
      Numo::NArray.srand(3)
      image = Numo::DFloat.new(size, size).rand # [y, x]
      stages = Spwf::Mogmra.new(bank: bank, size: [size, size]).decompose(image.transpose.dup, level: 3)
      stages.each_with_index do |outputs, j|
        level = j + 1
        bank.filters.each do |filter|
          effective = Spwf::Levels.effective_kernel(filter.tensor, level, n: N)
          border = effective[0].shape[0] + 1
          inner = border...(size - border)
          mine = LevelsCorrelate.correlate(image, effective)[inner, inner]
          theirs = outputs[filter.name].transpose[inner, inner]
          assert_in_delta(0.0, (mine - theirs).abs.max, 1e-12, "#{filter.name} level #{level}")
        end
      end
    end

    test "raises ArgumentError for a non-positive level" do
      pair = Spwf::QuadraturePair.quadrature_pair_2d_full(N, 1, 1)
      assert_raise(ArgumentError) { Spwf::Levels.effective_kernel(pair.p, 0, n: N) }
    end
  end

  sub_test_case ".norm" do
    test "is the L2 norm of the effective kernel" do
      pair = Spwf::QuadraturePair.quadrature_pair_2d_full(N, 2, 3)
      kernel, = Spwf::Levels.effective_kernel(pair.p, 3, n: N)
      assert_in_delta(Math.sqrt((kernel**2).sum), Spwf::Levels.norm(pair.p, 3, n: N), 1e-15)
    end
  end

  sub_test_case ".position" do
    test "level 1 is the identity in both modes" do
      assert_equal(7.0, Spwf::Levels.position(7, 1, decimate: true))
      assert_equal(7.0, Spwf::Levels.position(7, 1, decimate: false))
    end

    test "pyramid index m is a trous index m * 2^(j-1), shifted by the low-passes' half pixels" do
      assert_equal((5 * 4) + 1.5, Spwf::Levels.position(5, 3, decimate: true))
      assert_equal(Spwf::Levels.position(5 * 4, 3, decimate: false), Spwf::Levels.position(5, 3, decimate: true))
    end
  end
end
