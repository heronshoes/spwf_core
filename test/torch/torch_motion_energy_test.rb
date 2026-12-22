# frozen_string_literal: true

require "test_helper"
require_relative "../levels_correlate"
require "spwf/torch"

class TorchMotionEnergyTest < Test::Unit::TestCase
  N = 5

  def pairs
    [Spwf::QuadraturePair.quadrature_pair_2d_full(N, 2, 3),
     Spwf::QuadraturePair.quadrature_pair_2d_full(N, 1, 4, mirror: true),
     Spwf::QuadraturePair.quadrature_pair_lambda_g(N, 0, 2, osc_axis: :x),
     Spwf::QuadraturePair.quadrature_pair_lambda_g(N, 5, 3, osc_axis: :y)]
  end

  def frames(count = 17, height = 40, width = 44, seed: 1)
    Numo::NArray.srand(seed)
    Numo::DFloat.new(count, height, width).rand
  end

  def numo(tensor) = Numo::DFloat.cast(tensor.cpu.numo)

  def relative(mine, theirs) = (mine - theirs).abs.max / theirs.abs.max

  # Spwf::MotionEnergy's opponent and preferred + opposite for one pair,
  # pushed in the given chunks.
  def reference(pair, tau, video, chunks, init)
    stream = numo_energy(pair, tau).stream(init: init)
    outs = chunks.map { |chunk| stream.push(video[chunk, true, true].dup) }
    [Numo::DFloat.concatenate(outs.map { |out| out[:opponent] }),
     Numo::DFloat.concatenate(outs.map { |out| out[:preferred] + out[:opposite] })]
  end

  def numo_energy(pair, tau)
    Spwf::MotionEnergy.new(spatial: pair, fast: Spwf::GammaCascadeFilter.new(n: 3, tau: tau, dt: 1.0),
                           slow: Spwf::GammaCascadeFilter.new(n: 5, tau: tau, dt: 1.0))
  end

  sub_test_case "level 1" do
    data("pyramid, zero" => [true, :zero], "pyramid, first_frame" => [true, :first_frame],
         "a trous, zero" => [false, :zero], "a trous, first_frame" => [false, :first_frame])
    test "matches Spwf::MotionEnergy for every pair and tau, chunked differently" do |(decimate, init)|
      video = frames
      taus = [0.5, 2.0]
      bank = Spwf::TorchMotionEnergy.new(pairs, taus: taus, decimate: decimate)
      stream = bank.stream(init: init)
      outs = [0...9, 9...17].map { |chunk| stream.push(video[chunk, true, true].dup, batch: 4) }
      taus.each do |tau|
        opponent = Numo::DFloat.concatenate(outs.map { |out| numo(out[tau][:opponent]) })
        sum = Numo::DFloat.concatenate(outs.map { |out| numo(out[tau][:sum]) })
        pairs.each_with_index do |pair, c|
          ref_opponent, ref_sum = reference(pair, tau, video, [0...5, 5...6, 6...17], init)
          assert_operator(relative(opponent[true, c, true, true], ref_opponent), :<, 1e-5, "#{pair.name} tau #{tau}")
          assert_operator(relative(sum[true, c, true, true], ref_sum), :<, 1e-5, "#{pair.name} tau #{tau}")
        end
      end
    end
  end

  sub_test_case "#push" do
    data("pyramid" => true, "a trous" => false)
    # Up to float32 rounding, not bit for bit: a block of frames is one
    # matrix product (Temporal), so the block sizes set the rounding. Each
    # is within 1e-5 of the float64 result, which is closer than the
    # stage-by-stage recurrence came (1.4e-5).
    test "chunk and batch sizes do not change the result" do |decimate|
      video = frames
      bank = Spwf::TorchMotionEnergy.new(pairs, level: 3, taus: [1.0], decimate: decimate)
      whole = bank.stream(init: :first_frame).push(video)[1.0]
      stream = bank.stream(init: :first_frame)
      parts = [0...1, 1...8, 8...17].map { |chunk| stream.push(video[chunk, true, true].dup, batch: 3)[1.0] }
      %i[opponent sum].each do |key|
        pieces = Numo::DFloat.concatenate(parts.map { |part| numo(part[key]) })
        assert_operator(relative(pieces, numo(whole[key])), :<, 2e-5, key.to_s)
      end
    end

    test "with a block, yields each batch's range and returns nil" do
      bank = Spwf::TorchMotionEnergy.new(pairs, level: 2, taus: [0.5, 2.0])
      whole = bank.stream.push(frames)
      seen = []
      result = bank.stream.push(frames, batch: 7) do |tau, range, opponent, sum|
        seen << [tau, range]
        assert_equal([range.size, pairs.size, 20, 22], opponent.shape)
        assert_operator(relative(numo(sum), numo(whole[tau][:sum][range])), :<, 1e-6)
      end
      assert_nil(result)
      assert_equal([[0.5, 0...7], [2.0, 0...7], [0.5, 7...14], [2.0, 7...14], [0.5, 14...17], [2.0, 14...17]], seen)
    end

    test "takes a Torch::Tensor as well as Numo" do
      video = frames
      bank = Spwf::TorchMotionEnergy.new(pairs, taus: [1.0])
      from_numo = bank.stream.push(video)[1.0][:sum]
      from_torch = bank.stream.push(Torch.from_numo(video))[1.0][:sum]
      assert_equal(0.0, (from_numo - from_torch).abs.max.item)
    end

    data("pyramid" => true, "a trous" => false)
    test "from_level: a finer bank's reduced frames give the same result as the full ones" do |decimate|
      video = frames(6, 48, 52)
      fine = Spwf::TorchMotionEnergy.new(pairs, level: 2, taus: [1.0], decimate: decimate)
      coarse = Spwf::TorchMotionEnergy.new(pairs, level: 3, taus: [1.0], decimate: decimate)
      reduced = fine.reduce(video)
      assert_equal(0.0, (coarse.reduce(reduced, from_level: 2) - coarse.reduce(video)).abs.max.item)
      full = coarse.stream.push(video)[1.0]
      shared = coarse.stream.push(reduced, from_level: 2)[1.0]
      assert_equal(0.0, (shared[:sum] - full[:sum]).abs.max.item)
      same = coarse.stream.push(coarse.reduce(video), from_level: 3)[1.0]
      assert_equal(0.0, (same[:opponent] - full[:opponent]).abs.max.item)
    end

    test "from_level: above the bank's level raises ArgumentError" do
      bank = Spwf::TorchMotionEnergy.new(pairs, level: 2, taus: [1.0])
      assert_raise(ArgumentError) { bank.reduce(frames(2, 16, 16), from_level: 3) }
      assert_raise(ArgumentError) { bank.stream.push(frames(2, 16, 16), from_level: 0) }
    end

    test "collect_garbage: k runs a minor GC after every k-th batch and tau" do
      video = frames(6, 16, 16)
      { true => 6, false => 0, 4 => 1 }.each do |setting, expected|
        bank = Spwf::TorchMotionEnergy.new(pairs, taus: [0.5, 1.0], collect_garbage: setting)
        stream = bank.stream
        # GC.disable stops the automatic runs; an explicit GC.start still runs.
        was_disabled = GC.disable
        before = GC.count
        stream.push(video, batch: 2) { nil }
        assert_equal(expected, GC.count - before, setting.inspect)
      ensure
        GC.enable unless was_disabled
      end
    end

    test "raises ArgumentError when the frame shape changes mid-stream" do
      stream = Spwf::TorchMotionEnergy.new(pairs, taus: [1.0]).stream
      stream.push(frames(3, 16, 16))
      assert_raise(ArgumentError) { stream.push(frames(3, 16, 18)) }
    end
  end

  sub_test_case "levels" do
    data("level 2" => 2, "level 3" => 3)
    test "the a trous responses correlate the effective kernels (Spwf::Levels), away from the border" do |level|
      # Near the border they differ: each low-pass stage zero-pads its own
      # input, whereas the composed kernel sees only the frame's zeros.
      video = frames(1, 96, 104)
      bank = Spwf::TorchMotionEnergy.new(pairs, level: level, taus: [1.0], decimate: false)
      reduced = bank.reduce(video)
      opponent, sum = bank.energy(reduced, Torch.zeros_like(reduced)) # slow = 0: sum = 2 (fe^2 + fo^2)
      assert_equal(0.0, opponent.abs.max.item)
      image = video[0, true, true]
      pairs.each_with_index do |pair, c|
        fe, fo = [pair.p, pair.q].map do |tensor|
          LevelsCorrelate.correlate(image, Spwf::Levels.effective_kernel(tensor, level, n: N))
        end
        expected = ((fe**2) + (fo**2)) * 2
        border = Spwf::Levels.effective_kernel(pair.p, level, n: N)[0].shape[0]
        rows = border...(96 - border)
        cols = border...(104 - border)
        assert_operator(relative(numo(sum[0, c])[rows, cols], expected[rows, cols]), :<, 1e-5, pair.name)
      end
    end

    data("level 2" => 2, "level 3" => 3)
    test "the pyramid samples the a trous responses at multiples of 2^(j-1), away from the border" do |level|
      video = frames(9, 64, 72)
      step = 2**(level - 1)
      results = [true, false].to_h do |decimate|
        bank = Spwf::TorchMotionEnergy.new(pairs, level: level, taus: [1.0], normalize: true, decimate: decimate)
        [decimate, bank.stream(init: :first_frame).push(video)[1.0]]
      end
      border = 4 * step
      %i[opponent sum].each do |key|
        coarse = numo(results[true][key])
        fine = numo(results[false][key])
        rows = (border / step)...((64 - border) / step)
        cols = (border / step)...((72 - border) / step)
        sampled = fine[true, true, rows.map { |row| row * step }, cols.map { |col| col * step }]
        assert_operator(relative(coarse[true, true, rows, cols], sampled), :<, 1e-5, key.to_s)
      end
    end

    test "normalize: divides each pair by its level's effective norm (energies by its square)" do
      video = frames(5, 32, 32)
      plain = Spwf::TorchMotionEnergy.new(pairs, level: 2, taus: [1.0]).stream.push(video)[1.0][:sum]
      normal = Spwf::TorchMotionEnergy.new(pairs, level: 2, taus: [1.0], normalize: true).stream.push(video)[1.0][:sum]
      pairs.each_with_index do |pair, c|
        norm = Spwf::Levels.norm(pair.p, 2, n: N)
        scaled = numo(normal)[true, c, true, true] * (norm**2)
        assert_operator(relative(scaled, numo(plain)[true, c, true, true]), :<, 1e-5, pair.name)
      end
    end

    test "#position is Spwf::Levels.position for the bank's level and mode" do
      bank = Spwf::TorchMotionEnergy.new(pairs, level: 3, taus: [1.0])
      assert_equal(Spwf::Levels.position(5, 3, decimate: true), bank.position(5))
    end
  end

  sub_test_case "devices" do
    # The norm over dims that are not contiguous is tens of times slower on
    # the CPU, with the same values: only the call itself tells them apart.
    test "the sum of squares on the CPU does not take LibTorch's norm, and equals it" do
      bank = Spwf::TorchMotionEnergy.new(pairs, taus: [1.0])
      parts = bank.send(:pair_responses, bank.to_tensor(frames(4, 24, 28)))
      expected = parts.norm(2, [0, 2]).square
      parts.define_singleton_method(:norm) { |*| raise "norm called on the CPU" }
      responses = [0, 1].product([0, 1]).map { |time, space| parts[time, 0.., space] }
      sum = bank.send(:sum_of_squares, parts, responses)
      assert_operator(relative(numo(sum), numo(expected)), :<, 1e-6)
    end

    test "CUDA gives the CPU result up to float32 rounding" do
      omit("CUDA is not available") unless Torch::CUDA.available?

      video = frames
      results = %w[cpu cuda].map do |device|
        bank = Spwf::TorchMotionEnergy.new(pairs, level: 2, taus: [0.5], normalize: true, device: device)
        bank.stream(init: :first_frame).push(video)[0.5]
      end
      %i[opponent sum].each do |key|
        assert_operator(relative(numo(results[1][key]), numo(results[0][key])), :<, 1e-5, key.to_s)
      end
    end
  end

  sub_test_case ".new" do
    test "raises ArgumentError for invalid arguments" do
      assert_raise(ArgumentError) { Spwf::TorchMotionEnergy.new([], taus: [1.0]) }
      assert_raise(ArgumentError) { Spwf::TorchMotionEnergy.new(pairs, taus: []) }
      assert_raise(ArgumentError) { Spwf::TorchMotionEnergy.new(pairs, taus: [0.0]) }
      assert_raise(ArgumentError) { Spwf::TorchMotionEnergy.new(pairs, taus: [1.0], level: 0) }
      assert_raise(ArgumentError) { Spwf::TorchMotionEnergy.new(pairs, taus: [1.0]).stream(init: :last) }
      assert_raise(ArgumentError) { Spwf::TorchMotionEnergy.new(pairs, taus: [1.0], collect_garbage: 0) }
    end
  end
end
