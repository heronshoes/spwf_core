# frozen_string_literal: true

require "test_helper"
require "spwf/torch"

class TorchChannelSumsTest < Test::Unit::TestCase
  N = 5

  # 32 pairs (64 filters), whose equal sum has 25.
  def pairs
    @pairs ||= (1...N).to_a.product((1...N).to_a, [false, true]).map do |k, l, mirror|
      Spwf::QuadraturePair.quadrature_pair_2d_full(N, k, l, mirror: mirror)
    end
  end

  def frames(count = 7, height = 48, width = 52)
    Numo::NArray.srand(1)
    Numo::DFloat.new(count, height, width).rand
  end

  def weights
    @weights ||= begin
      random = Random.new(2)
      %i[c d e f].to_h { |name| [name, Array.new(pairs.size) { (random.rand * 2) - 1 }] }
    end
  end

  def bank(**) = Spwf::TorchMotionEnergy.new(pairs, taus: [0.5, 2.0], normalize: true, **)

  def numo(tensor) = Numo::DFloat.cast(tensor.cpu.numo)

  # values (T, P, h, w) weighted and summed over the pairs.
  def pooled(values, weight) = (numo(values) * Numo::DFloat.cast(weight).reshape(1, pairs.size, 1, 1)).sum(axis: 1)

  # scale: of the values summed (weights of both signs cancel).
  def assert_near(expected, found, scale, message)
    assert_equal(expected.shape, found.shape, message)
    assert_operator((expected - found).abs.max, :<, 1e-5 * scale, message)
  end

  # Every map of sums against the values of push, for both taus.
  # rubocop:disable-next Metrics/MethodLength
  def assert_sums_of_push(bank, sum, opponent, batch)
    sums = Spwf::TorchChannelSums.new(bank, sum: sum, opponent: opponent)
    expected = bank.stream(init: :first_frame).push(frames)
    stream = bank.stream(init: :first_frame)
    chunks = [0...4, 4...7].map { |chunk| stream.responses(frames[chunk, true, true].dup) }
    bank.taus.each do |tau|
      maps = chunks.map { |chunk| sums.maps(*chunk[tau], batch: batch) }
      { sum: sum, opponent: opponent }.each do |key, named|
        named.each do |name, weight|
          found = Numo::DFloat.concatenate(maps.map { |map| numo(map[name]) })
          assert_near(pooled(expected[tau][key], weight), found, numo(expected[tau][:sum]).sum(axis: 1).max, name.to_s)
        end
      end
    end
  end

  data("pyramid, level 1" => [1, true], "pyramid, level 3" => [3, true], "a trous, level 2" => [2, false])
  test "#maps is the values of push weighted and summed" do |(level, decimate)|
    bank = bank(level: level, decimate: decimate)
    assert_sums_of_push(bank, { a: [1.0] * pairs.size }, {}, nil)
    assert_sums_of_push(bank, { a: [1.0] * pairs.size, c: weights[:c] }, { d: weights[:d] }, 3)
    # so many that the filters of the pairs are fewer
    assert_sums_of_push(bank, weights, weights.transform_keys { |name| :"o#{name}" }, 3)
  end

  test "CUDA gives the values of push too" do
    omit("CUDA is not available") unless Torch::CUDA.available?

    bank = bank(level: 2, device: "cuda")
    assert_sums_of_push(bank, { a: [1.0] * pairs.size }, { d: weights[:d] }, 3)
    assert_sums_of_push(bank, weights.slice(:c, :d), {}, nil)
  end

  data("pyramid" => true, "a trous" => false)
  test "#at is #maps at the places, at the borders too" do |decimate|
    devices = Torch::CUDA.available? ? %w[cpu cuda] : %w[cpu]
    devices.each do |device|
      bank = bank(level: 3, decimate: decimate, device: device)
      sums = Spwf::TorchChannelSums.new(bank, sum: { a: [1.0] * pairs.size, c: weights[:c] },
                                              opponent: { d: weights[:d] })
      fast, slow = bank.stream.responses(frames)[2.0]
      _, height, width = fast.shape
      places = [[0, 0, 0], [3, height - 1, width - 1], [6, 0, width - 1], [6, height - 1, 0], [2, 5, 7]]
      maps = sums.maps(fast, slow)
      sums.at(fast, slow, places).each do |name, values|
        expected = Numo::DFloat.cast(places.map { |t, y, x| maps[name][t, y, x].item })
        assert_near(expected, numo(values), maps[:a].max.item, name.to_s)
      end
      assert_equal([0], sums.at(fast, slow, [])[:a].shape)
    end
  end

  test "#num_filters: fewer for one sum, and never more than the pairs have" do
    count = ->(**options) { Spwf::TorchChannelSums.new(bank, **options).num_filters }
    assert_equal(25, count.call(sum: { a: [1.0] * pairs.size }))
    assert_equal(64, count.call(sum: weights))
  end

  test "weights of zero give zeros" do
    zeros = [0.0] * pairs.size
    sums = Spwf::TorchChannelSums.new(bank, sum: { a: zeros }, opponent: { b: zeros })
    fast, slow = bank.stream.responses(frames)[0.5]
    assert_equal([0.0, 0.0], sums.maps(fast, slow).values.map { |map| map.abs.max.item })
    assert_equal([[0.0], [0.0]], sums.at(fast, slow, [[0, 1, 2]]).values.map(&:to_a))
  end

  test "raises for no sums, a name used twice, and places or responses that do not fit" do
    ones = [1.0] * pairs.size
    assert_raise(ArgumentError) { Spwf::TorchChannelSums.new(bank) }
    assert_raise(ArgumentError) { Spwf::TorchChannelSums.new(bank, sum: { a: ones }, opponent: { a: ones }) }
    sums = Spwf::TorchChannelSums.new(bank, sum: { a: ones })
    fast, slow = bank.stream.responses(frames)[0.5]
    assert_raise(IndexError) { sums.at(fast, slow, [[7, 0, 0]]) }
    assert_raise(IndexError) { sums.at(fast, slow, [[0, -1, 0]]) }
    assert_raise(ArgumentError) { sums.maps(fast, slow[0...3]) }
  end
end
