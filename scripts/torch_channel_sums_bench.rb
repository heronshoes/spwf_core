# frozen_string_literal: true

# Speed of Spwf::TorchChannelSums against weighting and summing what
# TorchMotionEnergy#push gives, on level-3 and level-4 frames of full-HD
# video (480x270 and 240x135), 48 pairs, 2 frames at a time.
#
#   SPWF_WITH_TORCH=1 bundle exec ruby -Ilib scripts/torch_channel_sums_bench.rb [DEVICE] [REPEATS]
#
# Prints the median ms per frame (after the low-passes; the temporal filters
# included) and the largest difference relative to the largest value.
require "spwf/torch"

DEVICE = ARGV[0] || (Torch::CUDA.available? ? "cuda" : "cpu")
REPEATS = (ARGV[1] || (DEVICE == "cpu" ? 5 : 50)).to_i
FRAMES = 2
n = 5
pairs = (1...n).to_a.product((1...n).to_a, [false, true]).map do |k, l, mirror|
  Spwf::QuadraturePair.quadrature_pair_2d_full(n, k, l, mirror: mirror)
end
pairs += [0, n].product((1...n).to_a, %i[x y]).map do |edge, l, axis|
  Spwf::QuadraturePair.quadrature_pair_lambda_g(n, edge, l, osc_axis: axis)
end

# The end of the work queued on the device, by reading a value back.
def finish(maps) = maps.sum { |map| map.flatten[0].item }

def median_ms
  times = Array.new(REPEATS + 3) do
    started = Process.clock_gettime(Process::CLOCK_MONOTONIC)
    finish(yield)
    (Process.clock_gettime(Process::CLOCK_MONOTONIC) - started) * 1000 / FRAMES
  end
  times.drop(3).sort[REPEATS / 2]
end

def relative(expected, found) = (expected - found).abs.max.item / expected.abs.max.item

random = Random.new(1)
ones = [1.0] * pairs.size
a, b, c = Array.new(3) { Array.new(pairs.size) { (random.rand * 2) - 1 } }
cases = { "one sum" => [3, { s: ones }, {}],
          "one sum, signed weights" => [3, { a: a }, {}],
          "two sums" => [3, { s: ones, a: a }, {}],
          "three sums" => [3, { a: a, b: b, c: c }, {}],
          "one opponent" => [3, {}, { a: a }],
          "a sum and two opponents" => [4, { s: ones }, { a: a, b: b }] }

Torch.manual_seed(0)
cases.each do |name, (level, sum, opponent)|
  bank = Spwf::TorchMotionEnergy.new(pairs, level: level, taus: [0.5], normalize: true, device: DEVICE)
  frames = Torch.rand(FRAMES, 1080 / (2**(level - 1)), 1920 / (2**(level - 1)), device: DEVICE)
  sums = Spwf::TorchChannelSums.new(bank, sum: sum, opponent: opponent)
  matrices = [opponent, sum].map { |list| Torch.tensor(list.values, dtype: :float32, device: DEVICE) if list.any? }
  by_pairs = lambda do |stream|
    maps = []
    stream.push(frames, from_level: level) do |_tau, _range, *values|
      values.zip(matrices).each do |value, matrix|
        maps << matrix.matmul(value.flatten(2)).view(FRAMES, -1, *frames.shape[1..]).transpose(0, 1) if matrix
      end
    end
    maps.reverse.flat_map { |map| map.unbind(0) }
  end
  pooled = ->(stream) { sums.maps(*stream.responses(frames, from_level: level)[0.5]).values }
  places = Array.new(200) { [random.rand(FRAMES), random.rand(frames.shape[1]), random.rand(frames.shape[2])] }
  at = ->(stream) { sums.at(*stream.responses(frames, from_level: level)[0.5], places).values }
  old, new, few = [by_pairs, pooled, at].map do |way|
    stream = bank.stream(init: :first_frame)
    median_ms { way.call(stream) }
  end
  difference = relative(*[by_pairs, pooled].map { |way| Torch.stack(way.call(bank.stream)) })
  puts format("%<name>-24s filters %<filters>3d  by pairs %<old>8.3f  maps %<new>8.3f (%<gain>4.1fx)  " \
              "at 200 places %<few>7.3f  difference %<difference>.1e",
              name: name, filters: sums.num_filters, old: old, new: new, gain: old / new, few: few,
              difference: difference)
end
