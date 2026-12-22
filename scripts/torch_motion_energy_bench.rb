# frozen_string_literal: true

# Speed of Spwf::TorchMotionEnergy on full-HD video:
# all 48 SPwF n=5 pairs but F, level 3 (tau 0.5, 2) and level 4 (tau 0.5),
# normalized, init: :first_frame.
#
#   SPWF_WITH_TORCH=1 bundle exec ruby -Ilib scripts/torch_motion_energy_bench.rb [pyramid|atrous] [BATCH] [CHUNKS]
#
# Each chunk is 10 random frames (1920x1080) already on the device; the
# block sums opponent and sum over the pairs (a stand-in for the consumer's
# maps). Prints the seconds per chunk (the first is warm-up) and the peak
# GPU memory nvidia-smi saw, minus the use before the run (the caching
# allocator's reserve, not only live tensors: torch-rb 0.26 has no memory
# statistics; other processes' use counts too).
require "spwf/torch"

mode = ARGV[0] || "pyramid"
batch = ARGV[1]&.to_i
chunks = (ARGV[2] || 4).to_i
device = Torch::CUDA.available? ? "cuda" : "cpu"
n = 5

pairs = (1...n).to_a.product((1...n).to_a, [false, true]).map do |k, l, mirror|
  Spwf::QuadraturePair.quadrature_pair_2d_full(n, k, l, mirror: mirror)
end
pairs += [0, n].product((1...n).to_a, %i[x y]).map do |edge, l, axis|
  Spwf::QuadraturePair.quadrature_pair_lambda_g(n, edge, l, osc_axis: axis)
end

banks = { 3 => [0.5, 2.0], 4 => [0.5] }.map do |level, taus|
  Spwf::TorchMotionEnergy.new(pairs, level: level, taus: taus, normalize: true,
                                     decimate: mode == "pyramid", device: device)
end
streams = banks.map { |bank| bank.stream(init: :first_frame) }

# WSL's nvidia-smi does not list processes, so: the whole GPU's use, minus
# what it used before this process touched it.
def gpu_used = `nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits`.to_i

baseline = gpu_used
peak = 0
watcher = Thread.new do
  loop do
    peak = [peak, gpu_used - baseline].max
    sleep 0.05
  end
end

Torch.manual_seed(0)
chunks.times do |i|
  frames = Torch.rand(10, 1080, 1920, device: device)
  frames.sum.item
  started = Process.clock_gettime(Process::CLOCK_MONOTONIC)
  total = Torch.zeros(1, device: device)
  streams.each do |stream|
    stream.push(frames, batch: batch) do |_tau, _range, opponent, sum|
      total += opponent.sum(1).sum + sum.sum(1).sum
    end
  end
  total.item
  elapsed = Process.clock_gettime(Process::CLOCK_MONOTONIC) - started
  puts format("%<mode>s batch %<batch>s chunk %<chunk>d: %<seconds>.3f s",
              mode: mode, batch: batch || "all", chunk: i, seconds: elapsed)
end
watcher.kill
puts "peak GPU memory (nvidia-smi, over the baseline): #{peak} MiB" if device == "cuda"
