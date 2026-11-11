# frozen_string_literal: true

require "torch"
require_relative "levels"
require_relative "validate"
require_relative "quadrature_pair"

module Spwf
  # Spwf::MotionEnergy for a whole set of quadrature pairs at once, on Torch
  # (e.g. CUDA), at one level of the SPwF multiresolution analysis
  # (Spwf::Levels), for one or more temporal time constants.
  #
  #   bank = Spwf::TorchMotionEnergy.new(pairs, level: 3, taus: [0.5, 2.0],
  #                                      normalize: true, decimate: true, device: "cuda")
  #   stream = bank.stream(init: :first_frame)
  #   stream.push(frames, batch: 10) do |tau, range, opponent, sum|
  #     # opponent, sum: (range.size, P, h, w) for frames[range]
  #   end
  #   stream.push(frames) # => { tau => { opponent: (T, P, h, w), sum: (T, P, h, w) } }
  #
  # Per pair (p, q), as Spwf::MotionEnergy::Stream does: fe, fo are the
  # fast temporal responses of p and q, se, so the slow ones, and
  #   opponent = preferred - opposite = 4 (fe so - fo se)
  #   sum      = preferred + opposite = 2 (fe^2 + fo^2 + se^2 + so^2)
  # (the same values as Spwf::MotionEnergy's difference and sum of
  # (fe +- so)^2 + (fo -+ se)^2, without the float32 cancellation of the
  # difference of two large squares).
  #
  # The spatial operations (correlations, zeros outside the frame, and the
  # pyramid's decimation) and the temporal filters (causal, per pixel) are
  # all linear and commute, and so do their steady states (init:
  # :first_frame). So the temporal filters run first, on the single-channel
  # low-passed frames, and only their outputs go through the pairs: the
  # state is (stages x one image) per tau, not one per pair channel. The
  # fast (n = fast_n) and slow (n = slow_n) GammaCascadeFilters of a tau
  # share their leaky-integrator stages, so one cascade of
  # max(fast_n, slow_n) + 3 stages serves both.
  #
  # decimate: true is the pyramid (h, w = ceil(H / 2^(j-1)), ...), false the
  # a trous decomposition at full resolution (Spwf::Mogmra's level j, with
  # zeros outside the frame instead of a cyclic one). Levels.position maps
  # an output index to its full-resolution position.
  #
  # normalize: true divides each pair (p and q alike) by the norm of the
  # effective full-resolution kernel of p at this level (Levels.norm), so
  # every pair has the same response to white noise whatever the low-pass
  # gain convention.
  #
  # Axes: frames are [t, y, x], pair tensors [x, y], as in
  # Spwf::MotionEnergy: a grating drifting along +x gives opponent > 0 for
  # a pair oscillating along x.
  class TorchMotionEnergy
    attr_reader :pairs, :level, :taus, :decimate, :device, :n, :fast_n, :slow_n, :dt, :collect_garbage

    # collect_garbage: true runs a minor GC after every batch and tau:
    # torch-rb frees a tensor's memory only when Ruby's GC finalizes it,
    # which a long video otherwise outruns (an a trous level-3 frame makes
    # GBs of temporaries).
    def initialize(pairs, taus:, level: 1, normalize: false, decimate: true, device: "cpu",
                   fast_n: 3, slow_n: 5, dt: 1.0, collect_garbage: true)
      validate_pairs!(pairs)
      Levels.check_level!(level)
      @pairs = pairs
      @n = pairs.first.n
      @level = level
      @decimate = decimate
      @device = device
      @collect_garbage = collect_garbage
      configure_temporal(taus, fast_n, slow_n, dt)
      build_weights(normalize)
    end

    # A stateful run over a video arriving in chunks; see Stream.
    # init: as GammaCascadeFilter::Stream's (:zero or :first_frame).
    def stream(init: :zero)
      Stream.new(self, init: init)
    end

    def num_pairs = pairs.size

    # The leaky-integrator stages a tau's cascade needs for both filters.
    def num_stages = [fast_n, slow_n].max + 3

    # The full-resolution position of output index `index` (Levels.position).
    def position(index) = Levels.position(index, level, decimate: decimate, n: n)

    # frames: (T, H, W) Torch::Tensor or Numo::NArray. Returns the (T, h, w)
    # float32 tensor on device that the pairs are applied to: the j-1
    # low-passes (F_0_0, gain 2 each), decimated or not.
    def reduce(frames)
      Torch.no_grad { low_pass(to_tensor(frames)) }
    end

    # frames as a float32 (T, H, W) tensor on device.
    def to_tensor(frames)
      tensor = frames.is_a?(Torch::Tensor) ? frames : from_numo(frames)
      raise ArgumentError, "frames must be (T, H, W) (got #{tensor.shape})" unless tensor.dim == 3

      tensor.to(device).float
    end

    # The (fast, slow) temporal outputs, each (B, h, w), through the pairs:
    # [opponent, sum], each (B, P, h, w). In place where it can be: at full
    # resolution the passes over memory, not the arithmetic, are the cost.
    #
    # The weights carry sqrt(2) (#pair_tensors), so the sum of squares is
    # already 2 (fe^2 + fo^2 + se^2 + so^2) and fe so - fo se is twice the
    # unscaled one. A norm reads the responses once, where squaring them in
    # place and then summing would pass over them three times.
    def energy(fast, slow)
      parts = pair_responses(fast, slow)
      fe, fo, se, so = [[0, 0], [0, 1], [1, 0], [1, 1]].map { |time, space| parts[time, 0.., space] }
      opponent = (fe * so).addcmul!(fo, se, value: -1).mul!(2)
      [opponent, parts.norm(2, [0, 2]).square!]
    end

    # The temporal state of one video. Pushing frames in chunks (and
    # batches) of any size gives the same result as pushing them at once, up
    # to float32 rounding.
    class Stream
      INITS = %i[zero first_frame].freeze

      def initialize(bank, init: :zero)
        Validate.one_of!(init, INITS, name: "init")
        @bank = bank
        @init = init
        @alphas = bank.taus.map { |tau| Math.exp(-bank.dt / tau) }
        @stages = nil
        @shape = nil
      end

      # frames: (T, H, W), the next T frames (Torch::Tensor or Numo).
      # batch: how many frames go through the pairs at once (default: all T);
      # memory grows with batch * P * h * w.
      #
      # With a block, yields (tau, range, opponent, sum) for each batch and
      # tau, range indexing frames, opponent and sum (range.size, P, h, w)
      # float32 tensors on the device, and returns nil. Without, returns
      # { tau => { opponent:, sum: } }, each (T, P, h, w).
      def push(frames, batch: nil, &block)
        return collect(frames, batch) unless block

        x = @bank.to_tensor(frames)
        batches(x.shape[0], batch).each do |range|
          push_batch(x[range]) { |tau, opponent, sum| yield tau, range, opponent, sum }
        end
        nil
      end

      private

      def collect(frames, batch)
        collected = Hash.new { |hash, tau| hash[tau] = [[], []] }
        push(frames, batch: batch) do |tau, _range, opponent, sum|
          collected[tau][0] << opponent
          collected[tau][1] << sum
        end
        collected.transform_values { |opponents, sums| { opponent: Torch.cat(opponents), sum: Torch.cat(sums) } }
      end

      def batches(count, batch)
        batch ||= count
        raise ArgumentError, "batch must be a positive Integer (got #{batch.inspect})" unless batch.positive?

        (0...count).step(batch).map { |start| start...[start + batch, count].min }
      end

      def push_batch(frames)
        Torch.no_grad do
          reduced = @bank.reduce(frames)
          check_shape(reduced.shape[1..])
          @stages ||= initial_stages(reduced[0])
          @bank.taus.each_with_index do |tau, i|
            yield tau, *@bank.energy(*temporal(reduced, i, tau))
            release_temporaries
          end
        end
      end

      # Both filters of tau i over the frames: [fast, slow], each (B, h, w).
      def temporal(reduced, index, tau)
        outputs = Array.new(reduced.shape[0]) { |t| step(reduced[t], index, tau) }
        outputs.transpose.map { |frames| Torch.stack(frames) }
      end

      # GammaCascadeFilter::Stream#step for both filters at once: stage[k] <-
      # alpha stage[k] + (1 - alpha) input, each stage fed by the one before;
      # filter n's output is tau (stage[n] - stage[n + 2]) (0-based).
      def step(frame, index, tau)
        stages = @stages[index]
        gain = 1 - @alphas[index]
        stages.reduce(frame) { |input, stage| stage.lerp!(input, gain) }
        [@bank.fast_n, @bank.slow_n].map { |order| (stages[order] - stages[order + 2]) * tau }
      end

      # The temporaries of a batch are young objects, so a minor GC frees
      # them (a full GC.start costs ~20 ms in a large process, per tau and
      # batch).
      def release_temporaries
        GC.start(full_mark: false, immediate_sweep: true) if @bank.collect_garbage
      end

      def initial_stages(frame)
        @alphas.map do
          Array.new(@bank.num_stages) { @init == :zero ? Torch.zeros_like(frame) : frame.clone }
        end
      end

      def check_shape(shape)
        @shape ||= shape
        return if shape == @shape

        raise ArgumentError, "frame shape changed mid-stream: #{@shape} -> #{shape}"
      end
    end

    private

    def validate_pairs!(pairs)
      raise ArgumentError, "pairs must not be empty" if pairs.empty?
      raise ArgumentError, "pairs must share one degree n" unless pairs.map(&:n).uniq.size == 1
    end

    def configure_temporal(taus, fast_n, slow_n, dt)
      validate_temporal!(taus, fast_n, slow_n, dt)
      @taus = taus.map(&:to_f)
      @fast_n = fast_n
      @slow_n = slow_n
      @dt = dt.to_f
    end

    def validate_temporal!(taus, fast_n, slow_n, dt)
      raise ArgumentError, "taus must be positive (got #{taus})" unless taus.any? && taus.all?(&:positive?)
      raise ArgumentError, "dt must be positive (got #{dt})" unless dt.positive?
      return if [fast_n, slow_n].all? { |order| positive_integer?(order) }

      raise ArgumentError, "fast_n and slow_n must be positive Integers (got #{fast_n}, #{slow_n})"
    end

    def positive_integer?(value) = value.is_a?(Integer) && value.positive?

    def build_weights(normalize)
      @low_weight = weight([Levels.low_filter(n)])
      @pair_weight = weight(pair_tensors(normalize))
    end

    # The fast and slow outputs through every p and q:
    # (fast/slow, frame, p/q, pair, y, x), a view of one conv2d output.
    def pair_responses(fast, slow)
      out = correlate(Torch.cat([fast, slow]).unsqueeze(1), @pair_weight, decimate ? 1 : 2**(level - 1))
      out.view(2, fast.shape[0], 2, num_pairs, *out.shape[2..])
    end

    # The p tensors of every pair, then the q tensors, times sqrt(2) (see
    # #energy), and divided by the norm of p's level kernel if normalize.
    def pair_tensors(normalize)
      scales = pairs.map { |pair| Math.sqrt(2) / (normalize ? Levels.norm(pair.p, level, n: n) : 1.0) }
      %i[p q].flat_map { |part| pairs.zip(scales).map { |pair, scale| pair.public_send(part) * scale } }
    end

    # (C, 1, k, k) float32 weight on device from [x, y]-indexed tensors.
    # conv2d correlates (no flip) over [y, x], hence the transpose.
    def weight(tensors)
      stacked = Numo::SFloat.zeros(tensors.size, *tensors.first.shape.reverse)
      tensors.each_with_index { |tensor, i| stacked[i, true, true] = tensor.transpose }
      Torch.from_numo(stacked).unsqueeze(1).to(device).clone
    end

    def from_numo(frames)
      # Torch.from_numo's result borrows the Numo buffer; clone so nothing
      # downstream depends on it staying alive (failure_log B11).
      Torch.from_numo(Numo::SFloat.cast(frames)).clone
    end

    # (T, H, W) -> (T, h, w): the j-1 low-passes.
    def low_pass(frames)
      x = frames.unsqueeze(1)
      (level - 1).times do |stage|
        x = decimate ? correlate(x, @low_weight, 1, stride: 2) : correlate(x, @low_weight, 2**stage)
      end
      x.squeeze(1)
    end

    # x (B, 1, H, W) correlated with weight (C, 1, k, k) whose taps sit at
    # offsets nu_range(n) * dilation, zeros outside: (B, C, H', W').
    def correlate(x, weight, dilation, stride: 1)
      nu = QuadraturePair.nu_range(n)
      before = -nu.min * dilation
      after = nu.max * dilation
      padded = Torch::NN::Functional.pad(x, [before, after, before, after])
      Torch::NN::Functional.conv2d(padded, weight, stride: stride, dilation: dilation)
    end
  end
end
