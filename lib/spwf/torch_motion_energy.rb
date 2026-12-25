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
  # Several levels over one video can share the low-passes: push a coarser
  # bank the frames a finer one reduced (from_level:).
  #
  #   reduced = bank3.reduce(frames)
  #   stream3.push(reduced, from_level: 3) { ... }
  #   stream4.push(reduced, from_level: 3) { ... }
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
  # max(fast_n, slow_n) + 3 stages serves both. The cascade is linear in
  # its state and input, so a block of frames is one matrix product for
  # every tau at once (Temporal), not a kernel per stage, frame and tau.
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
    attr_reader :pairs, :level, :normalize, :taus, :decimate, :device, :n, :fast_n, :slow_n, :dt, :collect_garbage

    # collect_garbage: true runs a minor GC after every batch and tau:
    # torch-rb frees a tensor's memory only when Ruby's GC finalizes it,
    # which a long video otherwise outruns (an a trous level-3 frame makes
    # GBs of temporaries). An Integer k runs it after every k-th (batch,
    # tau) instead, false never.
    def initialize(pairs, taus:, level: 1, normalize: false, decimate: true, device: "cpu",
                   fast_n: 3, slow_n: 5, dt: 1.0, collect_garbage: true)
      QuadraturePair.check_set!(pairs)
      Levels.check_level!(level)
      @pairs = pairs
      @n = pairs.first.n
      @level = level
      @decimate = decimate
      @device = device
      @collect_garbage = garbage_interval(collect_garbage)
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
    #
    # from_level: frames are already at that level (what #reduce of a bank
    # at from_level, with the same n and decimate, returned), so only the
    # remaining level - from_level low-passes run. The result is the same
    # as reducing the full-resolution frames.
    def reduce(frames, from_level: 1)
      check_from_level!(from_level)
      Torch.no_grad { low_pass(to_tensor(frames), from_level) }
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
    # place and then summing would pass over them three times. That holds on
    # the GPU only (see #sum_of_squares).
    #
    # 2 fe so - 2 fo se starts from a zero scalar broadcast, so the factor 2
    # costs no pass of its own (the same values as (fe so - fo se) * 2:
    # scaling by 2 is exact).
    def energy(fast, slow) = energy_of(Torch.cat([fast, slow]))

    # #energy of the (fast, slow) outputs stacked: (2B, h, w).
    def energy_of(stacked)
      parts = pair_responses(stacked)
      fe, fo, se, so = [[0, 0], [0, 1], [1, 0], [1, 1]].map { |time, space| parts[time, 0.., space] }
      opponent = Torch.addcmul(zero, fe, so, value: 2).addcmul!(fo, se, value: -2)
      [opponent, sum_of_squares(parts, [fe, fo, se, so])]
    end

    # responses (B, h, w) correlated with filters, rows of pixels (C, N) as
    # ChannelForms has them, at this level: (B, C, h, w).
    def filter(responses, filters)
      size = n + 1
      correlate(responses.unsqueeze(1), filters.view(-1, 1, size, size), dilation)
    end

    # The pixels of responses (T, h, w) under the filters at places ([[t, y,
    # x], ...]), zeros outside the frame: (places, N).
    def patches(responses, places)
      padded = pad(responses, dilation)
      index = Torch.from_numo(patch_index(places, *padded.shape[1..])).clone.to(device)
      padded.flatten.index_select(0, index).view(places.size, -1)
    end

    # (0...count) in ranges of batch (nil: one).
    def self.batches(count, batch)
      batch ||= count
      raise ArgumentError, "batch must be a positive Integer (got #{batch.inspect})" unless batch.positive?

      (0...count).step(batch).map { |start| start...[start + batch, count].min }
    end

    # Runs a minor GC every interval-th tick (false: never): the temporaries
    # of a batch are young objects, so a minor GC frees them (a full GC.start
    # costs ~20 ms in a large process).
    class Collector
      def initialize(interval)
        @interval = interval
        @ticks = 0
      end

      def tick
        return unless @interval

        @ticks += 1
        GC.start(full_mark: false, immediate_sweep: true) if (@ticks % @interval).zero?
      end
    end

    # The cascades of every tau, one block of frames at a time; see
    # Stream#temporal.
    def temporal_matrix(size)
      @temporal_matrices ||= {}
      @temporal_matrices[size] ||= Temporal.matrix(self, size).then do |matrix|
        Torch.from_numo(Numo::SFloat.cast(matrix)).clone.to(device)
      end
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
        @state = nil
        @shape = nil
        @collector = Collector.new(bank.collect_garbage)
      end

      # frames: (T, H, W), the next T frames (Torch::Tensor or Numo), or
      # with from_level: k, the frames a bank at level k reduced (#reduce).
      # batch: how many frames go through the pairs at once (default: all T);
      # memory grows with batch * P * h * w.
      #
      # With a block, yields (tau, range, opponent, sum) for each batch and
      # tau, range indexing frames, opponent and sum (range.size, P, h, w)
      # float32 tensors on the device, and returns nil. Without, returns
      # { tau => { opponent:, sum: } }, each (T, P, h, w).
      def push(frames, batch: nil, from_level: 1, &block)
        return collect(frames, batch, from_level) unless block

        x = @bank.to_tensor(frames)
        TorchMotionEnergy.batches(x.shape[0], batch).each do |range|
          push_batch(x[range], from_level) { |tau, opponent, sum| yield tau, range, opponent, sum }
        end
        nil
      end

      # The temporal responses alone, without the pairs, of the next frames
      # (as #push, in place of it): { tau => [fast, slow] }, each (T, h, w).
      # TorchChannelSums takes them.
      def responses(frames, from_level: 1)
        outputs = Torch.no_grad { advance(frames, from_level) }
        @bank.taus.each_with_index.to_h { |tau, i| [tau, [outputs[i, 0], outputs[i, 1]]] }
      end

      private

      def collect(frames, batch, from_level)
        collected = Hash.new { |hash, tau| hash[tau] = [[], []] }
        push(frames, batch: batch, from_level: from_level) do |tau, _range, opponent, sum|
          collected[tau][0] << opponent
          collected[tau][1] << sum
        end
        collected.transform_values { |opponents, sums| { opponent: Torch.cat(opponents), sum: Torch.cat(sums) } }
      end

      def push_batch(frames, from_level)
        Torch.no_grad do
          outputs = advance(frames, from_level)
          @bank.taus.each_with_index do |tau, i|
            yield tau, *@bank.energy_of(outputs[i].flatten(0, 1))
            @collector.tick
          end
        end
      end

      # The low-passes and the temporal filters over the next frames.
      def advance(frames, from_level)
        reduced = @bank.reduce(frames, from_level: from_level)
        check_shape(reduced.shape[1..])
        @state ||= initial_state(reduced[0])
        temporal(reduced)
      end

      # Both filters of every tau over the frames: (taus, fast/slow, B, h, w).
      # Each block of up to Temporal::BLOCK frames is one product of the
      # block's matrix (Temporal.matrix) with the state and the frames.
      def temporal(reduced)
        count = reduced.shape[0]
        blocks = (0...count).step(Temporal::BLOCK).map do |start|
          temporal_block(reduced[start...[start + Temporal::BLOCK, count].min])
        end
        blocks.size == 1 ? blocks.first : Torch.cat(blocks, 2)
      end

      def temporal_block(frames)
        size, *shape = frames.shape
        rows = @bank.taus.size * 2 * size
        product = @bank.temporal_matrix(size).mm(Torch.cat([@state, frames.flatten(1)]))
        @state = product[rows..]
        product[0...rows].view(@bank.taus.size, 2, size, *shape)
      end

      # (taus * stages, h * w): every stage of every tau's cascade.
      def initial_state(frame)
        rows = @bank.taus.size * @bank.num_stages
        flat = frame.flatten.unsqueeze(0)
        @init == :zero ? Torch.zeros(rows, flat.shape[1], device: frame.device) : flat.expand(rows, -1).clone
      end

      def check_shape(shape)
        @shape ||= shape
        return if shape == @shape

        raise ArgumentError, "frame shape changed mid-stream: #{@shape} -> #{shape}"
      end
    end

    # The cascades of a stream as one linear map per block of frames.
    #
    # One step of a tau's cascade (GammaCascadeFilter::Stream#step for both
    # filters: stage[k] <- alpha stage[k] + (1 - alpha) stage[k - 1]', with
    # stage[-1]' the frame) is s' = A s + c x, A = alpha L, c = (1 - alpha) L
    # e_0, L = (I - (1 - alpha) S)^-1 for the shift S. Filter n's output is
    # tau (s'[n] - s'[n + 2]) (0-based). Unrolled over a block of B frames,
    # the outputs and the final state are a matrix times the stacked
    # [initial state of every tau; frames].
    module Temporal
      # Frames per product: the matrix grows as B^2, and the state is read
      # and written once per block.
      BLOCK = 16

      module_function

      # Rows: per tau, fast outputs (B), slow outputs (B); then per tau the
      # final stages. Columns: per tau the stages, then the B frames.
      def matrix(bank, size)
        blocks = bank.taus.each_index.map { |index| unrolled(bank, index, size) }
        Numo::DFloat.vstack(blocks.flat_map { |outputs, _| outputs.transpose.flatten(1) } + blocks.map(&:last))
      end

      # Tau index over the block: [[fast row, slow row] per frame, final
      # stages], as rows over the columns of #matrix.
      def unrolled(bank, index, size)
        tau = bank.taus[index]
        step, input = cascade(bank, tau)
        state = initial(bank, index, size)
        first = state.shape[1] - size
        outputs = Array.new(size) do |t|
          state = advance(step, input, state, first + t)
          filter_outputs(bank, state, tau)
        end
        [outputs, state]
      end

      # One step, s' = A s + c x, with x the frame in column `column`.
      def advance(step, input, state, column)
        step.dot(state).tap { |advanced| advanced[true, column] += input }
      end

      # The fast and slow outputs, tau (s[n] - s[n + 2]), each a 1-row matrix.
      def filter_outputs(bank, state, tau)
        [bank.fast_n, bank.slow_n].map do |order|
          (state[order..order, true] - state[(order + 2)..(order + 2), true]) * tau
        end
      end

      # Tau index's stages before the block: its own columns, as identity.
      def initial(bank, index, size)
        stages = bank.num_stages
        state = Numo::DFloat.zeros(stages, (bank.taus.size * stages) + size)
        state[true, (index * stages)...((index + 1) * stages)] = Numo::DFloat.eye(stages)
        state
      end

      # [A, c] of one step of tau's cascade: s' = A s + c x.
      def cascade(bank, tau)
        alpha = Math.exp(-bank.dt / tau)
        stages = bank.num_stages
        gain = 1 - alpha
        lower = Numo::DFloat.zeros(stages, stages)
        stages.times { |k| (0..k).each { |j| lower[k, j] = gain**(k - j) } }
        [lower * alpha, lower[true, 0] * gain]
      end
    end

    private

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

    # collect_garbage as the interval between GCs, or false.
    def garbage_interval(value)
      return 1 if value == true
      return false if value == false
      return value if positive_integer?(value)

      raise ArgumentError, "collect_garbage must be true, false or a positive Integer (got #{value.inspect})"
    end

    def check_from_level!(from_level)
      Levels.check_level!(from_level)
      return if from_level <= level

      raise ArgumentError, "from_level must not exceed the bank's level #{level} (got #{from_level})"
    end

    # A zero scalar on device, broadcast as the start of a sum.
    def zero = @zero ||= Torch.zeros([], device: device)

    # The sum of squares of the responses over fast/slow and p/q (parts' dims
    # 0 and 2; responses are its four slices): (B, P, h, w). LibTorch's CPU
    # norm over dims that are not contiguous is tens of times slower than
    # adding the squares slice by slice, which on the GPU would be more
    # passes over memory than one norm. The two agree to float32 rounding.
    def sum_of_squares(parts, responses)
      return parts.norm(2, [0, 2]).square! unless parts.device.type == "cpu"

      first, *rest = responses
      rest.reduce(Torch.addcmul(zero, first, first)) { |sum, response| sum.addcmul!(response, response) }
    end

    def build_weights(normalize)
      @normalize = normalize
      @low_weight = weight([Levels.low_filter(n)])
      @pair_weight = weight(pair_tensors(normalize))
    end

    # The fast and slow outputs (stacked, (2B, h, w)) through every p and q:
    # (fast/slow, frame, p/q, pair, y, x), a view of one conv2d output.
    def pair_responses(stacked)
      out = correlate(stacked.unsqueeze(1), @pair_weight, dilation)
      out.view(2, stacked.shape[0] / 2, 2, num_pairs, *out.shape[2..])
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
      Torch.from_numo(stacked).clone.unsqueeze(1).to(device)
    end

    def from_numo(frames)
      # Torch.from_numo's result borrows the Numo buffer; clone so nothing
      # downstream depends on it staying alive.
      Torch.from_numo(Numo::SFloat.cast(frames)).clone
    end

    # (T, H, W) at from_level -> (T, h, w): the remaining low-passes.
    def low_pass(frames, from_level)
      x = frames.unsqueeze(1)
      ((from_level - 1)...(level - 1)).each do |stage|
        x = decimate ? correlate(x, @low_weight, 1, stride: 2) : correlate(x, @low_weight, 2**stage)
      end
      x.squeeze(1)
    end

    # Where the pixels under the filters at places are in the flattened
    # padded responses, height x width each. The pad before a pixel is the
    # reach of the first tap, which so is at the pixel's own index.
    def patch_index(places, height, width)
      corners = Numo::Int64.cast(places).dot(Numo::Int64[height * width, width, 1])
      (corners.reshape(places.size, 1) + tap_index(width)).flatten.dup
    end

    # The taps from the first one, in a flattened image of width.
    def tap_index(width)
      steps = (0..n).to_a
      Numo::Int64.cast(steps.product(steps)).dot(Numo::Int64[width, 1]) * dilation
    end

    # The spacing of the pairs' taps in the frames they are applied to.
    def dilation = decimate ? 1 : 2**(level - 1)

    # x with the zeros around it that taps at nu_range(n) * dilation reach.
    def pad(x, dilation)
      nu = QuadraturePair.nu_range(n)
      before = -nu.min * dilation
      after = nu.max * dilation
      Torch::NN::Functional.pad(x, [before, after, before, after])
    end

    # x (B, 1, H, W) correlated with weight (C, 1, k, k) whose taps sit at
    # offsets nu_range(n) * dilation, zeros outside: (B, C, H', W').
    def correlate(x, weight, dilation, stride: 1)
      Torch::NN::Functional.conv2d(pad(x, dilation), weight, stride: stride, dilation: dilation)
    end
  end
end
