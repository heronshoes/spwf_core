# frozen_string_literal: true

require "torch"
require_relative "channel_forms"

module Spwf
  # Weighted sums of a TorchMotionEnergy's sum and opponent over its pairs,
  # without computing the pairs one by one:
  #
  #   sums = Spwf::TorchChannelSums.new(bank, sum: { energy: [1.0] * bank.num_pairs },
  #                                           opponent: { x: cosines, y: sines })
  #   stream = bank.stream(init: :first_frame)
  #   stream.responses(frames).each do |tau, (fast, slow)|
  #     sums.maps(fast, slow, batch: 2)       # => { energy: (T, h, w), x: (T, h, w), y: (T, h, w) }
  #     sums.at(fast, slow, [[t, y, x], ...]) # => { energy: (N), x: (N), y: (N) }
  #   end
  #
  # Each is a form of the pixels under the filters (ChannelForms), so for
  # n = 5 a weighted sum takes at most 35 filters and a weighted opponent
  # 36, whatever the number of pairs. The values are those of
  # TorchMotionEnergy::Stream#push weighted and summed, up to float32
  # rounding. What is read at a few pixels only is cheaper by #at.
  class TorchChannelSums
    attr_reader :bank

    # sum, opponent: { name => a weight per pair (any sign) }.
    def initialize(bank, sum: {}, opponent: {})
      @names = sum.keys + opponent.keys
      raise ArgumentError, "no sums are asked for" if @names.empty?
      raise ArgumentError, "a name is used twice (#{@names})" if @names.uniq.size < @names.size

      @bank = bank
      @collector = TorchMotionEnergy::Collector.new(bank.collect_garbage)
      build(sum.values, opponent.values)
    end

    # The filters each response goes through.
    def num_filters = [@squares, @planes].compact.sum { |rows| rows.shape[0] }

    # fast, slow: (T, h, w) each, of TorchMotionEnergy::Stream#responses.
    # Returns { name => (T, h, w) }. batch: how many frames go through the
    # filters at once (default: all T); memory grows with
    # batch * num_filters * h * w. A minor GC follows each batch, or every
    # k-th, as the bank's collect_garbage says.
    def maps(fast, slow, batch: nil)
      check_responses(fast, slow)
      parts = TorchMotionEnergy.batches(fast.shape[0], batch).map do |range|
        batch_maps(fast[range], slow[range]).tap { @collector.tick }
      end
      named(parts.size == 1 ? parts.first : Torch.cat(parts, 1))
    end

    # The values of #maps at places, [[t, y, x], ...], only: { name => (N) }.
    def at(fast, slow, places)
      check_responses(fast, slow)
      check_places(places, fast.shape)
      return named(Torch.zeros(@names.size, 0, device: bank.device)) if places.empty?

      Torch.no_grad do
        named(values_at(*[fast, slow].map { |response| bank.patches(response, places).transpose(0, 1) }))
      end
    end

    private

    def build(sums, opponents)
      forms = ChannelForms.new(bank.pairs, level: bank.level, normalize: bank.normalize)
      build_squares(*forms.squares(sums)) if sums.any?
      build_planes(*forms.planes(opponents)) if opponents.any?
    end

    def build_squares(rows, weights)
      # One sum of plain squares needs no weights (#squares_maps).
      @plain = weights.shape[0] == 1 && weights.eq(1).all?
      @squares = tensor(rows)
      @square_weights = tensor(weights)
    end

    def build_planes(a, b, weights)
      @planes = tensor(Numo::DFloat.vstack([a, b]))
      @plane_weights = tensor(weights)
    end

    def tensor(array) = Torch.from_numo(Numo::SFloat.cast(array)).clone.to(bank.device)

    # { name => its row of values }.
    def named(values) = @names.each_with_index.to_h { |name, i| [name, values[i]] }

    # (names, B, h, w)
    def batch_maps(fast, slow)
      Torch.no_grad do
        stacked = Torch.cat([fast, slow])
        Torch.cat([(squares_maps(stacked) if @squares), (planes_maps(stacked) if @planes)].compact)
      end
    end

    def squares_maps(stacked)
      out = bank.filter(stacked, @squares)
      return plain_squares(out.view(2, -1, *out.shape[1..])).unsqueeze(0) if @plain

      weighted(@square_weights, out.square!.view(2, -1, *out.shape[1..]).sum([0]))
    end

    # LibTorch's norm reads the responses once, but is slower than adding
    # the squares on the CPU (as in TorchMotionEnergy#sum_of_squares).
    def plain_squares(out)
      out.device.type == "cpu" ? out.square!.sum([0, 2]) : out.norm(2, [0, 2]).square!
    end

    def planes_maps(stacked)
      out = bank.filter(stacked, @planes)
      out = out.view(2, -1, 2, @planes.shape[0] / 2, *out.shape[2..])
      fast_a, fast_b, slow_a, slow_b = [0, 1].product([0, 1]).map { |time, side| out[time, 0.., side] }
      weighted(@plane_weights, (fast_a * slow_b).addcmul!(fast_b, slow_a, value: -1))
    end

    # weights (K, R) times values (B, R, h, w): (K, B, h, w).
    def weighted(weights, values)
      batch, _, height, width = values.shape
      weights.matmul(values.flatten(2)).view(batch, -1, height, width).transpose(0, 1)
    end

    # fast, slow: patches as columns (N pixels, places). (names, places).
    def values_at(fast, slow)
      Torch.cat([(squares_at(fast, slow) if @squares), (planes_at(fast, slow) if @planes)].compact)
    end

    def squares_at(fast, slow)
      @square_weights.matmul(@squares.matmul(fast).square! + @squares.matmul(slow).square!)
    end

    def planes_at(fast, slow)
      (fast_a, fast_b), (slow_a, slow_b) = [fast, slow].map { |patches| @planes.matmul(patches).chunk(2) }
      @plane_weights.matmul((fast_a * slow_b) - (fast_b * slow_a))
    end

    def check_responses(fast, slow)
      return if fast.dim == 3 && fast.shape == slow.shape

      raise ArgumentError, "fast and slow must be (T, h, w) alike (got #{fast.shape}, #{slow.shape})"
    end

    def check_places(places, shape)
      outside = places.find do |place|
        place.size != 3 || place.zip(shape).any? { |index, size| !(0...size).cover?(index) }
      end
      raise IndexError, "#{outside} is outside the responses #{shape}" if outside
    end
  end
end
