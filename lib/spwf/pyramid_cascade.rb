# frozen_string_literal: true

require "torch"
require_relative "filter_bank"
require_relative "grouped_conv"
require_relative "validate"

module Spwf
  # Multi-layer SPwF cascade -- a drop-in, SPwF-based analogue of kymatio's
  # Scattering2D, so SPwF can serve as a fixed feature extractor comparable
  # to Scattering Transform.
  #
  #   S_J^(0) x      = x * phi_J                                (order 0)
  #   S_J^(1)(j)     = rho(x * psi_j) * phi_J,       j = 1..J    (order 1)
  #   S_J^(2)(j,j')  = rho(rho(x*psi_j)*psi_j') * phi_J, j<j'    (order 2)
  #
  # phi_J is FilterBank#low_filter (F_0_0), applied recursively with
  # stride 2 to build a J-level dyadic pyramid; psi_j are
  # FilterBank#detail_filters, applied once per pyramid level.
  #
  # Choice of rho (the nonlinearity) -- see RECTIFIERS below. Scattering's
  # own first order phase-samples a complex Morlet into 4 real channels and
  # half-wave rectifies each (ReLU(+Re), ReLU(-Re), ReLU(+Im), ReLU(-Im)),
  # i.e. simple cells; SPwF's filters are already real, so the
  # corresponding operation is the two-channel ReLU(+x)/ReLU(-x) split,
  # :relu_pair. :abs (the true modulus, one channel) is kept too: since
  # |x| = ReLU(x) + ReLU(-x), it is not a different measurement of the
  # band, only a more shift-stable, half-width one (a residual carrier is
  # suppressed rather than kept), which is why the choice is a design
  # decision and not a detail.
  #
  # Ported from ../SPwF/models/spwf_cascade.py.
  class PyramidCascade
    include GroupedConv

    # :abs       -- rho = |x*psi|, one channel.
    # :relu_pair -- rho = (ReLU(x*psi), ReLU(-x*psi)), two channels.
    RECTIFIERS = %i[abs relu_pair].freeze

    attr_reader :in_channels, :j, :degree, :degree2, :max_order, :kernel_size, :rectify

    def initialize(in_channels:, j: 4, degree: 5, degree2: nil, max_order: 1, kernel_size: 11, rectify: :abs)
      validate!(max_order, rectify)
      @in_channels = in_channels
      @j = j
      @degree = degree
      @degree2 = degree2 || degree
      @max_order = max_order
      @kernel_size = kernel_size
      @rectify = rectify
    end

    # x: (B, in_channels, H, W) Torch::Tensor -> (B, out_channels, H/2^J, W/2^J).
    def call(x)
      coeffs = []
      current = x
      j.times do |level|
        band = rho(detail(current))
        coeffs << smooth(band, j - level - 1)
        coeffs.concat(order2_coeffs(band, level)) if max_order == 2
        current = low(current)
      end
      coeffs << current # order 0: x fully smoothed by phi_J, J times
      Torch.cat(coeffs, dim: 1)
    end

    # rho multiplies once per order it is applied at, so it enters squared
    # at order 2 (the order-1 band it consumes is already wide).
    def out_channels
      order0 = in_channels
      order1 = j * num_detail * rectify_mult * in_channels
      order0 + order1 + order2_channel_count
    end

    private

    def validate!(max_order, rectify)
      Validate.one_of!(max_order, [1, 2], name: "max_order")
      Validate.one_of!(rectify, RECTIFIERS, name: "rectify")
    end

    def order2_coeffs(band, level)
      current2 = band
      ((level + 1)...j).map do |level2|
        band2 = rho(detail2(current2))
        current2 = low(current2)
        smooth(band2, j - level2 - 1)
      end
    end

    def order2_channel_count
      return 0 unless max_order == 2

      (j * (j - 1) / 2) * num_detail * rectify_mult * num_detail2 * rectify_mult * in_channels
    end

    def rectify_mult
      rectify == :relu_pair ? 2 : 1
    end

    def num_detail
      @num_detail ||= bank.num_filters - 1
    end

    def num_detail2
      @num_detail2 ||= bank2.num_filters - 1
    end

    def bank
      @bank ||= FilterBank.new(n: degree)
    end

    def bank2
      @bank2 ||= FilterBank.new(n: degree2)
    end

    def low_w
      @low_w ||= as_weight(bank.low_array_padded(kernel_size))
    end

    def detail_w
      @detail_w ||= as_weight(bank.detail_array_padded(kernel_size))
    end

    def detail2_w
      @detail2_w ||= as_weight(bank2.detail_array_padded(kernel_size))
    end

    def detail(x)
      grouped_conv(x, detail_w)
    end

    def detail2(x)
      grouped_conv(x, detail2_w)
    end

    def rho(x)
      return x.abs if rectify == :abs

      # sign is interleaved (stack-then-flatten), not concatenated in two
      # blocks: grouped_conv emits channels ordered (input_channel,
      # filter), so making sign the fastest-varying axis keeps
      # (input_channel, filter, sign) an exact mixed-radix decomposition
      # of the channel number.
      Torch.stack([Torch::NN::F.relu(x), Torch::NN::F.relu(-x)], dim: 2).flatten(1, 2)
    end
  end
end
