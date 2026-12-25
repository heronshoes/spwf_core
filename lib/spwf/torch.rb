# frozen_string_literal: true

# The optional Torch entry point of spwf_core. spwf_core does not depend on
# torch-rb, so the project requiring this file must list torch-rb in its own
# Gemfile (and have the LibTorch that torch-rb version needs).
require "torch"
require_relative "core"
require_relative "grouped_conv"
require_relative "pyramid_cascade"
require_relative "torch_motion_energy"
require_relative "torch_channel_sums"

# Simple Pinwheel Framelet (SPwF) filter bank: the Torch-only additions.
module Spwf
  # filters: (num_filters, k, k) Numo::DFloat. Returns a grouped-conv
  # weight of shape (in_channels*num_filters, 1, k, k) that applies the
  # identical filter set independently to each of in_channels input
  # channels. Use with F.conv2d(x, weight, ..., groups: in_channels).
  def self.depthwise_conv_weight(filters, in_channels:)
    Torch.from_numo(filters).clone.float.unsqueeze(1).repeat(in_channels, 1, 1, 1)
  end
end
