# frozen_string_literal: true

require "torch"

module Spwf
  # Shared depthwise ("grouped", groups=C) Torch conv2d plumbing for cascades
  # built from FilterBank taps (PyramidCascade, QuadratureS2): applying one
  # fixed (num_filters, 1, k, k) weight independently and identically to
  # every channel of the input, plus the repeated low-pass smoothing built
  # on top of it.
  #
  # Including class must supply `kernel_size` and a private `low_w` (the
  # (num_filters, 1, k, k) low-pass weight, built via #as_weight).
  module GroupedConv
    private

    def as_weight(numo_array)
      Torch.from_numo(numo_array).clone.float.unsqueeze(1)
    end

    # Weights are built once, on CPU, at construction (#as_weight); a
    # forward call's input can be on any device (e.g. MPS), so this keeps
    # one transferred copy per (weight, device) pair around instead of
    # re-transferring the same small tensor on every call.
    def on_device(weight, device)
      @grouped_conv_device_cache ||= {}
      @grouped_conv_device_cache[[weight.object_id, device.to_s]] ||= weight.to(device)
    end

    # Applies `weight` (num_filters, 1, k, k) independently and identically
    # to every channel of x via groups=C, computed from x's CURRENT channel
    # count (not fixed at construction): a "band" tensor's channel count
    # grows with pyramid depth (order-1 output has in_channels*num_detail
    # channels), so a fixed-groups Conv2d built once would break the
    # moment it is reused one level deeper.
    def grouped_conv(x, weight)
      channels = x.shape[1]
      w = on_device(weight, x.device).repeat(channels, 1, 1, 1)
      Torch::NN::F.conv2d(x, w, stride: 2, padding: kernel_size / 2, groups: channels)
    end

    def low(x)
      grouped_conv(x, low_w)
    end

    def smooth(x, times)
      times.times { x = low(x) }
      x
    end
  end
end
