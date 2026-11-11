# frozen_string_literal: true

# Test support (not a test file: no _test suffix). Loaded with require_relative,
# because the root spwf_rb `rake test` resolves `require "test_helper"` to its
# own test/test_helper.rb.
#
# Linear correlation of a [y, x] image with a Spwf::Levels.effective_kernel
# ([kernel indexed [x, y], origin]), zeros outside the image.
module LevelsCorrelate
  module_function

  def correlate(image, (kernel, origin))
    height, width = image.shape
    out = Numo::DFloat.zeros(height, width)
    kernel.shape[0].times do |i|
      kernel.shape[1].times do |j|
        next if kernel[i, j].zero?

        add_shifted(out, image, [i + origin, j + origin], kernel[i, j])
      end
    end
    out
  end

  # out[y, x] += value * image[y + dy, x + dx] where both are inside.
  def add_shifted(out, image, (dx, dy), value)
    rows = overlap(image.shape[0], dy)
    cols = overlap(image.shape[1], dx)
    return if rows.none? || cols.none?

    out[rows, cols] += image[shift(rows, dy), shift(cols, dx)] * value
  end

  def overlap(length, offset) = [-offset, 0].max...[length - offset, length].min

  def shift(range, offset) = (range.begin + offset)...(range.end + offset)
end
