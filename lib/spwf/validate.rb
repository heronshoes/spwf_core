# frozen_string_literal: true

module Spwf
  # Shared "value must be one of these" guard. Half a dozen constructors
  # (Spwf::Color, Spwf::PyramidCascade, Spwf::MorletCascadeFft,
  # Spwf::QuadratureS2, Spwf::S1Stage) each hand-rolled the same
  # `raise ArgumentError, "#{name} must be one of #{list} (got
  # #{value.inspect})" unless list.include?(value)` guard verbatim --
  # this is purely mechanical (not a domain concept ported from the
  # Python reference), so it is factored out here instead of kept
  # copy-pasted.
  module Validate
    module_function

    # Returns `value` unchanged so this can be used inline; raises
    # ArgumentError naming both what was expected and what was given.
    def one_of!(value, list, name:)
      return value if list.include?(value)

      raise ArgumentError, "#{name} must be one of #{list} (got #{value.inspect})"
    end
  end
end
