# frozen_string_literal: true

# The Numo-only entry point of spwf_core. Must not load Torch or any other
# optional dependency, directly or indirectly: core_isolation_test.rb fails if
# it does. Torch-based code belongs behind spwf/torch.
require_relative "core/version"
require_relative "validate"
require_relative "filter_math"
require_relative "decimation_matrix"
require_relative "filter_bank"
require_relative "dtft"
require_relative "quadrature_pair"
require_relative "mogmra"
require_relative "gamma_cascade_filter"
require_relative "motion_energy"
require_relative "levels"
require_relative "channel_forms"

# Simple Pinwheel Framelet (SPwF) filter bank. Arai & Arai (2009).
module Spwf
  class Error < StandardError; end
end
