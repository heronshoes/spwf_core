# frozen_string_literal: true

require "test_helper"
require "json"
require "open3"
require "rbconfig"

# spwf/core's whole point is that a project can load it without Torch, so the
# check runs in a fresh process: this suite's own process may have loaded
# Torch for other tests.
class CoreIsolationTest < Test::Unit::TestCase
  LIB_DIR = File.expand_path("../lib", __dir__)

  PUBLIC_CONSTANTS = %w[
    FilterMath DecimationMatrices FilterBank Dtft QuadraturePair Mogmra
    GammaCascadeFilter MotionEnergy Validate Error CORE_VERSION
  ].freeze

  OPTIONAL_DEPENDENCY = %r{/(torch|vips|parquet|parallel|chunky_png|numo/linalg)(\.rb|\.so|\.bundle|/)}

  PROBE = <<~RUBY.freeze
    require "json"
    require "spwf/core"
    puts JSON.generate(
      torch_defined: !defined?(::Torch).nil?,
      features: $LOADED_FEATURES,
      missing: #{PUBLIC_CONSTANTS.inspect}.reject { |name| Spwf.const_defined?(name) }
    )
  RUBY

  def probe
    @probe ||= begin
      out, err, status = Open3.capture3(RbConfig.ruby, "-I", LIB_DIR, "-e", PROBE)
      assert_true(status.success?, "require \"spwf/core\" failed: #{err}")
      JSON.parse(out)
    end
  end

  test "spwf/core does not define Torch" do
    assert_false(probe["torch_defined"])
  end

  test "spwf/core loads no optional dependency" do
    assert_equal([], probe["features"].grep(OPTIONAL_DEPENDENCY))
  end

  test "spwf/core exposes the whole public API" do
    assert_equal([], probe["missing"])
  end
end
