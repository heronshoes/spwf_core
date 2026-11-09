# frozen_string_literal: true

require_relative "lib/spwf/core/version"

Gem::Specification.new do |spec|
  spec.name = "spwf_core"
  spec.version = Spwf::CORE_VERSION
  spec.authors = ["heronshoes"]
  spec.email = ["heronshoes877@gmail.com"]

  spec.summary = "Simple Pinwheel Framelet filter banks and motion-energy filters on Numo."
  spec.description = "Closed-form Simple Pinwheel Framelet filter banks (Arai & Arai 2009), " \
                     "their quadrature pairs, the MOGMRA decomposition, and the Adelson & Bergen " \
                     "(1985) motion-energy model. Torch-based cascades are an optional extra."
  spec.homepage = "https://github.com/heronshoes/spwf_rb"
  spec.license = "MIT"
  spec.required_ruby_version = ">= 3.2.0"
  spec.metadata["rubygems_mfa_required"] = "true"

  # A glob rather than `git ls-files`: this directory is meant to be able to
  # become its own repository, and a `path:` consumer should not need git.
  spec.files = Dir.chdir(__dir__) { Dir["lib/**/*.rb"] + %w[LICENSE.txt README.md] }
  spec.require_paths = ["lib"]

  # Numo only. torch-rb is deliberately not declared: it needs a LibTorch
  # matching its exact minor version at build time, so only a project that
  # calls `require "spwf/torch"` should have to pay for it, by listing
  # torch-rb in its own Gemfile.
  spec.add_dependency "numo-narray-alt", ">= 0.9.9"
  spec.add_dependency "numo-pocketfft", ">= 0.7"
end
