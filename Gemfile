# frozen_string_literal: true

source "https://rubygems.org"

gemspec

gem "rake", "~> 13.0"
gem "rubocop", "~> 1.21"
gem "test-unit", "~> 3.0"

# Off by default so this bundle proves spwf_core installs and runs without
# LibTorch. `SPWF_WITH_TORCH=1 bundle install` adds the spwf/torch tests.
gem "torch-rb", "~> 0.26.0" if ENV["SPWF_WITH_TORCH"]
