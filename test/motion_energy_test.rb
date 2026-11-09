# frozen_string_literal: true

require "test_helper"

class SpwfMotionEnergyTest < Test::Unit::TestCase
  def build(spatial:, fast_tau: 5.0, slow_tau: 5.0, dt: 1.0)
    fast = Spwf::GammaCascadeFilter.new(n: 3, tau: fast_tau, dt: dt)
    slow = Spwf::GammaCascadeFilter.new(n: 5, tau: slow_tau, dt: dt)
    Spwf::MotionEnergy.new(spatial: spatial, fast: fast, slow: slow)
  end

  sub_test_case "#spatial_correlate (private, exercised via send)" do
    test "a pure-shift kernel reproduces the shifted input, zero-padded at the boundary" do
      spatial_n = 2
      nu = Spwf::QuadraturePair.nu_range(spatial_n) # [-1, 0, 1]
      # +1 shift along x only (ox=1, oy=0): out[y,x] = frame[y, x+1]. Kernel
      # axis 0 is x (nu) and axis 1 is y (lambda), the same convention
      # FilterBank/QuadraturePair/Visualization use.
      shift_kernel = Numo::DFloat.zeros(nu.size, nu.size)
      shift_kernel[nu.index(1), nu.index(0)] = 1.0
      zero_kernel = Numo::DFloat.zeros(nu.size, nu.size)
      pair = Spwf::QuadraturePair.new(n: spatial_n, name: "shift", p: shift_kernel, q: zero_kernel,
                                      kind: :test, osc_axis: :x, meta: {})
      motion_energy = build(spatial: pair)

      frames = Numo::DFloat.new(1, 3, 3).seq # frame = [[0,1,2],[3,4,5],[6,7,8]]
      shifted = motion_energy.send(:spatial_correlate, frames, shift_kernel)

      expected = [[[1.0, 2.0, 0.0], [4.0, 5.0, 0.0], [7.0, 8.0, 0.0]]]
      assert_equal(expected, shifted.to_a)
    end
  end

  sub_test_case "#energy" do
    test "a static (unchanging) frame sequence has ~zero opponent energy once transients settle" do
      pair = Spwf::QuadraturePair.quadrature_pair_lambda_g(5, 0, 2, osc_axis: :y)
      motion_energy = build(spatial: pair)

      h = w = 16
      steps = 200
      Numo::DFloat.srand(0) # so a regression here is reproducible, not a one-off draw
      static_frame = Numo::DFloat.new(h, w).rand(-1.0, 1.0)
      frames = Numo::DFloat.zeros(steps, h, w)
      steps.times { |t| frames[t, true, true] = static_frame }

      result = motion_energy.energy(frames)
      settled = 100...steps
      max_opponent = result[:opponent][settled, true, true].abs.max
      max_preferred = result[:preferred][settled, true, true].max
      assert_operator(max_opponent / max_preferred, :<, 1e-6)
    end
  end

  sub_test_case "#stream" do
    def motion_energy
      build(spatial: Spwf::QuadraturePair.quadrature_pair_lambda_g(5, 0, 2, osc_axis: :y))
    end

    def video
      Numo::DFloat.srand(0)
      Numo::DFloat.new(30, 16, 16).rand(-1.0, 1.0)
    end

    def join(parts, key)
      Numo::DFloat.vstack(parts.map { |part| part[key] })
    end

    data("uneven" => [1, 12, 17], "frame by frame" => [1] * 30)
    test "any chunking gives exactly the whole-video #energy" do |chunk_sizes|
      stream = motion_energy.stream
      start = 0
      parts = chunk_sizes.map do |size|
        part = stream.push(video[start...(start + size), true, true])
        start += size
        part
      end
      whole = motion_energy.energy(video)
      %i[preferred opposite opponent].each { |key| assert_equal(whole[key].to_a, join(parts, key).to_a) }
    end

    test "init: :first_frame gives ~0 energy for a static video from its first frame" do
      frames = Numo::DFloat.zeros(30, 16, 16)
      30.times { |t| frames[t, true, true] = video[0, true, true] }
      result = motion_energy.stream(init: :first_frame).push(frames)
      assert_operator(result[:preferred].max, :<, 1e-12)
      assert_operator(motion_energy.energy(frames)[:preferred].max, :>, 1e-3)
    end

    test "raises when the frame size changes mid-stream" do
      stream = motion_energy.stream
      stream.push(Numo::DFloat.zeros(2, 16, 16))
      assert_raise(ArgumentError) { stream.push(Numo::DFloat.zeros(2, 8, 8)) }
    end
  end
end
