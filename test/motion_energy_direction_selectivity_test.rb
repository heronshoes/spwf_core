# frozen_string_literal: true

require "test_helper"

# Generalizes context/motion_energy_detailed.md section 6's drifting-grating
# validation (the model's response is far larger for motion in the
# preferred direction than in reverse) to a 2D (x, y, t) image sequence.
class SpwfMotionEnergyDirectionSelectivityTest < Test::Unit::TestCase
  test "energy is strongly direction-selective for a grating drifting along the channel's own axis" do
    # g_0_2 (osc_axis: :y) is a SPwF quadrature pair whose spatial energy is
    # concentrated at fx=0 (see quadrature_pair_test.rb): it oscillates
    # only along y, so it is only sensitive to motion along y.
    spatial = Spwf::QuadraturePair.quadrature_pair_lambda_g(5, 0, 2, osc_axis: :y)
    _fx, fy = Spwf::QuadraturePair.peak_frequency(spatial.p, spatial.n)
    fy = fy.abs

    tau = 5.0
    dt = 1.0
    # The fast/slow pair is closest to a 90 degree (quadrature) phase
    # relationship near normalized frequency 1/(2*pi*tau/dt)
    # (empirically confirmed against gamma_cascade_filter_test.rb's
    # phase-quadrature check), which is where direction selectivity peaks.
    ft = 1.0 / (2 * Math::PI * (tau / dt))
    fast = Spwf::GammaCascadeFilter.new(n: 3, tau: tau, dt: dt)
    slow = Spwf::GammaCascadeFilter.new(n: 5, tau: tau, dt: dt)
    motion_energy = Spwf::MotionEnergy.new(spatial: spatial, fast: fast, slow: slow)

    h = w = 16
    steps = 200
    settled = 100...steps

    forward = grating(steps, h, w, fy, ft)
    reverse = grating(steps, h, w, fy, -ft)
    forward_energy = motion_energy.energy(forward)
    reverse_energy = motion_energy.energy(reverse)

    forward_ratio = forward_energy[:preferred][settled, true, true].mean /
                    forward_energy[:opposite][settled, true, true].mean
    reverse_ratio = reverse_energy[:preferred][settled, true, true].mean /
                    reverse_energy[:opposite][settled, true, true].mean

    # Whichever temporal direction is "preferred" under this class's sign
    # convention, the two drift directions must land on opposite sides of
    # 1 by a wide margin (the referenced project reports a right/left
    # ratio of ~3; this reproduces the same qualitative separation).
    assert_operator(forward_ratio, :>, 5.0)
    assert_operator(reverse_ratio, :<, 0.2)
  end

  private

  # frame[t, y, x] = cos(2*pi*(fy*y - ft*t)), independent of x (a bar
  # grating drifting along y at temporal frequency ft).
  def grating(steps, height, width, spatial_freq, temporal_freq)
    frames = Numo::DFloat.zeros(steps, height, width)
    steps.times do |t|
      height.times { |y| frames[t, y, true] = Math.cos(2 * Math::PI * ((spatial_freq * y) - (temporal_freq * t))) }
    end
    frames
  end
end
