# frozen_string_literal: true

require "test_helper"

class SpwfGammaCascadeFilterTest < Test::Unit::TestCase
  G = Spwf::GammaCascadeFilter

  # The two cascade depths the motion-energy stage deploys: n=3 is the fast
  # branch, n=5 the slow one (section 2/7's quadrature pair).
  FAST_AND_SLOW = { "n=3 (fast)" => 3, "n=5 (slow)" => 5 }.freeze

  sub_test_case ".new" do
    test "raises for a non-positive n" do
      assert_raise(ArgumentError) { G.new(n: 0, tau: 1.0, dt: 0.1) }
    end

    test "raises for a non-positive tau" do
      assert_raise(ArgumentError) { G.new(n: 3, tau: 0.0, dt: 0.1) }
    end

    test "raises for a non-positive dt" do
      assert_raise(ArgumentError) { G.new(n: 3, tau: 1.0, dt: 0.0) }
    end
  end

  sub_test_case ".analytic" do
    test "is 0 at and before t=0 (causal, and h_n(0)=0 for n>=1)" do
      assert_equal(0.0, G.analytic(3, 15.0, 0.0))
      assert_equal(0.0, G.analytic(3, 15.0, -1.0))
    end

    test "matches tau*[g_(n+1) - g_(n+3)] at an arbitrary point (the defining identity, " \
         "context/motion_energy_detailed.md section 5.1)" do
      # g_k(t) = t^(k-1) * exp(-t/tau) / (tau^k * (k-1)!) is the Erlang(k, tau)
      # density (a k-stage leaky-integrator cascade's continuous impulse
      # response, unit DC gain).
      erlang = lambda do |k, tau, t|
        (t**(k - 1)) * Math.exp(-t / tau) / ((tau**k) * (1..(k - 1)).reduce(1, :*))
      end
      tau = 15.0
      t = 12.0
      expected = tau * (erlang.call(4, tau, t) - erlang.call(6, tau, t))
      assert_in_delta(expected, G.analytic(3, tau, t), 1e-9)
    end
  end

  sub_test_case "#apply" do
    data(FAST_AND_SLOW)
    test "the recursive impulse response matches .analytic within ~2% of its peak" do |n|
      # Reproduces context/motion_energy_detailed.md section 5.2's own
      # validation method: sample the recursive filter's response to a unit
      # impulse over a window long enough (30*tau, the section's own
      # figure) that truncation is negligible, then compare pointwise to
      # the closed form, normalized by the response's own peak (a
      # pointwise *relative* error blows up near h_n's zero crossings even
      # when the absolute mismatch is tiny). At dt = tau/150 this repo's
      # implementation measures ~1.0-1.3% error, in line with the "1.5%
      # or less" figure the referenced project reports.
      tau = 15.0
      dt = 0.1
      steps = (30 * tau / dt).round
      filt = G.new(n: n, tau: tau, dt: dt)
      impulse = Numo::DFloat.zeros(steps)
      impulse[0] = 1.0
      recursive = filt.apply(impulse) / dt
      analytic = Numo::DFloat[*(0...steps).map { |i| G.analytic(n, tau, i * dt) }]
      peak = analytic.abs.max
      max_err = (recursive - analytic).abs.max
      assert_operator(max_err / peak, :<, 0.02, "peak-normalized error")
    end

    data(FAST_AND_SLOW)
    test "has ~zero DC gain over a long enough window (band-pass, section 5.2)" do |n|
      tau = 15.0
      dt = 0.1
      steps = (30 * tau / dt).round
      filt = G.new(n: n, tau: tau, dt: dt)
      impulse = Numo::DFloat.zeros(steps)
      impulse[0] = 1.0
      recursive = filt.apply(impulse) / dt
      assert_in_delta(0.0, recursive.sum * dt, 1e-3, "DC gain (integral of h_n)")
    end

    test "filters a (T,H,W) volume identically to filtering each pixel's own 1D series" do
      filt = G.new(n: 3, tau: 5.0, dt: 0.5)
      steps = 40
      volume = Numo::DFloat.new(steps, 2, 2).rand
      combined = filt.apply(volume)
      2.times do |i|
        2.times do |j|
          pixel_series = volume[true, i, j].dup
          assert_equal(filt.apply(pixel_series).to_a, combined[true, i, j].to_a)
        end
      end
    end
  end

  sub_test_case "#stream" do
    def filter = G.new(n: 3, tau: 5.0, dt: 0.5)

    def volume
      Numo::DFloat.srand(0)
      Numo::DFloat.new(40, 2, 3).rand(-1.0, 1.0)
    end

    def pushed(stream, signal, chunk_sizes)
      start = 0
      parts = chunk_sizes.map do |size|
        part = stream.push(signal[start...(start + size), false])
        start += size
        part
      end
      Numo::DFloat.vstack(parts)
    end

    data("one chunk" => [40], "uneven" => [1, 13, 7, 19], "frame by frame" => [1] * 40)
    test "any chunking gives exactly the whole-signal #apply" do |chunk_sizes|
      assert_equal(filter.apply(volume).to_a, pushed(filter.stream, volume, chunk_sizes).to_a)
    end

    test "filters a 1D series in chunks" do
      series = volume[true, 0, 0].dup
      stream = filter.stream
      joined = stream.push(series[0...15]).to_a + stream.push(series[15..]).to_a
      assert_equal(filter.apply(series).to_a, joined)
    end

    test "streams of one filter do not share state" do
      first = filter.stream
      other = filter.stream
      first.push(volume)
      assert_equal(filter.apply(volume).to_a, other.push(volume).to_a)
    end

    test "init: :first_frame gives ~0 for a constant signal, where :zero rings" do
      constant = Numo::DFloat.new(40, 2, 3).fill(7.0)
      assert_operator(filter.stream(init: :first_frame).push(constant).abs.max, :<, 1e-9)
      assert_operator(filter.stream.push(constant).abs.max, :>, 1.0)
    end

    test "init: :first_frame also joins chunks seamlessly" do
      whole = filter.stream(init: :first_frame).push(volume)
      assert_equal(whole.to_a, pushed(filter.stream(init: :first_frame), volume, [11, 29]).to_a)
    end

    test "raises for an unknown init" do
      assert_raise(ArgumentError) { filter.stream(init: :nope) }
    end

    test "raises when the sample shape changes, and the stream stays usable" do
      stream = filter.stream
      head = stream.push(volume[0...10, true, true])
      assert_raise(ArgumentError) { stream.push(Numo::DFloat.zeros(2, 4, 4)) }
      tail = stream.push(volume[10.., true, true])
      assert_equal(filter.apply(volume).to_a, Numo::DFloat.vstack([head, tail]).to_a)
    end
  end

  sub_test_case "fast/slow quadrature (context/motion_energy_detailed.md section 2/7)" do
    test "n=3 (fast) and n=5 (slow) are ~90 degrees out of phase near 8Hz at tau=20ms" do
      tau = 0.020
      dt = tau / 40.0
      steps = (30 * tau / dt).round
      nu = (0...steps).to_a

      taps_for = lambda do |n|
        filt = G.new(n: n, tau: tau, dt: dt)
        impulse = Numo::DFloat.zeros(steps)
        impulse[0] = 1.0
        filt.apply(impulse)
      end

      x = Numo::DFloat[8.0 * dt]
      fast_resp = Spwf::Dtft.dtft_1d(taps_for.call(3), nu, x)[0]
      slow_resp = Spwf::Dtft.dtft_1d(taps_for.call(5), nu, x)[0]
      phase_diff = (Math.atan2(fast_resp.imag, fast_resp.real) - Math.atan2(slow_resp.imag, slow_resp.real)) *
                   180 / Math::PI
      phase_diff += 360 while phase_diff < -180
      phase_diff -= 360 while phase_diff > 180
      assert_in_delta(90.0, phase_diff, 5.0)
    end
  end
end
