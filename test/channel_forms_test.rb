# frozen_string_literal: true

require "test_helper"

class ChannelFormsTest < Test::Unit::TestCase
  Forms = Spwf::ChannelForms

  # Every pair of n = 5 with a direction: 48 pairs, 96 filters.
  def pairs(n = 5)
    inner = (1...n).to_a.product((1...n).to_a, [false, true]).map do |k, l, mirror|
      Spwf::QuadraturePair.quadrature_pair_2d_full(n, k, l, mirror: mirror)
    end
    inner + [0, n].product((1...n).to_a, %i[x y]).map do |edge, l, axis|
      Spwf::QuadraturePair.quadrature_pair_lambda_g(n, edge, l, osc_axis: axis)
    end
  end

  def signed(count, seed: 1)
    random = Random.new(seed)
    Array.new(count) { (random.rand * 2) - 1 }
  end

  # The weighted sums of 2 (fe^2 + fo^2 + se^2 + so^2) and 4 (fe so - fo se)
  # pair by pair, of patches fast and slow [y, x].
  def by_pairs(pairs, weights, fast, slow, level: nil)
    values = pairs.zip(weights).map do |pair, weight|
      norm = level ? Spwf::Levels.norm(pair.p, level, n: pair.n) : 1.0
      responses = [fast, slow].product([pair.p, pair.q]).map { |patch, w| (patch * w.transpose).sum / norm }
      fe, fo, se, so = responses
      [weight * 2 * responses.sum { |response| response**2 }, weight * 4 * ((fe * so) - (fo * se))]
    end
    values.transpose.map(&:sum)
  end

  def patches(n, seed: 3)
    Numo::NArray.srand(seed)
    Array.new(2) { Numo::DFloat.new(n + 1, n + 1).rand }
  end

  def value(a, form, b) = a.flatten.dot(form.dot(b.flatten))

  data("n = 5" => [5, nil], "n = 4" => [4, nil], "level 3, normalized" => [5, 3])
  test "the forms are the weighted sums of the pairs" do |(n, level)|
    weights = signed(pairs(n).size)
    fast, slow = patches(n)
    options = level ? { level: level, normalize: true } : {}
    forms = Forms.new(pairs(n), **options)
    sum, opponent = by_pairs(pairs(n), weights, fast, slow, level: level)
    form = forms.sum(weights)
    assert_in_delta(1.0, (value(fast, form, fast) + value(slow, form, slow)) / sum, 1e-10)
    assert_in_delta(1.0, value(fast, forms.opponent(weights), slow) / opponent, 1e-10)
  end

  data("equal" => false, "of both signs" => true)
  test "the squares and planes give the forms back, by 35 filters and at most 18 planes" do |mixed|
    forms = Forms.new(pairs)
    weights = mixed ? signed(48) : [1.0] * 48
    form = forms.sum(weights)
    rows, signs = Forms.squares(form)
    assert_equal([35, 36], rows.shape)
    assert_equal(mixed ? [-1.0, 1.0] : [1.0], signs.uniq.sort)
    back = (rows * Numo::DFloat.cast(signs).reshape(35, 1)).transpose.dot(rows)
    assert_operator((back - form).abs.max, :<, 1e-12 * form.abs.max)

    form = forms.opponent(weights)
    a, b = Forms.planes(form)
    assert_operator(a.shape[0], :<=, 18)
    back = a.transpose.dot(b) - b.transpose.dot(a)
    assert_operator((back - form).abs.max, :<, 1e-12 * form.abs.max)
  end

  data("own filters" => 2, "those of the pairs" => 4)
  test "#squares and #planes give each of several weights" do |count|
    forms = Forms.new(pairs)
    list = Array.new(count) { |k| signed(48, seed: k) }
    fast, slow = patches(5).map(&:flatten)
    rows, factors = forms.squares(list)
    assert_equal(count == 2 ? 70 : 96, rows.shape[0])
    sums = factors.dot((rows.dot(fast)**2) + (rows.dot(slow)**2))
    a, b, factors = forms.planes(list)
    assert_operator(a.shape[0], :<=, 48)
    opponents = factors.dot((a.dot(fast) * b.dot(slow)) - (b.dot(fast) * a.dot(slow)))
    list.each_with_index do |weights, k|
      sum, opponent = by_pairs(pairs, weights, *[fast, slow].map { |patch| patch.reshape(6, 6) })
      assert_in_delta(sum, sums[k], 1e-9 * factors.abs.max * sums.abs.max)
      assert_in_delta(opponent, opponents[k], 1e-9 * sums.abs.max)
    end
  end

  test "weights of zero give one filter of zeros" do
    forms = Forms.new(pairs)
    rows, factors = forms.squares([[0.0] * 48])
    assert_equal([[1, 36], [1, 1]], [rows.shape, factors.shape])
    assert_equal([0.0, 0.0], [rows.abs.max, forms.planes([[0.0] * 48]).first.abs.max])
  end

  test "raises ArgumentError for no pairs, mixed degrees and a wrong number of weights" do
    assert_raise(ArgumentError) { Forms.new([]) }
    assert_raise(ArgumentError) { Forms.new([pairs(4).first, pairs(5).first]) }
    assert_raise(ArgumentError) { Forms.new(pairs).sum([1.0] * 47) }
  end
end
