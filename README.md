# spwf_core

Simple Pinwheel Framelet (Arai & Arai 2009) のフィルタバンクと、Adelson & Bergen (1985) の
motion energyモデルを、Numoだけで使うためのライブラリ。RubyGemsには公開していない。

## 導入

```ruby
# Gemfile（refは使うコミットに固定する）
gem "spwf_core", git: "https://github.com/heronshoes/spwf_core.git", ref: "..."
```

## 使い方

```ruby
require "spwf/core"

bank = Spwf::FilterBank.new(n: 5)
mogmra = Spwf::Mogmra.new(bank: bank, size: [64, 64])
levels = mogmra.decompose(Numo::DFloat.new(64, 64).rand, level: 2)
levels[0]["G_0_2"] # => 第1段のチャンネルG_0_2の出力 (64, 64)

spatial = Spwf::QuadraturePair.quadrature_pair_lambda_g(5, 0, 2, osc_axis: :y)
fast = Spwf::GammaCascadeFilter.new(n: 3, tau: 5.0, dt: 1.0)
slow = Spwf::GammaCascadeFilter.new(n: 5, tau: 5.0, dt: 1.0)
energy = Spwf::MotionEnergy.new(spatial: spatial, fast: fast, slow: slow)
energy.energy(frames) # frames: Numo::DFloat (T, H, W)
# => { preferred:, opposite:, opponent: } いずれも (T, H, W)

# 動画を分割して流すときは、時間フィルタの状態を持ち越す
stream = energy.stream
chunks.each { |chunk| stream.push(chunk) } # 各chunkは (T, H, W)、戻り値はenergyと同じHash
```

`stream`はどの長さに分割しても`energy`に一括で渡した結果と完全に一致する。`stream(init: :first_frame)`は
最初のフレームが以前から続いていたものとして始めるので、静止した背景で開始直後の過渡応答が出ない
（既定の`init: :zero`は`energy`と同じく静止状態から始める）。

### Torch（GPU）版のmotion energy

`Spwf::TorchMotionEnergy`は、直交ペアの集合をまとめて多重解像度の1レベルに当て、τごとのmotion energyを出す
（`require "spwf/torch"`）。各ペアの値は`Spwf::MotionEnergy`の`opponent`（= preferred − opposite）と
preferred + oppositeに一致する（float32の丸めの範囲で）。

```ruby
require "spwf/torch"

bank = Spwf::TorchMotionEnergy.new(pairs, level: 3, taus: [0.5, 2.0], normalize: true,
                                   decimate: true, device: "cuda")
stream = bank.stream(init: :first_frame)
stream.push(frames, batch: 10) do |tau, range, opponent, sum|
  # opponent, sum: (range.size, ペア数, h, w) のfloat32テンソル（frames[range]の分）
end
stream.push(frames) # => { tau => { opponent: (T, P, h, w), sum: (T, P, h, w) } }

# 複数レベルで同じ動画を処理するときは、細かいレベルの低域を粗いレベルに渡せる
reduced = bank3.reduce(frames)                    # レベル3まで低域を通したフレーム
stream3.push(reduced, from_level: 3) { ... }
stream4.push(reduced, from_level: 3) { ... }      # 残りの1段だけ
```

- `frames`は`(T, H, W)`の`Torch::Tensor`か`Numo::NArray`。塊（`push`の単位）・`batch`の大きさによらず、結果はfloat32の丸めの範囲で同じ
  （時間フィルタは最大16フレームのブロックごとに1回の行列積なので、ブロックの切れ目で丸めが変わり、ビット同一ではない。
  どの切り方でもfloat64の値との相対差は約1e-5以内）。
- `from_level: k`は、`frames`がレベルkのバンク（同じ`n`・`decimate`）の`reduce`の出力であることを示し、残りの低域だけを通す。
  全画面から通した場合とビット同一。`Numo`のフレームを複数のバンクに渡すと、バンクごとにGPUへ転送するので、
  `Torch::Tensor`にしてから渡すか、`from_level:`で共有すること。
- `decimate: true`はピラミッド（レベルjで`h, w = ceil(H / 2^(j-1)), …`）、`false`はà trous（全画面のまま、
  `Mogmra`のレベルjを枠の外0で計算したもの）。ピラミッドは、境界から離れた所で、à trousの値を2^(j-1)ごとに標本化したものに一致する。
- 低域は`F_0_0`（DCの利得2）。`normalize: true`は各ペアを、そのレベルの実効核（全画面での核）のノルム
  （`Spwf::Levels.norm`）で割る。白色雑音への応答がペアの間でそろい、低域の利得の約束にもよらなくなる。
- 出力の添字の全画面での位置は`bank.position(index)`（`Spwf::Levels.position`）。
- `yield`で渡したテンソルはライブラリー側で書き換えないので、そのまま保持してよい（保持した分のGPUメモリは残る）。
  既定（`collect_garbage: true`）では、τと`batch`ごとにマイナーGCを走らせて一時テンソルを解放する
  （torch-rbはRubyのGCでしかテンソルを解放しない）。整数kなら（`batch`, τ）のk回に1回、`false`なら走らせない。
- ペアの重み付き和が欲しいときは、`(sum * w).sum(1)`を重みごとに繰り返すより、重みを`(K, P)`にまとめて
  `w.matmul(sum.flatten(2))`（`(B, K, h × w)`）とする方が速い（レベル3・2フレームで、5本分が約3.3 ms → 0.30 ms）。
  1〜2本だけなら、次の`TorchChannelSums`の方がさらに速い。
- メモリは`batch × ペア数 × h × w`に比例する。1920×1080のà trousでは`batch: 1`（〜2）にすること。
  GPUのメモリを超えると極端に遅くなる（RTX 3060、レベル3で`batch: 5`は約60倍遅い）。

速さ（RTX 3060、1920×1080の10フレーム、48ペア、レベル3のτ 0.5・2とレベル4のτ 0.5、正規化つき、
フレームはGPU上、`scripts/torch_motion_energy_bench.rb`）: ピラミッド（`batch: 2`）約0.06〜0.07秒、à trous（`batch: 1`）約1.0秒。

### ペアの重み付き和だけが要るとき

`Spwf::TorchChannelSums`は、`sum`・`opponent`のペアにわたる重み付き和を、ペアごとの値を作らずに計算する（GPU・CPUとも）。
重み付き和はフィルタの下の画素の二次形式なので、n = 5なら、ペアが何個でも和1つは最大35枚、`opponent`1つは最大36枚のフィルタで済む
（48ペアをそのまま計算すると96枚）。値は`push`の出力を重み付きで足したものと、float32の丸めの範囲で一致する。

```ruby
sums = Spwf::TorchChannelSums.new(bank, sum: { energy: [1.0] * bank.num_pairs }, opponent: { x: wx, y: wy })
stream = bank.stream(init: :first_frame)
stream.responses(frames).each do |tau, (fast, slow)| # pushの代わりに、時間フィルタの出力(T, h, w)だけを得る
  sums.maps(fast, slow, batch: 2)        # => { energy: (T, h, w), x: (T, h, w), y: (T, h, w) }
  sums.at(fast, slow, [[t, y, x], ...])  # => { energy: (N), x: (N), y: (N) }  その画素だけ
end
```

- 重みはペアごとに1つで、負でもよい。一緒に求める和が増えると利点は減り、フィルタの合計がペア自身のフィルタより多くなるときは
  ペア自身のフィルタを使う（`num_filters`で分かる）。
- 全画素で要る和だけを`maps`で求め、極大の位置などでしか読まない値は、別の`TorchChannelSums`の`at`で求めるとよい。

速さ（1フレームあたりms、48ペア、レベル3 = 480×270、2フレームずつ、時間フィルタ込み、`scripts/torch_channel_sums_bench.rb`）:

| 求めるもの | GPU（RTX 3060）`push`して足す | `maps` | CPU（i7-8700K）`push`して足す | `maps` |
|---|---|---|---|---|
| 和1つ（重み1） | 1.8 | 0.6 | 71 | 29 |
| 和2つ | 2.0 | 1.7 | 70 | 58 |
| `opponent`1つ | 1.9 | 0.6 | 72 | 20 |

200画素だけの`at`は、GPUで約0.7〜0.9、CPUで約1.3〜1.7。

## 公開API

`require "spwf/core"`（依存はNumo系のみ）:

| 定数 | 内容 |
|---|---|
| `Spwf::FilterBank` | 次数nのフィルタバンク |
| `Spwf::DecimationMatrices` | 間引き行列（既定は`RECTANGULAR`） |
| `Spwf::FilterMath` | フィルタ係数の閉形式 |
| `Spwf::Dtft` | 離散時間フーリエ変換の補助 |
| `Spwf::QuadraturePair` | 実FIRフィルタの直交ペア |
| `Spwf::Mogmra` | シフト不変の多重解像度分解（`M_r`専用） |
| `Spwf::GammaCascadeFilter` | ガンマ差分の時間フィルタ（再帰実装） |
| `Spwf::MotionEnergy` | 方向対向エネルギー |
| `Spwf::Levels` | 多重解像度のレベルjの実効核・そのノルム・出力の位置 |
| `Spwf::ChannelForms` | ペアの重み付き和の二次形式と、それを与える最少のフィルタ |
| `Spwf::Validate`, `Spwf::Error` | 引数検査、例外の基底 |

`require "spwf/torch"`（利用側のGemfileに`torch-rb`が必要）:
上記に加えて`Spwf::TorchMotionEnergy`、`Spwf::TorchChannelSums`、`Spwf::PyramidCascade`、`Spwf::GroupedConv`、`Spwf.depthwise_conv_weight`。

軸の規約: フィルタのテンソルは軸0が`nu`(x)、軸1が`lambda`(y)。動画フレームは`[t, y, x]`で索引する。

## 開発

```sh
bundle install && bundle exec rake               # LibTorchなしで検証する
SPWF_WITH_TORCH=1 bundle install                 # spwf/torchのテストも含める
SPWF_WITH_TORCH=1 bundle exec rake
```

`rake`はテストとRuboCopを実行する。`spwf/torch`のテストは`torch-rb`がbundleにあるときだけ走る
（LibTorchの版は`torch-rb`の版に合わせる。0.26系は2.14.0）。
