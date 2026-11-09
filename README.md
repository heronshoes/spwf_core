# spwf_core

Simple Pinwheel Framelet (Arai & Arai 2009) のフィルタバンクと、Adelson & Bergen (1985) の
motion energyモデルを、Numoだけで使うためのライブラリ。研究用コード（`spwf_rb`本体）から
切り出した、外部プロジェクト向けの部分である。RubyGemsには公開していない。

## 導入

```ruby
# Gemfile（パスは利用側の配置に合わせる）
gem "spwf_core", path: "../spwf_rb/core"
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
| `Spwf::Validate`, `Spwf::Error` | 引数検査、例外の基底 |

`require "spwf/torch"`（利用側のGemfileに`torch-rb`が必要）:
上記に加えて`Spwf::PyramidCascade`、`Spwf::GroupedConv`、`Spwf.depthwise_conv_weight`。

軸の規約: フィルタのテンソルは軸0が`nu`(x)、軸1が`lambda`(y)。動画フレームは`[t, y, x]`で索引する。

## 開発

```sh
bundle install && bundle exec rake               # LibTorchなしで検証する
SPWF_WITH_TORCH=1 bundle install                 # spwf/torchのテストも含める
SPWF_WITH_TORCH=1 bundle exec rake
```

`spwf_rb`本体の`rake test`もこのディレクトリのテストを実行する。
