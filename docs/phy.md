# 物理层模型与推导

本文对应 `src/lora_phy/chirp.py`、`channel.py`、`sync.py` 和 `frame.py`，说明代码里的每个公式从哪里来、哪些东西还没建模。

## 1. 符号与 chirp

LoRa 用 chirp 扩频（CSS）承载符号。一个符号有 `N = 2^SF` 个 chip，占用带宽 `BW`，持续 `T_s = N / BW`。基带采样率取 `BW`，每个 chip 一个复采样，一个符号就是 `N` 个采样。

基础 up-chirp 的瞬时频率从 `-BW/2` 线性扫到 `+BW/2`。以 `t = n / BW` 代入相位积分并去掉常数项，第 `n` 个采样的离散形式为

```
c[n] = exp( j·π·n·(n - N) / N ),   n = 0 … N-1
```

符号 `k ∈ [0, N)` 是基础 chirp 在时间上**向前循环移动** `k` 个 chip：

```
s_k[n] = c[(n + k) mod N]
```

对应 `np.roll(upchirp(sf), -k)`。这是本仓库的下标约定；不同文献可能取相反方向，但解调后的 FFT 峰值下标会随之变为 `N - k`。

## 2. 解调：dechirp + FFT

接收窗口乘以基础 chirp 的共轭（dechirp）：

```
y[n] = s_k[n] · conj(c[n])
```

分两段看，`n < N - k` 时 `n + k < N`，直接展开：

```
y[n] = exp( j·π·[(n+k)(n+k-N) - n(n-N)] / N )
     = exp( j·(2πkn/N + πk²/N - πk) )
```

`n ≥ N - k` 时 `n + k` 回绕一个周期，展开后得到 `exp(j·(2πkn/N + φ'))`，其中 `φ'` 与前一段的常数相位 `πk²/N - πk` 相差 `2π(N - k)`，即模 `2π` 相同。两段在回绕点**没有相位跳变**，整个符号的 dechirp 结果是一个频率为 `k/N` 的单音。

因此对 `y` 做 `N` 点 FFT，幅度谱的峰值落在第 `k` 个 bin：

```
k̂ = argmax_m |FFT(y)[m]|²
```

这就是 `demodulate()` / `demodulate_batch()` 做的事。

## 3. 处理增益与门限

未归一化 FFT 把 `N` 个单位幅度采样相加，信号 bin 的幅度约为 `N`，功率 `N²`；每个采样方差为 `σ²` 的白噪声，其每个 FFT bin 的功率期望为 `N·σ²`。所以判决 bin 上的信噪比是

```
SNR_fft = N² / (N·σ²) = N · (1/σ²)
```

信号采样功率为 1，`σ²` 就是噪声功率，`1/σ²` 即采样 SNR。于是

```
SNR_fft[dB] = SNR[dB] + 10·log10(N) = SNR[dB] + 3·SF
```

`3·SF` 就是 `PhyParams.processing_gain_db`。要可靠区分 `N - 1` 个噪声 bin 和信号 bin，光有增益还不够：`N - 1` 个指数分布的噪声 bin，其最大值的功率期望约为单 bin 的 `ln N` 倍，所以门限大致是处理增益减去 `10·log10(ln N)`，再留几个 dB 的余量。这个修正让每个 SF 的台阶略小于 3 dB。

用 `python -m lora_phy sweep --sf 7 9 12 --snrs -28 -26 -24 -22 -20 -18 -16 -14 -12 -10 -8 --symbols 300` 实测（seed 1，每点 300 个符号），SER 从高到低跨过 0.5 的位置约为

| SF | SER ≈ 0.5 的 SNR | SER < 0.01 的 SNR |
| --- | --- | --- |
| 7 | 约 -15 dB | 约 -9 dB |
| 9 | 约 -19 dB | 约 -14 dB |
| 12 | 约 -27 dB | 约 -23 dB |

每升一个 SF 门限低 2.5–3 dB：处理增益给 3 dB，竞争 bin 数翻倍吃掉约 0.5 dB。SX1276 手册给出的 SNR_min 是 -17.5 dB（SF7）到 -30 dB（SF12），比这里的 SER ≈ 0.5 门限好 3–4 dB，因为手册数字包含 Gray 编码、交织和 Hamming 前向纠错带来的增益，这些本仓库还没有实现。所以当前模型的门限偏保守，台阶形状和手册一致。

## 4. 噪声模型

`channel.awgn()` 生成独立复高斯噪声，I、Q 各自方差为 `σ²/2`，总方差

```
σ² = 10^(-SNR/10)
```

这里的 SNR 是"信号功率 / 带宽 BW 内的噪声功率"，和手册里 LoRa 的 SNR 定义一致（基带采样率就是 BW）。

## 5. 帧结构与前导码同步

`frame.build_frame()` 按下面的顺序拼帧：

| 部分 | 长度（符号） | 波形 |
| --- | --- | --- |
| 前导码 | `n_preamble`（默认 8） | 基础 up-chirp 重复 |
| 同步字 | 2 | up-chirp，符号值由同步字高、低 4 位线性映射 `nibble·N/16` |
| SFD | 2.25 | down-chirp（基础 up-chirp 的共轭），最后一段截取 1/4 |
| 数据 | `n_symbols` | 普通符号 |

第一个数据符号从帧起点之后 `(n_preamble + 4.25)·N` 个采样开始。同步字只实现了线性映射，接收端不解码同步字；Semtech 的精确映射留待 issue #2 一起处理。

### 5.1 为什么前导码的 bin 只取决于帧起点

`sync.dechirp_stream()` 用按固定网格重复的基础 up-chirp 共轭去解调整条流：`y[s] = r[s]·conj(c[s mod N])`。前导码第 `i` 个 chirp 从 `F + iN` 开始，所以在该 chirp 内 `r[s] = c[(s - F) mod N]`，于是

```
y[s] = c[(s - F) mod N] · conj(c[s mod N])
```

把 `n = s mod N` 代入并分 `n < F mod N` 与 `n ≥ F mod N` 两段展开，两段都是频率为 `-(F mod N)/N` 的单音，且常数相位相差 `2π` 的整数倍。因此**整条前导码在解调后是同一个 bin 的单音，bin 下标为 `(-F) mod N`，和窗口从哪里开始无关**。这是下面两步检测的基础。

### 5.2 两步检测

1. **投票选 bin。** 在偏移为 0 的网格上对每个完整窗口做 FFT。一个窗口的"峰值占比"定义为峰值 bin 功率 / 总功率（Parseval 下总功率为 `N·Σ|y|²`），噪声单独存在时每个 bin 平均占 `1/N`，所以只有峰值占比 ≥ `3/N` 的窗口有投票权。前导码的 8 个窗口给同一个 bin 投票，数据符号的票分散在随机 bin 上，因此得票最多的 bin 就是前导码 bin `b*`。
2. **在 `b*` 上找运行段。** 由 5.1，`b* = (-F) mod N`，所以对齐到帧的网格起点偏移就是 `δ = (-b*) mod N`，不需要再搜索偏移。沿这条网格，`bin_share()` 用累加和一次算出每个窗口在 `b*` 上的能量占比（解调后的流乘以该 bin 的复指数后做滑动求和），再取连续 `n_preamble` 个窗口的平均占比最大的位置作为帧起点。

### 5.3 检测门限

纯噪声下 8 个窗口在某个 bin 上的平均占比超过 `4/N` 的概率约为 `1e-7`，所以 `find_preamble()` 要求最佳运行段的平均占比 ≥ `4/N`（`min_ratio`）。有信号时对齐窗口的占比约为 `(1 + σ²/N)/(1 + σ²)`，于是检测条件是

```
(N + σ²) / (1 + σ²) ≥ 4   ⇒   σ² ≤ (N - 4) / 3
```

SF7 对应 SNR ≳ -16 dB，实测 −10 dB 时运行段均值是噪声底的 12.6 倍，−15 dB 时约 4 倍，刚过门限；SF12 在 −18 dB 仍有 48 倍。前导码检测比单个符号的解调门限更依赖 SNR，因为这里只用了 8 个前导码符号做能量判决，没有编码增益。

## 6. 还没有建模的部分

- Gray 编码、对角交织、Hamming 码（CR 4/5 … 4/8）和数据白化
- 载波频偏（CFO）、采样钟偏差（SFO）、相位噪声
- 多径、阴影、衰落（只有 AWGN）
- 同频干扰与碰撞捕获
- 同步字的 Semtech 精确映射与解码

## 参考资料

- Semtech, AN1200.22 *LoRa Modulation Basics*.
- Semtech, SX1276/77/78/79 Datasheet, Rev. 7（2020-05），第 20–21 页灵敏度与 SNR_min 表。
- M. S. Elshabrawy, J.-P. Robert, "Closed-Form Approximation of LoRa Modulation BER Performance," *IEEE Communications Letters*, 2018.
- J. Tapparel, O. Afisiadis, P. Mayoraz, A. Balatsoukas-Stimming, "An Open-Source LoRa Physical Layer Prototype on GNU Radio," *SPINCOM*, 2017.
