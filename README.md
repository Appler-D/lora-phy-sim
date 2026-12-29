# LoRa PHY Sim

LoRa 物理层基带仿真：chirp 调制、AWGN 信道、dechirp + FFT 解调，以及符号错误率（SER）随 SNR 的曲线。Python + NumPy，不依赖硬件或 SDR。

> 这是毕业设计"LoRa 低功耗传感网络"的物理层部分，与网络层仿真 [lora-sensor-node](https://github.com/Appler-D/lora-sensor-node) 配套：那边回答"丢包、重传、功耗之间怎么取舍"，这边回答"一个符号在噪声里到底能不能解出来、门限在哪、每个 SF 差多少"。
>
> 现在的状态：chirp 合成、AWGN、解调、SER 扫描、整帧同步与解码（`lora-phy sync`）、编码链与编码增益测量（`lora-phy coding`）、频偏/采样钟偏差/多径的测量与频偏补偿（`lora-phy impair`、`lora-phy sync --compensate`）、文档绘图（`lora-phy plot`）可运行，有单元测试和 CI；白化、帧头低速率块、定时/多径补偿、实测都还没做。

## 它回答什么问题

- 一个 LoRa 符号在给定 SNR 下解对的概率是多少？
- SF 每升一档，解调门限是否正好低 3 dB（处理增益 `10·log10(2^SF)`）？
- 前导码同步、Hamming + 交织各能换回多少 dB？
- 载波频偏、采样钟偏差、多径分别怎样伤害解调，哪些能补回来？
- 网络层仿真里"RSSI 比灵敏度低多少 dB 就开始丢"的假设，在物理层看是否合理？

## 快速开始

```bash
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -e ".[dev]"

# 一个随机符号过 AWGN 再解出来
.venv\Scripts\python -m lora_phy demod --sf 7 --snr -10

# 组一帧（前导码 + 同步字 + SFD + 8 个随机符号），埋进噪声和随机长度的静默里，找帧起点并解码
.venv\Scripts\python -m lora_phy sync --sf 7 --snr -10

# 加半个 bin 的载波频偏：不补偿会错，加 --compensate 用前导码相位估计并去掉
.venv\Scripts\python -m lora_phy sync --sf 7 --snr -8 --cfo 0.5 --compensate

# 频偏 / 采样钟偏差 / 多径下的整帧误码率
.venv\Scripts\python -m lora_phy impair --kind cfo --values 0 0.25 0.5 1 8 32

# 编码链：无编码与 CR 4/5…4/8 的块错误率随 SNR（每块 7 个半字节）
.venv\Scripts\python -m lora_phy coding --sf 7 --cr 0 1 2 3 4 --snrs -12 -10 -8 --blocks 100

# SER 随 SNR 扫描：SF7 / 9 / 12，每个点 200 个符号
.venv\Scripts\python -m lora_phy sweep --sf 7 9 12 --symbols 200 --out output/ser.csv --summary output/ser.json

# 绘图（需要 matplotlib：pip install -e ".[plots]"），输出到 docs/assets
.venv\Scripts\python -m lora_phy plot --ser output/ser.csv --coding output/coding.csv --chirp-sf 7

# 测试
.venv\Scripts\python -m pytest -q
```

固定 seed，结果可复现。`--json` 输出机器可读的解调结果。

## 结果示例

AWGN 信道，seed 1，每个点 300 个随机符号的 SER：

| SNR (dB) | SF7 | SF9 | SF12 |
| --- | --- | --- | --- |
| -28 | 0.987 | 0.983 | 0.640 |
| -24 | 0.983 | 0.923 | 0.087 |
| -20 | 0.923 | 0.607 | 0.000 |
| -16 | 0.687 | 0.063 | 0.000 |
| -12 | 0.167 | 0.000 | 0.000 |
| -8 | 0.003 | 0.000 | 0.000 |

- SER 跨过 0.5 的门限：SF7 约 -15 dB，SF9 约 -19 dB，SF12 约 -27 dB；每升一个 SF 低 2.5–3 dB（处理增益 3 dB，竞争的噪声 bin 数翻倍吃掉约 0.5 dB）。
- SX1276 手册的 SNR_min（SF7 -17.5 dB … SF12 -30 dB）比这里好 3–4 dB，差额来自 Gray 编码、交织和 Hamming 纠错，本仓库尚未实现。

> 这是仿真结果，不是实测；复现命令见 `docs/phy.md`。下图由同一组数据生成，没有观察到错误的点画在纵轴底部 10⁻³ 处。

![SER versus SNR](docs/assets/ser_vs_snr.png)

编码链（SF7，每块 7 个半字节，每点 100 块）的块错误率：

| 编码 | 每块符号数 | BLER @ -12 dB | BLER @ -10 dB | BLER @ -8 dB |
| --- | --- | --- | --- | --- |
| 无编码（对照） | 4 | 0.610 | 0.190 | 0.010 |
| CR 4/7（Hamming 7/4） | 7 | 0.350 | **0.010** | 0.000 |
| CR 4/8（Hamming 8/4） | 8 | 0.400 | 0.030 | 0.000 |

以 BLER 0.01 为准，CR 4/7 的编码增益约 2 dB；CR 4/8 在 AWGN 下反而略差，因为它多出的校验位只检测不纠正双错。完整表格与解释见 `docs/phy.md` 第 6 节。

![Block error rate versus SNR](docs/assets/bler_vs_snr.png)

一个 SF7 符号的时频图（左）和解调后的谱（右）：chirp 从 −BW/2 扫到 +BW/2 并回绕，dechirp 之后全部能量落在一个 bin 上，这个 bin 就是符号值。

![Chirp time-frequency view and dechirped spectrum](docs/assets/chirp_sf7.png)

## 怎么工作

每个符号是 `2^SF` 个 chip 的 chirp，符号值 `k` 就是基础 up-chirp 在时间上循环移动 `k` 个 chip。接收端乘以基础 chirp 的共轭把符号变成一个单音，再做 `2^SF` 点 FFT，峰值所在的 bin 就是符号值。AWGN 的噪声方差由 SNR 决定，解调门限约为 `10 dB - 3·SF`。

整帧同步先用"同一个 bin 连续出现"认出前导码，再由该 bin 反推帧起点对 `2^SF` 的余数，沿对齐网格找到帧的绝对位置，之后逐符号解调。

推导、下标约定、和 SX1276 手册 SNR_min 的对照、以及未建模的部分见 [docs/phy.md](docs/phy.md)。

## 和 lora-sensor-node 的关系

| | lora-phy-sim | lora-sensor-node |
| --- | --- | --- |
| 层次 | 物理层：一个符号 | 网络层：几十个节点、重传、功耗 |
| 输出 | SER 随 SNR 的曲线 | PDR、时延、电池寿命 |
| 信道 | AWGN | 对数距离路径损耗 + 阴影 + 灵敏度 |
| 连接点 | 本仓库的 SER 门限，用来检验那边的"余量 → 成功率"映射是否合理 | |

两个仓库共用 LoRa 参数约定（SF 7–12、125 kHz 带宽、符号长度 `2^SF / BW`）。

## 目录

| 路径 | 说明 |
| --- | --- |
| `src/lora_phy/chirp.py` | chirp 合成、dechirp + FFT 解调、符号参数 |
| `src/lora_phy/channel.py` | AWGN、载波频偏、采样钟偏差、两径多径 |
| `src/lora_phy/coding.py` | Hamming 校验、对角交织、Gray 映射 |
| `src/lora_phy/measure.py` | 符号错误率与编码链块错误率测量 |
| `src/lora_phy/plot.py` | SER / BLER 曲线、chirp 时频图（可选依赖 matplotlib） |
| `src/lora_phy/sync.py` | 前导码 bin 投票、对齐网格、帧起点检测 |
| `src/lora_phy/frame.py` | 组帧（前导码 / 同步字 / SFD / 数据）与整帧解码 |
| `src/lora_phy/measure.py` | 符号错误率、编码链块错误率、非理想信道下的整帧误码率测量 |
| `src/lora_phy/sync.py` | 前导码 bin 投票、对齐网格、帧起点检测 |
| `src/lora_phy/frame.py` | 组帧（前导码 / 同步字 / SFD / 数据）与整帧解码 |
| `src/lora_phy/cli.py` | `lora-phy demod` / `sync` / `coding` / `impair` / `sweep` / `plot` |
| `docs/phy.md` | 推导、约定、参考资料 |
| `tests/` | 单元测试 |
| `PROGRESS.md` | 进度与下一步 |

## 许可证

MIT
