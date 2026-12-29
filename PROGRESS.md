# 进度

> 最后更新：2026-12-29

## 现在

- [x] chirp 合成：基础 up-chirp、符号循环移位、多符号拼接
- [x] 解调：dechirp + FFT，无噪声时精确还原符号
- [x] AWGN 信道：按 SNR 设定复噪声方差
- [x] SER 随 SNR 扫描（`lora-phy sweep`），结果写入 CSV/JSON
- [x] 帧同步：前导码 bin 投票 → 对齐网格 → 帧起点；整帧解码 `lora-phy sync`（#1）
- [x] 编码链：Hamming 校验（CR 1–4）、对角交织、Gray 映射；编码增益测量 `lora-phy coding`（#2）
- [x] 绘图 `lora-phy plot`：SER / BLER 曲线、chirp 时频图，输出 docs/assets（#3）
- [x] 非理想信道：频偏估计与补偿（同步字判别 ±0.5 bin 歧义）、采样钟偏差、两径多径的测量 `lora-phy impair`（#4）
- [x] 74 个测试；ruff 通过；CI
- [x] 推导与约定文档 `docs/phy.md`
- [ ] 数据白化；帧头低速率编码块接入组帧；用同步字 / SFD 区分整数频偏与定时
- [ ] 定时 / 多径补偿；用实测信号（SDR 采集）验证

## 参考结果（AWGN，seed 1，每点 300 符号）

| SF | SER ≈ 0.5 的 SNR | SER < 0.01 的 SNR |
| --- | --- | --- |
| 7 | 约 -15 dB | 约 -9 dB |
| 9 | 约 -19 dB | 约 -14 dB |
| 12 | 约 -27 dB | 约 -23 dB |

每升一个 SF 门限低 2.5–3 dB；手册 SNR_min 比这里好 3–4 dB（未实现编码增益）。

## 下一步

1. 用同步字 / SFD 的 down-chirp 区分整数频偏与定时偏差。
2. 数据白化、帧头低速率编码块接入组帧。
3. 定时 / 多径补偿；有条件时用 SDR 采集实测信号对照。
4. 对照 lora-sensor-node 的"余量 → 成功率"映射，决定那边是否改用本仓库的 SER 曲线。

## 命令

```bash
.venv\Scripts\python -m pytest -q
.venv\Scripts\python -m lora_phy demod --sf 7 --snr -10
.venv\Scripts\python -m lora_phy sync --sf 7 --snr -10
.venv\Scripts\python -m lora_phy coding --sf 7 --cr 0 1 2 3 4 --snrs -12 -10 -8 --blocks 100
.venv\Scripts\python -m lora_phy plot --ser output/ser.csv --coding output/coding.csv --chirp-sf 7
.venv\Scripts\python -m lora_phy impair --kind cfo --values 0 0.25 0.5 1 8 32
.venv\Scripts\python -m lora_phy sweep --sf 7 9 12 --snrs -28 -26 -24 -22 -20 -18 -16 -14 -12 -10 -8 --symbols 300 --out output/ser.csv --summary output/ser.json
```
