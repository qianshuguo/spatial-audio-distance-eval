# 干声预处理与 FOA / HOA 渲染

把干声（VCTK、NIGENS）与 `datasets/mp3d-sealed_room-rirs-order3` 中的三阶 RIR（9 个房间 × 11 个距离）卷积。

## 响度标准（固定，不再改动）

- 干声 RMS = **-28 dBFS**，所有数据集相同。
- 卷积后峰值不得超过 **-1 dBFS**。每个声源都与**全部** RIR 试卷积，任何一个超过，整个声源就剔除，不保留任何房间或距离。
- 卷积后不做任何处理：不归一化、不加增益、不限幅。距离和房间造成的响度差原样保留。

## 1. 预处理

```bash
python repo/scripts/prepare_sources.py VCTK_20
python repo/scripts/prepare_sources.py NIGENS
```

输入是 `datasets/` 下的文件夹名或任意路径，支持 WAV 和 FLAC；`--match '*mic2*'` 可只取部分文件。输出到 `datasets/<名称>-preprocessed`，不覆盖已有结果。步骤：

1. 混成单声道，重采样到 44.1 kHz。
2. 切掉头尾的近静音（比最响的 20 ms 低 50 dB 以上）。中间的停顿保留。
3. 仍长于 10 秒的，保留有声部分最多的 10 秒（并列时取最早的）；短的保持原长，不补零。如果裁剪处正好切断声音，加 10 ms fade 防止“咔”声；自然的开头和结尾不加 fade。
4. RMS 调到 -28 dBFS。计算时忽略近静音的帧，停顿不会拉低结果。
5. 存为 16-bit。如果调到 -28 dBFS 后峰值会超过 0 dBFS（16-bit 会削波），就跳过这个文件，记入 `skipped.csv`，不做限幅。

`sources.csv` 记录每个文件的截取起点、是否被裁到 10 秒、增益和峰值，`skipped.csv` 记录跳过的文件。

## 2. 渲染

```bash
python repo/scripts/render_ambisonics.py VCTK_20-preprocessed --check-only
python repo/scripts/render_ambisonics.py VCTK_20-preprocessed NIGENS-preprocessed
```

- `--check-only`：只检查哪些声源会被剔除，不保存音频。
- `--rooms`、`--distances`、`--match`、`--limit`：只保存一部分。防爆检查仍使用全部 RIR。
- `--order 1`：只存前 4 个声道，即普通一阶 FOA。默认存三阶（16 声道）。防爆检查始终使用 RIR 的全部声道，所以两种输出保留的声源相同。
- `--rirs`：换用其他 RIR 文件夹。
- `--output`：指定新的输出目录（可以在外接硬盘上），默认 `outputs/YYMMDD-run-N`。
- 开始前会估算大小，空间不足时直接停止。

输出为 `<输出目录>/<数据集>-HOA3/<声源>/<声源>-<房间>-d1.0m_HOA3.wav`（一阶为 `-FOA` 和 `_FOA.wav`）：ACN 顺序，前 4 个声道是 W,Y,Z,X，SN3D，44.1 kHz，16-bit（峰值已限制在 -1 dBFS 以下，不会削波；计算过程用浮点）。4 秒左右的声源，三阶 99 个文件约 0.7 GB，一阶约 0.17 GB。RIR 文件是 48 kHz，脚本读取时转成 44.1 kHz，并补偿采样点变少带来的 0.74 dB 音量差。RIR 统一截到 1 秒；脚本会确认被截掉的能量低于总能量 -60 dB，否则停止。

- `renders.csv`：每个声源与每个 RIR 的峰值。
- `rejected.csv`：被剔除的声源、最高峰值及其房间和距离。
- `manifest.json`：全部设置；`complete` 为 `true` 表示运行完整结束。

### 方向

RIR 文件沿用 3D 模型的固定朝向，各房间的声源方向不同（有的在侧面，有的在后方）。渲染脚本根据 `positions.json` 把整个声场绕垂直轴旋转，使**所有房间的声源都在正前方（+X）**。W 和 Z 不变，反射声相对声源的方向也不变。RIR 文件本身不改；直接使用 RIR 时要自己旋转。

### 不要混用两批 RIR

反射声的射线是随机的，重新渲染 RIR 后总能量会变，通常在 ±0.5 dB 内，最大见过 1.2 dB。整个数据集要用同一批 RIR；需要一阶数据时加 `--order 1`，不要另外渲一阶 RIR。

## 以后增加数据

- 新品类：照同样两步处理，已渲染的数据不用动。
- 新 RIR：所有声源要重新检查一次。新增被剔除的声源，要从以前的渲染结果里一起删掉。
