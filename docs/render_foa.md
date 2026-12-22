# 干声预处理与 FOA 渲染

把干声（VCTK、NIGENS）与 `datasets/mp3d-sealed_room-rirs` 中的 RIR（9 个房间 × 11 个距离）卷积。

## 响度标准（固定，不再改动）

- 干声 RMS = **-28 dBFS**，所有数据集相同。
- 卷积后峰值不得超过 **-1 dBFS**。每个声源都与**全部** RIR 试卷积，任何一个超过，整个声源就剔除，不保留任何房间或距离。
- 卷积后不做任何处理：不归一化、不加增益、不限幅。距离和房间造成的响度差原样保留。

## 1. 预处理

```bash
python repo/scripts/prepare_sources.py VCTK-p225-preprocessed
python repo/scripts/prepare_sources.py NIGENS
```

输入是 `datasets/` 下的文件夹名或任意路径，支持 WAV 和 FLAC；`--match '*mic2*'` 可只取部分文件。输出到 `datasets/<名称>-dry`，不覆盖已有结果。步骤：

1. 混成单声道，重采样到 48 kHz。
2. 切掉头尾的近静音（比最响的 20 ms 低 50 dB 以上）。中间的停顿保留。
3. 仍长于 10 秒的，保留有声部分最多的 10 秒（并列时取最早的）；短的保持原长，不补零。如果裁剪处正好切断声音，加 10 ms fade 防止“咔”声；自然的开头和结尾不加 fade。
4. RMS 调到 -28 dBFS。计算时忽略近静音的帧，停顿不会拉低结果。
5. 存为 float32。此时峰值可能超过 0 dBFS，float32 不会削波；不要转成 16-bit 或 24-bit。

`sources.csv` 记录每个文件的截取起点、是否被裁到 10 秒、增益和峰值，`skipped.csv` 记录跳过的文件。

## 2. 渲染

```bash
python repo/scripts/render_foa.py VCTK-p225-dry --check-only
python repo/scripts/render_foa.py VCTK-p225-dry NIGENS-dry
```

- `--check-only`：只检查哪些声源会被剔除，不保存音频。
- `--rooms`、`--distances`、`--match`、`--limit`：只保存一部分。防爆检查仍使用全部 RIR。
- `--output`：指定新的输出目录（可以在外接硬盘上），默认 `outputs/YYMMDD-run-N`。
- 开始前会估算大小，空间不足时直接停止。

输出为 `<输出目录>/<数据集>/<声源>/<声源>-<房间>-d1.0m_FOA.wav`：FOA，ACN W,Y,Z,X，SN3D，48 kHz，float32。RIR 统一截到 1 秒；脚本会确认被截掉的能量低于总能量 -60 dB，否则停止。

- `renders.csv`：每个声源与每个 RIR 的峰值。
- `rejected.csv`：被剔除的声源、最高峰值及其房间和距离。
- `manifest.json`：全部设置；`complete` 为 `true` 表示运行完整结束。

## 以后增加数据

- 新品类：照同样两步处理，已渲染的数据不用动。
- 新 RIR：所有声源要重新检查一次。新增被剔除的声源，要从以前的渲染结果里一起删掉。
