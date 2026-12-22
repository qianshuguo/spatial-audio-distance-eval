# Matterport3D 房间筛选与 RIR 生成（第 1–4 步）

目标：在 Matterport3D 的 90 栋建筑中，找出能在**同一个房间内**放下一条水平直线的房间：固定麦克风，声源距离为 1–6 m、间隔 0.5 m（共 11 个点）。之后用 SoundSpaces 2.0 为这些点生成 RIR。

| 步骤 | 内容 | 运行位置 |
|---|---|---|
| 1 | 下载数据，建环境，编译带音频的 habitat-sim | Torch |
| 2 | 代码自动筛选全部房间（`screen_mp3d_rooms.py`） | Torch（CPU），本机也可 |
| 3 | 为最佳候选出预览图，人工确认（`preview_mp3d_rooms.py`） | Torch 出图，本机查看 |
| 4 | 为选定房间生成 RIR 和 RT60（`render_mp3d_rirs.py`） | Torch（GPU 节点） |

## 只需要几个房间时：本机初筛

只要 3 个左右的房间时，第 2–3 步可以全部在本机完成，不必下载整个 16 GB 的包。HPC 只用来编译 SoundSpaces 和生成 RIR。

1. **初筛**：下载 90 个场景的 `.house` 文件（约 0.8 GB），只用房间边界标注判断哪些房间放得下这条线。几分钟就能跑完。

   ```bash
   python repo/scripts/fetch_mp3d_habitat.py --accept-tos --remote --suffixes .house
   python repo/scripts/screen_mp3d_rooms.py --annotation-only
   ```

   结果在 `outputs/mp3d_room_prescreen/candidates.csv`，按房间体积从大到小排列，状态为 `fits_annotation`。它只说明标注上放得下，不代表 3D 模型检查也能通过。

2. **细筛**：只为几个初筛候选场景下载 `_semantic.ply`，再运行完整筛选和预览。

   ```bash
   python repo/scripts/fetch_mp3d_habitat.py --accept-tos --remote --scenes <id> ... --suffixes _semantic.ply
   python repo/scripts/screen_mp3d_rooms.py --scenes <id> ...
   python repo/scripts/preview_mp3d_rooms.py --top 10
   ```

3. **生成 RIR 前**：再为选定的场景下载 `.glb` 和 `.navmesh`，SoundSpaces 需要用到。

选房间时，建议让 3 个房间在大小和混响时间上有差异，便于观察各距离指标在不同声学环境下是否稳定。

## 1. 数据和环境

在 Torch 上按以下目录摆放（与本机工作区结构一致，脚本默认路径都基于此）：

```text
/scratch/$USER/distance_eval/
  repo/        本仓库
  datasets/    mp3d-habitat/mp3d/<scene>/...   场景模型（含封好的 *_sealed_r*）
               mp3d-room_selection/            选房记录
               mp3d-sealed_rooms/              封闭房间的检查结果和声源位置
               mp3d-sealed_room-rirs-order3/   三阶 RIR 和 RT60
  outputs/
```

**下载数据**：只需要 Habitat 包 `mp3d_habitat.zip`（约 16 GB，解压后相近），不要下载完整的 1.3 TB 数据。官方 `download_mp.py` 只能用 Python 2 运行，而且下完 Habitat 包后按任意键会继续下载全部数据，因此改用本仓库的脚本。它支持断点续传，同时下载 Habitat 场景配置和 SoundSpaces 材质配置。建议在 tmux 里运行，中断后重跑会接着下载。

```bash
cd /scratch/$USER/distance_eval
python3 repo/scripts/fetch_mp3d_habitat.py --accept-tos
```

`--accept-tos` 表示你们已签署 Matterport3D 使用条款（11 月 11 日已获批）。只想取几个场景做测试时，可以加 `--remote --scenes <id> ...`，脚本会直接从远程 zip 中读取对应文件，不下载整个包。

**筛选环境**（只用 CPU，约 2 分钟）：

```bash
bash repo/hpc/setup_screening_env.sh
```

**SoundSpaces 2.0 环境**（第 4 步生成 RIR 时才需要，可与第 2–3 步并行准备）：

```bash
sbatch --account=<项目账号> repo/hpc/build_soundspaces.sbatch
```

项目账号可用 `sacctmgr show assoc user=$USER format=account` 查看。不要用 Machine Listening 课程的账号。

> 2026-12-18 已在 Torch 上编译成功（glibc 2.39，约 9 分钟）。音频库需要 glibc 2.29 以上，脚本会先检查。

编译完成后，在 GPU 或 CPU 节点上验证安装和坐标换算：

```bash
conda activate /scratch/$USER/envs/soundspaces
cd repo/scripts
python check_soundspaces_install.py --scene ur6pFq6Qu1A_sealed_r11 --region 11
```

验证脚本会为该房间渲染 1 m 和 6 m 两条 Ambisonics RIR，并检查：

- **声学网格**：让音频库导出它实际使用的网格，封闭罩的所有角点都必须在正确位置。不通过说明没有用上带罩子的语义网格，或网格方向与坐标换算 `(x, y, z) → (x, z, −y)` 不一致。
- **射线损失**：音频库的命中率是累计值，反射次数越多越低，所以按“每次反射的平均损失”判断，前 50 次和全程都不能超过 0.001（相当于墙面多吸收 0.1%，而真实材质为 2%–70%）。封闭房间里仍有少量损失，主要来自反射计算的数值误差。
- **直达声延迟差**：应约等于 5 m ÷ 343 m/s ≈ 14.6 ms。
- **直达声方向**：转换成标准 FOA 后，方向必须指向声源。

后两项只取决于声源和麦克风的坐标，查不出网格本身的错误，所以前两项必不可少。最后一行是 `RESULT: PASS` 才能开始批量生成 RIR。批量渲染时，每个房间也会自动做前两项检查，不通过就停止。

## 2. 自动筛选

```bash
ACCOUNT=<项目账号> bash repo/hpc/run_screening.sh
```

这会提交 10 个数组任务筛选 90 个场景，全部完成后自动汇总结果，并为前 30 名出预览图。单个场景通常只需几秒到几十秒。也可以直接运行：

```bash
python repo/scripts/screen_mp3d_rooms.py               # 全部场景
python repo/scripts/screen_mp3d_rooms.py --scenes 2t7WUuJeko7
```

### 判定规则

先用 `.house` 中人工标注的房间多边形做快速几何筛选，再在 `_semantic.ply` 网格上做射线检测。每个房间检查最多 24 条不同的候选线。

| 检查 | 默认值 | 不通过时的原因 |
|---|---|---|
| 房间类型 | 跳过室外、阳台、楼梯、无效区域（`p x y Z s`） | `excluded_room_type` |
| 房间尺寸 | 对角线至少 6 m + 2 × 0.5 m | `room_too_small` |
| 整条线都在本房间内，离标注墙 ≥ 0.5 m | `--wall-margin 0.5` | `line_does_not_fit` |
| 视线无遮挡：中心线及上下左右偏移 0.2 m 的 4 条射线 | `--tube-radius 0.2` | `line_of_sight_blocked` |
| 每个点正下方有地面（网格没有破洞） | | `mesh_hole_below_point` |
| 每个点正上方有天花板 | | `no_ceiling_above_point` |
| 每个点在 1.5 m 高度四周 0.3 m 内没有障碍 | `--min-clearance 0.3` | `obstacle_near_point` |
| 房间内无标注的窗户和镜子 | `--max-windows 0 --max-mirrors 0` | `has_windows` / `has_mirrors` |
| 整个房间地面、天花板破洞比例 ≤ 1% | `--max-floor-holes 0.01 --max-ceiling-holes 0.01` | `holes_in_floor` / `holes_in_ceiling` |
| 房间内约 25 个位置向四周发射线，平均漏出 ≤ 0.5% | `--max-room-escape 0.005` | `room_not_sealed` |
| 线上 12 个点各发 1000 条射线，漏出 ≤ 0.5% | `--max-escape 0.005` | `mesh_not_closed` |

所有点默认位于地面以上 1.5 m（`--ear-height`）。距离用 `--distances 1:6:0.5` 修改。

**通过后的排序依据**：

1. `leak_fraction`：射线落在本房间以外的比例，衡量房间对外开放的程度（门洞、开放式空间）。越小越接近单一房间。
2. `points_over_furniture`：正下方是家具而非地面的点数。

窗户和镜子只需要 `.house` 标注就能判断，所以 `--annotation-only` 初筛也会排除它们。

**这些封闭度门槛很严。** Matterport3D 是实景扫描，几乎每个房间都有破洞，按默认门槛通过的房间极少，大房间基本为零。实际使用时，可以先把破洞和漏出相关的门槛放宽（例如都设为 1），只保留无窗无镜这一条硬性条件，再按 `room_escape_fraction`、`floor_hole_fraction`、`ceiling_hole_fraction` 排序，挑每档最封闭的房间。

### 输出（默认 `outputs/mp3d_room_screening/`）

- **`scenes/<scene>.json`**：每个房间的完整结果。通过的房间有 `line` 字段：麦克风和 11 个声源点的 Matterport 坐标、Habitat 坐标和 Habitat 地面坐标。未通过但做过网格检测的房间有 `closest_line`，即最接近通过的那条线及其失败原因。
- **`rooms.csv`**：所有房间一行一个。
- **`candidates.csv`**：通过的房间，按排序依据排名。

已完成的场景会自动跳过，重跑只补缺失部分；加 `--overwrite` 则全部重算。

## 3. 预览与人工确认

```bash
python repo/scripts/preview_mp3d_rooms.py --top 30
python repo/scripts/preview_mp3d_rooms.py --rooms 2t7WUuJeko7:0 pRbA3pwrgk9:23
```

每个房间输出一张图：

- **左**：去掉 2.2 m 以上部分的俯视图。蓝框为标注的房间边界，虚线为同楼层其他房间。
- **右上**：侧向剖面图，拿掉靠近相机一侧的墙，正交显示整条线。
- **右下**：房间内的斜俯视 3D 视角。相机位置自动选取，保证所有点都在画面内；空心点表示被物体遮挡。

窗户以青色、镜子以品红色高亮。`--rooms` 也可以指定未通过的房间，查看它最接近通过的那条线，用来核实淘汰原因是否合理。

把 `previews/` 文件夹拷回本机，打开 `index.html` 浏览，然后在 `review.csv` 的 `decision` 列填写 keep 或 reject。

**人工检查要点**（代码无法可靠判断）：

- **未标注的玻璃、镜面和大面积反光**：扫描时玻璃常是空洞，镜子会造出虚假的镜像空间。
- **网格破洞或漂浮的碎片**。
- **线是否穿过门口、走道等奇怪的位置**。
- **房间是否其实与相邻空间连成一片**：标注把它分成两个区域，但声学上是一个空间。

## 4. 生成 RIR 和 RT60

前提：`build_soundspaces.sbatch` 编译成功，`check_soundspaces_install.py` 在其中一个房间上显示 `RESULT: PASS`。

```bash
sbatch --account=<项目账号> --array=0-1 repo/hpc/render_rirs.sbatch \
  ur6pFq6Qu1A_sealed_r11:11 1LXtFkjw3qL_sealed_r20:20
```

每个房间一个数组任务（`--array` 的范围 = 房间数 − 1）。场景名要带 `_sealed_r<房间号>`，用原场景名会渲染没有封闭的房间。脚本按顺序在 `datasets/mp3d-sealed_rooms`、`outputs/mp3d_room_screening` 和 `datasets/mp3d-room_selection` 中查找该房间的筛选结果，沿用其中的接收点和 11 个声源点。输出三阶 Ambisonics，48 kHz，默认 20000 条间接声射线；用 `RENDER_ARGS="--rays 50000"` 修改。

### 高阶（HOA）

默认渲染三阶（16 声道，前 4 个就是一阶）；用 `RENDER_ARGS="--order 2"` 等改阶数。直达声和反射声都设为同一阶数。输出在 `datasets/mp3d-sealed_room-rirs-order3`。`render_ambisonics.py` 默认使用这套三阶 RIR。

渲染全部房间之前先跑 `sbatch --account=<项目账号> repo/hpc/check_hoa.sbatch`：它用 `check_hoa.py` 检查声道顺序、归一化和反射声的阶数，再试渲 1 个 RIR 到 `outputs/hoa_check`。

两项设置与音频库默认值不同（依据见 `diagnose_rays.py` 的输出）：

- **关闭声音穿墙**（`transmission`）：默认开启时，射线会穿过封闭罩跑掉，命中率只有 88%，关闭后为 99.7%。
- **反射次数上限从 200 提高到 1000**：200 次会截断较长的混响，使 RT60 偏短。

输出在 `datasets/mp3d-sealed_room-rirs-order3/<scene>_r<region>/`：

- `d1.0m.wav` … `d6.0m.wav`：各距离的 RIR。声道为 ACN 顺序（前 4 个是 W、Y、Z、X），N3D 归一化，与 `render_ambisonics.py` 的输入约定一致。agent 不旋转，前为 Habitat −z，左为 −x，上为 +y。音频库原始输出的 1–3 声道依次是世界坐标 +y、+z、+x，脚本已转换。
- `positions.json`：坐标、房间信息和渲染参数。
- `rt60.csv`：W 通道的 T20、T30、EDT、C50 和 DRR，分宽带和 125 Hz–4 kHz 倍频程。SoundSpaces 本身不输出 RT60，这里用 Schroeder 反向积分计算（`rir_metrics.py`，不依赖 habitat-sim，本机也能跑）。

拷回本机后可以汇总所有房间：

```bash
python repo/scripts/rir_metrics.py datasets/mp3d-sealed_room-rirs-order3
```

## 坐标约定

`.house`、`_semantic.ply` 和 `.glb` 都使用 Matterport 原始坐标（单位米，+Z 向上）。Habitat-Sim 使用 +Y 向上，换算为 `(x, y, z) → (x, z, −y)`。这一换算须由 `check_soundspaces_install.py` 实际验证后才能信任。`_semantic.ply` 的物体 ID 通过 `.house` 中的 O、C 行对应到 mpcat40 类别。

## 补洞：给房间加齐墙封闭罩

扫描模型几乎都有破洞（玻璃、天花板缺口），门口也和其他空间相通。`seal_mp3d_room.py` 给选定的房间加一层外罩，把它变成完全封闭的空间：

```bash
python repo/scripts/seal_mp3d_room.py VFuaQ6m2Qom:13
```

- **形状**：罩子贴着墙面补洞，几乎不留夹缝。沿标注的房间轮廓竖直拉起，上下各封一块板。每条边单独测量扫描墙面的位置（取打到墙的射线距离的第 75 百分位，避免被墙前的家具拉进房间），罩子放在墙后约 2 cm（`--offset`）。外面没有墙的边（门口、开放空间）就在标注边界线上封住，相当于把门洞砌平。地板和天花板板放在扫描到的最低地面以下、最高天花板以上约 2 cm。扫描墙面不平，所以罩子有的地方会凸进房间或藏在墙后几厘米。
- **材质**：罩子分成约 0.5 m 的小块。每块统计罩子平面前后约 0.6 m、周围 1 m 内扫描面的类别面积，取面积最大的类别（通常是墙、天花板或地面）。窗户、镜子、杂项不参与统计。罩子复用该类别已有物体的编号，所以 SoundSpaces 会按这个类别分配声学材质。
- **影响**：墙面完整处，声音先碰到真实墙面，罩子不起作用；只有破洞和门口处，声音才会碰到罩子。
- **输出**：在原场景旁生成新场景 `<场景>_sealed_r<房间号>`。罩子只加在 `_semantic.ply` 里，`.glb`、`.house`、`.navmesh` 链接到原文件，所以要先下载原场景的这些文件。`<名字>.seal.json` 记录罩子的轮廓、每条边的距离和各材质面积。
- **SoundSpaces 必须启用材质**（`AudioSensorSpec.enableMaterials = True`）。否则它读的是不带罩子的 `.glb`，罩子无效。

补好后可以用筛选和预览脚本检查（场景名用新名字）。预览图会画出罩子轮廓，透过破洞看到的罩子按材质着色：橙色为墙，绿色为天花板，棕色为地面，红色为其他。
