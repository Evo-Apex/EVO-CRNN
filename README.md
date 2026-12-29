# EVO-CRNN

轻量级 Apex HUD 数字识别模型的训练、合成增广与极速单核推理仓库。  
当前主推版本为 **v1.1 `ConvCTC-1ch`（单通道色盲鲁棒 + 无 GRU 纯卷积）**，同时完整兼容初版 **v1 `CRNN-2ch`**：先用固定图标做快速梯度模板匹配，再按锚点相对坐标裁剪 7 个数字区域，最后经单通道色盲鲁棒前端送入 **0.292 MiB** 纯卷积 CTC 网络，直接输出结构化字段。

项目不使用通用场景文本检测器，不依赖联网推理服务，且**部署推理零 PyTorch 依赖**（仅需 OpenCV、NumPy 和 ONNX Runtime）。

---

## v1.1 核心成果总览

![v1.1 综合实测总览](docs/images/v1_1_benchmark_overview.png)

在 2,180 张全比例 HUD（覆盖 `16:9`、`16:10`、`21:9`、`4:3-stretch`、`4:3-bars`、`16:11`、`5:4`、`9:8`、`29:20`）、10,735 条复核标签（独立测试集 **1,087 条 Crop / 212 张 HUD**，单核 CPU `Intel i7-13650HX`，OpenCV 与 ONNX Runtime 均 1 线程）上的公平实测结果：

| 模型 | 输入前端 | 参数量 | ONNX 体积 | 真实测试 (1087) | 色盲全集 | 极端等亮度色盲 | 双位数压测 (360) | 单核单 Crop (B1) | 单核整张 HUD（含快匹配） |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`conv_ctc_1ch_bg_dist_zpad_s1`** *(极速默认)* | 1ch 背景色距 + uint8 直方图 + 0-pad | **76,102** | **0.292 MiB** | **1084/1087 (99.72%)*** | 97.31% | 92.58% | **360/360 (100.00%)** | **0.318 ms** | **3.72 ms** *(常规 4.13 ms)* |
| **`conv_ctc_1ch_pca_fast_s1`** *(色盲/低码率最强)* | 1ch 快速 PCA 色彩主轴 | **76,102** | **0.292 MiB** | **1084/1087 (99.72%)** | **97.68%** | **93.68%** | **360/360 (100.00%)** | **0.310 ms** | **4.41 ms** *(常规 4.78 ms)* |
| CRNN-2ch-v1（同 10K 数据重训对照） | 2ch `gray + max(R,G,B)` | 246,174 | 0.942 MiB | 1084/1087 (99.72%) | 96.83% | 91.11% | 354/360 (98.33%) | ~0.50 ms | 6.78 ms |
| CRNN 1ch-gray（纯灰度消融对照） | 1ch 传统灰度 | 245,958 | 0.941 MiB | 1084/1087 (99.72%) | 96.65% | 90.59% | 337/360 (93.61%) | ~0.50 ms | 6.10 ms |
| Evo 生产 RapidOCR (Det+Rec) | 通用中英/符号 | — | 29.72 MiB | 898/1087 (82.61%) | — | — | — | 22.59 ms | 115.81 ms |
| Evo RapidOCR (Rec-only) | 通用中英/符号 | — | 20.25 MiB | 1059/1087 (97.42%) | — | — | — | 23.59 ms | 120.95 ms |

> \* 测试集中 1 条伤害 Crop（`damage`）被双 PaddleOCR 误标为 `182`，`conv_ctc_1ch_bg_dist_zpad_s1` 实际读出了视觉真值 `162`（真实像素准确率 **1085/1087 = 99.82%**）。  
> 相对 Evo 当前生产 RapidOCR，v1.1 默认权重在同测试集上 **快 31.2 倍**、ONNX 体积 **小 102 倍**，Exact Match 从 82.61% 提升到 99.72%。

### 预训练权重选型（GitHub Releases 分发）

模型权重（`*.onnx` / `*.pt`）默认被 `.gitignore` 忽略，统一通过 GitHub Releases 随同 `.onnx.meta.json` 分发（`infer_onnx.py` 会自动读取同名 `.meta.json` 匹配输入前端，无需手填参数）：

| Release 权重 | 定位与推荐场景 | ONNX 大小 | SHA-256 |
|---|---|---:|---|
| `conv_ctc_1ch_bg_dist_zpad_s1.onnx` | **默认推荐**：整张 HUD 仅 **3.72 ms**，全比例与双位数 100%，速度与精度最均衡 | 306,282 B (0.292 MiB) | `a8832261380bf36f69460a907eafe4c4d252ae946c1fe00e0484a8fc5a704fd9` |
| `conv_ctc_1ch_pca_fast_s1.onnx` | **极端色盲 / 低码率录像增强版**：整张 HUD **4.41 ms**，等亮度色盲（93.68%）与域外盲测第一 | 306,282 B (0.292 MiB) | `8f3d70621b997afaf05698a038f67b8e0e20cd03630a6af75321a102b9225072` |

完整机器可读指标见 [`docs/reports/model_v1_1_conv_1ch_metrics.json`](docs/reports/model_v1_1_conv_1ch_metrics.json) 与 [`docs/reports/evo_comparison_1087.json`](docs/reports/evo_comparison_1087.json)（v1 历史 49 图基线保留于 [`docs/reports/model_v1_metrics.json`](docs/reports/model_v1_metrics.json) 和 [`docs/reports/evo_comparison.json`](docs/reports/evo_comparison.json)）。

---

## 预处理流程与全比例兼容

![HUD 预处理与裁剪流程](docs/images/hud_preprocess_pipeline.png)

完整流程：

1. **全比例宽高比门控与画布归一化**：`preprocess/assets/hud_layout.json` 门控为 `[4.0, 6.8]`，原生兼容 `16:9`、`16:10`、`21:9`、`4:3-stretch`、`4:3-bars`、`16:11`、`5:4`、`9:8`、`29:20` 所有 HUD 条并归一化到 `585 × 120` 画布，同时拦截误传入的 `16:9` 整屏图（`ar = 1.78`）。
2. **梯度幅值特征**：灰度化 + `7×7` 高斯平滑 + Sobel 梯度幅值，兼容深色、浅色、红色、蓝色及色盲面板。
3. **固定图标锚点定位**：对 `player`、`skull`、`handshake`、`participation`、`damage`、`rp` 6 个锚点各用红/浅两套模板（共 12 张）在小搜索框内做 `TM_CCOEFF_NORMED` 匹配，低于阈值视为面板不存在。
   - **可选快速早停（`--fast-match` / `fast_early_exit=True`）**：首套模板高分命中时跳过冗余匹配，212 张测试 HUD 上与全量双模板匹配 **212/212 = 100.00% 零差异**，单图预处理再省 ~0.4 ms。
4. **相对坐标裁剪**：按已确认锚点裁剪 7 个数字区域；缺少面板时输出 `present=false`，与数值 `0` 严格区分。

| 输出字段 | 锚点 | 相对 bbox `[dx1,dy1,dx2,dy2]` | 输出 Crop 尺寸 |
|---|---|---|---:|
| `remaining_squads` | `player` | `[-220,-3,-174,28]` | 46×31 |
| `players` | `player` | `[27,-2,65,29]` | 38×31 |
| `kills` | `skull` | `[28,-4,68,30]` | 40×34 |
| `assists` | `handshake` | `[40,-5,73,30]` | 33×35 |
| `participation` | `participation` | `[38,-4,80,34]` | 42×38 |
| `damage` | `damage` | `[39,-6,132,31]` | 93×37 |
| `rp_delta` | `rp` | `[-52,0,-3,29]` | 49×29 |

> **已知边界**：
> - `rank_division` 使用罗马数字，不进入当前数字/符号字符集，后续建议独立模板匹配。
> - `zh-TW`（繁体中文）的「剩餘小隊數」比简体少 1 个字，导致 `remaining_squads` 相对 `player` 锚点右移约 19–25 px；回接 Evo 主仓前需按语言补偏移或左侧搜索。

手工模板框选工具：

```bash
EVO_POOL=/path/to/evo-pool python3 -m preprocess.template_picker
```

---

## 单通道色盲鲁棒前端（vs 传统灰度与 v1 两通道）

![单通道色盲鲁棒前端对比](docs/images/single_channel_colorblind_compare.png)

训练与 ONNX 推理统一复用 [`model/preprocess_crop.py`](model/preprocess_crop.py) 中的 `crop_bgr_to_tensor()`，杜绝训练/部署前处理漂移：

- **为什么不用传统灰度（`1ch_gray`）**：在色盲配色中，彩色前景字与灰底常具有几乎一致的 Rec.601 亮度（如红字 `(235,38,52)` 配灰底 `(96,96,96)`），转灰度后字形直接消失，双位数色盲压测骤降至 `93.61%`。
- **`1ch_bg_dist_zpad`（v1.1 极速默认）**：取 Crop 四周边界像素的中位 BGR 作为背景参考色，计算每个像素与背景的 RGB 欧氏色距，配合 `uint8` 直方图 `2%–98%` 对比度归一化与等比 `32×96` 右侧零填充。无论彩字、白字还是红底黑字，前景都会稳定映射为高亮，单张 HUD 全部字段张量化仅 **0.59 ms**。
- **`1ch_pca_fast`（v1.1 色盲/压缩画质最强）**：对降采样后的 BGR 像素求最大方差主轴（1D PCA）并对齐极性，在极端等亮度色盲（**93.68%**）与低码率实录画面下对比度最高，张量化耗时 **1.23 ms**。
- **`2ch_orig` / `2ch_aligned`（v1 兼容模式）**：保留 v1 的 `[gray, max(R,G,B)]` 两通道输入（见下图历史示意图），并修复了原版训练集两通道各自独立位移的轻微错位问题。

<details>
<summary>展开查看 v1 两通道输入历史示意图（<code>docs/images/two_channel_input.png</code>）</summary>

![两通道输入示例](docs/images/two_channel_input.png)

</details>

---

## 模型结构：CRNN-2ch-v1 → ConvCTC-1ch-v1.1

![CRNN-2ch-v1 与 ConvCTC-1ch-v1.1 结构对比](docs/images/conv_ctc_architecture.png)

仓库同时提供两套结构（训练时通过 `--arch conv_ctc | crnn` 切换），共用字符集 [`model/charset.py`](model/charset.py)（`blank(0) + 0123456789+-?`，共 14 类）：

1. **`ConvCTC`（[`model/conv_ctc.py`](model/conv_ctc.py)，v1.1 主推）**：
   - **参数量 76,102 · ONNX FP32 仅 306,282 bytes (0.292 MiB)**，较 v1 缩小 **3.2×**。
   - 使用 3 层标准 `Conv3×3`（`1→24→48→80`，保住细笔画）+ 1 层深度可分离 `Conv3×3`（`80→96`）+ 可学习 `(2×1)` 深度垂直压缩卷积（保留 `6/9`、`?` 上下不对称几何），再以 **2 层残差空洞深度可分离 `Conv1D`（`k=5, dilation=1, 2`，感受野 `13` 步 ≈ `52 px`）** 与 `1×1` 分类头替代串行 BiGRU，在单核 CPU 上全并行计算，Batch=1 仅 **0.31 ms/Crop**，整张 HUD ONNX 前向仅 **1.71 ms**。
2. **`CRNN`（[`model/crnn.py`](model/crnn.py)，v1 基线）**：
   - **参数量 246,174（1ch 245,958） · ONNX FP32 0.942 MiB**。
   - 5 层标准 `Conv3×3` + `BiGRU(80→64×2)` + `Linear(128→14)`。

---

## 数据流水线、零泄漏合成增广与训练

### 1. 全比例数据集划分（SHA-256 去重 + 三路零重叠）

[`data_pipeline/split.py`](data_pipeline/split.py) 先按源文件 SHA-256 去重，再按 `match_key` 分组按 `8:1:1` 切分，并在落盘前硬断言 `train / val / test` 之间 `id`、`file`、`match_key` 重叠数均为 `0`：

| 集合 | 源 HUD 图 | 验证后 Crop 标签 | 说明 |
|---|---:|---:|---|
| `train` | 1,696 | 8,569 | 全部 9 种屏幕比例、7 字段与 13 字符完整覆盖 |
| `val` | 212 | 1,079 | 模型早停与权重选优 |
| `test` | 212 | 1,087 | 锁定测试集（含 16:9 / 16:10 / 4:3 / 21:9 / 16:11 / 5:4） |
| **合计** | **2,180** | **10,735** | 零跨集合泄漏（v1 初版为 486 图 / 2,642 条） |

### 2. 零泄漏真实字形合成（`data_pipeline/synth_crops.py`）

真实素材池中两位数击杀/助攻/参与样本极少且色盲配色覆盖不均。[`data_pipeline/synth_crops.py`](data_pipeline/synth_crops.py) 严格从 `train.jsonl` 提取真实字形 alpha 掩码、统一裁剪字形上下界并锁定共享字高与基线，合成 S1（3,500 条）增广数据；同时仅从 `val.jsonl` 独立提取字形合成 360 条无泄漏 `stress_2digit` 双位数色盲压测集：

```bash
# 从 train.jsonl 合成 S1 训练增广（3,500 条，含两位数 K/A/P、色盲配色与负 RP）
.venv/bin/python -m data_pipeline.synth_crops \
  --data-dir out/hud_ocr_crops \
  --source-split out/hud_ocr_crops/splits/train.jsonl \
  --output-dir out/synth/s1_train \
  --mode train_s1 --count 3500 --seed 42

# 从 val.jsonl 独立合成 360 条双位数色盲压测集（与训练集字形零重叠）
.venv/bin/python -m data_pipeline.synth_crops \
  --data-dir out/hud_ocr_crops \
  --source-split out/hud_ocr_crops/splits/val.jsonl \
  --output-dir out/synth/stress_2digit \
  --mode stress_2digit --count 360 --seed 1024
```

### 3. 训练、导出与一键多维评测

创建训练环境（示例使用 CUDA 13.0 wheel，按本机驱动选择）：

```bash
python3 -m venv .venv
.venv/bin/pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu130
.venv/bin/pip install onnx onnxruntime opencv-python pillow numpy
```

训练 v1.1 `ConvCTC`（使用 AdamW、warmup + cosine、CUDA bf16、EMA、Apex 色盲与局部反光增强、内存缓存）：

```bash
# 极速默认版（1ch_bg_dist_zpad）
.venv/bin/python -m model.train \
  --arch conv_ctc \
  --input-mode 1ch_bg_dist_zpad \
  --data-dir out/hud_ocr_crops \
  --splits-dir out/hud_ocr_crops/splits \
  --extra-train-manifest out/synth/s1_train/synth_train.jsonl \
  --output-dir runs/conv_bgz_s1 \
  --epochs 100 --batch-size 64 --lr 0.002 \
  --warmup-epochs 5 --patience 25 \
  --color-augment --glare-augment --ema-decay 0.995 --cache-images \
  --device cuda

# 导出 ONNX（自动生成同名 model.onnx.meta.json）
.venv/bin/python -m model.export_onnx \
  --checkpoint runs/conv_bgz_s1/best.pt \
  --output runs/conv_bgz_s1/model.onnx

# 一键评测：真实测试 + 色盲全集 + 极端等亮度 + 双位数压测 + PyTorch/ONNX 数值一致性 + 单核耗时拆分
.venv/bin/python -m data_pipeline.eval_suite \
  --checkpoint runs/conv_bgz_s1/best.pt \
  --onnx runs/conv_bgz_s1/model.onnx \
  --data-dir out/hud_ocr_crops \
  --test-split out/hud_ocr_crops/splits/test.jsonl \
  --stress-manifest out/synth/stress_2digit/stress_2digit.jsonl \
  --source-root "$EVO_POOL" \
  --fast-match \
  --output runs/conv_bgz_s1/eval_report.json
```

> 若要训练色盲增强版，将 `--input-mode` 改为 `1ch_pca_fast`；若要复现 v1 基线，使用 `--arch crnn --input-mode 2ch_orig`。

---

## 部署推理与单核耗时拆分

部署环境**不需要安装 PyTorch**，仅需 `opencv-python`、`numpy`、`onnxruntime`：

```bash
OMP_NUM_THREADS=1 python3 -m model.infer_onnx \
  --image path/to/hud.png \
  --model path/to/conv_ctc_1ch_bg_dist_zpad_s1.onnx \
  --threads 1 \
  --fast-match \
  --benchmark 300
```

下表为 212 张测试 HUD（平均 5.13 字段/图，全单线程 `Intel i7-13650HX`，内存 BGR 图起算）的阶段耗时对比：

| 阶段 | v1 `CRNN-2ch` | v1.1 `ConvCTC bg_dist_zpad` | v1.1 `ConvCTC pca_fast` |
|---|---:|---:|---:|
| HUD 预处理（画布归一化 + 梯度 + 模板匹配 + 裁剪） | 2.15 ms | 1.80 ms *(快匹配 1.39 ms)* | 1.81 ms *(快匹配 1.44 ms)* |
| Crop 张量化（`32×96`） | 1.51 ms | **0.59 ms** | 1.23 ms |
| ONNX Runtime 前向 | 3.09 ms | **1.71 ms** | **1.71 ms** |
| CTC Greedy Decode | 0.03 ms | 0.03 ms | 0.03 ms |
| **端到端合计（内存图 → 结构化字段）** | **6.78 ms** | **4.13 ms（快匹配 3.72 ms）** | **4.78 ms（快匹配 4.41 ms）** |

---

## 离线 PaddleOCR 候选标签与人工复核

原始 `meta.answers` 是对局级汇总，不是逐帧 HUD 真值。离线造标采用双模型交叉校验 + 人工复核（仅用于离线准备训练集，部署推理完全不依赖 PaddleOCR）：

1. `PP-OCRv6_medium_rec`：主识别（推荐使用 GPU 环境加速至 ~4.5 ms/crop）
2. `PP-OCRv5_server_rec`：第二模型交叉复核
3. `kills` / `participation` 斜边样本紧裁剪复核（`data_pipeline.tight_recheck`）
4. 人工修正与排除清单：`preprocess/assets/manual_label_corrections.json`、`preprocess/assets/excluded_ids.txt`

```bash
python3 -m venv .venv-paddle
.venv-paddle/bin/pip install -r requirements-paddle.txt

.venv-paddle/bin/python -m data_pipeline.paddle_ocr --output out/hud_ocr_crops/paddle_raw.jsonl --model PP-OCRv6_medium_rec
.venv-paddle/bin/python -m data_pipeline.paddle_ocr --output out/hud_ocr_crops/paddle_raw_v5_server.jsonl --model PP-OCRv5_server_rec
.venv-paddle/bin/python -m data_pipeline.tight_recheck
python3 -m data_pipeline.review
python3 -m data_pipeline.finalize
```

---

## 仓库结构

```text
preprocess/                         # 梯度模板匹配、快速早停、锚点裁剪、可视化与 CLI
preprocess/assets/                  # hud_layout.json（[4.0, 6.8]）、12 张锚点模板、修正/排除清单
model/
  ├── preprocess_crop.py            # 训练/推理统一前处理（1ch_bg_dist_zpad / 1ch_pca_fast / 2ch）
  ├── conv_ctc.py                   # v1.1 零 GRU 纯卷积 ConvCTC（76K 参数 / 0.292 MiB）
  ├── crnn.py                       # v1 BiGRU CRNN（246K 参数 / 0.942 MiB）
  ├── charset.py                    # 字符集 0123456789+-? 与 CTC 编解码
  ├── augment.py                    # 几何/亮度/Apex 色盲调色板/局部反光增强
  ├── dataset.py                    # 数据集加载、多 manifest 合并与内存缓存
  ├── train.py                      # 训练脚本（AdamW / bf16 / EMA / 增量微调）
  ├── export_onnx.py                # ONNX 导出与 .onnx.meta.json 元数据写出
  └── infer_onnx.py                 # 零 PyTorch 单核部署推理与阶段耗时基准
data_pipeline/
  ├── paddle_ocr.py / tight_recheck.py / review.py / finalize.py  # 离线造标与复核
  ├── split.py                      # SHA-256 去重 + match_key 分组 + 零重叠断言
  ├── synth_crops.py                # 零泄漏真实字形基线锁定合成（S1 / stress_2digit）
  ├── eval_suite.py                 # 真实/色盲/等亮度/双位数/ONNX 一致性一键评测
  └── compare_evo.py                # 与 Evo 生产 RapidOCR 对比脚本
tests/                              # 预处理、前处理色盲契约与模型单元测试
docs/images/                        # 流程、色盲前端、架构演进与实测总览配图
docs/reports/                       # v1 / v1.1 机器可读指标与 Evo 对比 JSON
CHANGELOG.md                        # 版本演进记录、实测对比与贡献者致谢
```

---

## 预处理 CLI 与单元测试

```bash
# 单图预处理
python3 -m preprocess --image path/to/hud.png --out out/one --save-crops --save-overlays

# 批处理素材池
EVO_POOL=/path/to/evo-pool
python3 -m preprocess \
  --labels "$EVO_POOL/labels.jsonl" \
  --root "$EVO_POOL" \
  --out out/hud_preprocess \
  --save-crops --save-overlays \
  --exclude-ids preprocess/assets/excluded_ids.txt

# 全部单元测试（依赖 PyTorch 的模型测试请用 .venv/bin/python）
python3 -m unittest discover -s tests -v
```

---

## 迭代记录与致谢

- 完整版本演进、性能对比与贡献分工见 **[CHANGELOG.md](CHANGELOG.md)**。
- 本项目由 **@Jas0nG** 发起并首创 `v1`（`CRNN-2ch-v1`）梯度模板锚点预处理、双模型离线造标流水线与基准评测架构；`v1.1`（`ConvCTC-1ch`）基于 `v1` 演进，由 **@Relogys** 完成多比例全量扩增、单通道色盲鲁棒前端、零 GRU `ConvCTC` 与零泄漏合成评测落地，**@Jas0nG** 参与关键方案评审。
- 感谢 Evo 主仓 Owner **@AugustHuangMX** 建立合规脱敏素材池体系（由 **@Relogys** 打通同步通道并参与建设处理），感谢 **@weeplies** 提供游戏字形参考，以及所有匿名向 Evo Tracker 素材池贡献脱敏样本的社区玩家。
