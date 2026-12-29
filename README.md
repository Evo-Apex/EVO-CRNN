# EVO-CRNN

面向 **Apex Legends** 的超轻量、全本地 HUD 数字识别模型训练与单核极速推理仓库。

- **极致轻快**：v1.1 零 GRU 纯卷积 **`ConvCTC`** 仅 **76K 参数 / 0.292 MiB**，单核 CPU 整张 HUD 端到端低至 **3.72 ms**（较 Evo 生产 RapidOCR 快 **31.2×**、小 **102×**）。
- **色盲与全比例原生支持**：单通道色盲鲁棒前端抗极端等亮度彩字，原生覆盖 `16:9` / `16:10` / `21:9` / `4:3-stretch` / `4:3-bars` / `16:11` / `5:4` / `9:8` / `29:20`。
- **零 PyTorch 离线部署**：无通用文本检测器、不联网，推理仅需 `opencv-python` + `numpy` + `onnxruntime`。

> 快速导航：[核心实测](#v11-核心成果总览) · [权重下载](#预训练权重下载github-releases) · [色盲前端](#单通道色盲鲁棒前端) · [模型结构](#模型结构crnn-2ch-v1--convctc-1ch-v11) · [训练与推理](#训练导出与评测) · [版本记录与致谢](CHANGELOG.md)

---

## v1.1 核心成果总览

![v1.1 综合实测总览](docs/images/v1_1_benchmark_overview.png)

同测试集公平对比（**212 张全比例 HUD / 1,087 条真实 Crop**，Intel i7-13650HX 全单线程 `OpenCV=1`、`ORT=1`）：

| 模型 | ONNX 体积 | 真实测试 | 等亮度色盲 | 双位数 | 单核 HUD 耗时 |
|---|---:|---:|---:|---:|---:|
| **`ConvCTC bg_dist`** *(默认)* | **0.292 MiB** | **99.72%*** | 92.58% | **100.00%** | **3.72 ms** |
| **`ConvCTC pca_fast`** *(色盲)* | **0.292 MiB** | **99.72%** | **93.68%** | **100.00%** | **4.41 ms** |
| `CRNN-2ch-v1` *(10K 重训)* | 0.942 MiB | 99.72% | 91.11% | 98.33% | 6.78 ms |
| `CRNN 1ch-gray` *(纯灰度对照)* | 0.941 MiB | 99.72% | 90.59% | 93.61% | 6.10 ms |
| Evo RapidOCR *(Det+Rec)* | 29.72 MiB | 82.61% | — | — | 115.81 ms |
| Evo RapidOCR *(Rec-only)* | 20.25 MiB | 97.42% | — | — | 120.95 ms |

> [!NOTE]
> - 表中 `ConvCTC` 耗时为开启 `--fast-match` 后的均值（常规双模板匹配为 `4.13 ms` / `4.78 ms`，212/212 零差异）；色盲全集准确率分别为 `97.31%`（`bg_dist`）与 `97.68%`（`pca_fast`）。
> - `*` 测试集中 1 条 `damage` Crop 被双 PaddleOCR 误标为 `182`，`ConvCTC bg_dist` 实际读出了视觉真值 `162`（真实像素准确率 **1085/1087 = 99.82%**）。
> - 完整机器可读指标见 [`model_v1_1_conv_1ch_metrics.json`](docs/reports/model_v1_1_conv_1ch_metrics.json) 与 [`evo_comparison_1087.json`](docs/reports/evo_comparison_1087.json)（v1 历史 49 图基线保留于 [`model_v1_metrics.json`](docs/reports/model_v1_metrics.json) 和 [`evo_comparison.json`](docs/reports/evo_comparison.json)）。

---

## 预训练权重下载

模型权重默认被 `.gitignore` 忽略，统一在 **[Releases](https://github.com/Evo-Apex/EVO-CRNN/releases)** 随同名 `.onnx.meta.json` 分发。推理脚本会自动读取 `.meta.json` 匹配输入前端，无需手动传参：

| Release 权重 | 体积 / 单核耗时 | 推荐场景 |
|---|---|---|
| [`conv_ctc_1ch_bg_dist_zpad_s1.onnx`](https://github.com/Evo-Apex/EVO-CRNN/releases/tag/v1.1-conv-1ch) | `0.292 MiB` · **3.72 ms** | **默认推荐**：速度与精度最均衡，全比例与双位数 100% |
| [`conv_ctc_1ch_pca_fast_s1.onnx`](https://github.com/Evo-Apex/EVO-CRNN/releases/tag/v1.1-conv-1ch) | `0.292 MiB` · **4.41 ms** | **色盲 / 低码率增强**：极端等亮度色盲（93.68%）与域外盲测第一 |

<details>
<summary>查看 v1.1 双权重 SHA-256 校验码</summary>

```text
a8832261380bf36f69460a907eafe4c4d252ae946c1fe00e0484a8fc5a704fd9  conv_ctc_1ch_bg_dist_zpad_s1.onnx
8f3d70621b997afaf05698a038f67b8e0e20cd03630a6af75321a102b9225072  conv_ctc_1ch_pca_fast_s1.onnx
```

</details>

---

## 预处理流程与全比例兼容

![HUD 预处理与裁剪流程](docs/images/hud_preprocess_pipeline.png)

1. **全比例宽高比门控与规范画布**：[`hud_layout.json`](preprocess/assets/hud_layout.json) 放宽门控至 `[4.0, 6.8]`，原生支持 `16:9`、`16:10`、`21:9`、`4:3-stretch`、`4:3-bars`、`16:11`、`5:4`、`9:8`、`29:20` 所有 HUD 条并归一化到 `585 × 120`，同时拒绝误传入的整屏图（`ar = 1.78`）。
2. **梯度幅值特征**：灰度化 + `7×7` 高斯平滑 + Sobel 梯度幅值，兼容深色、浅色、红色、蓝色及色盲面板。
3. **固定图标锚点匹配**：对 6 个锚点（`player`、`skull`、`handshake`、`participation`、`damage`、`rp`）各配红/浅 2 套模板做小窗 `TM_CCOEFF_NORMED`；开启 `--fast-match` 后高分首中即停（212/212 零差异，再省 ~0.4 ms）。
4. **相对坐标裁剪**：按已确认锚点裁剪 7 个数字区域；缺少面板时返回 `present=false`，严禁以 `0` 冒充空值。

| 输出字段 | 锚点 | 相对 bbox `[dx1, dy1, dx2, dy2]` | Crop 尺寸 |
|---|---|---|---:|
| `remaining_squads` | `player` | `[-220, -3, -174, 28]` | `46×31` |
| `players` | `player` | `[27, -2, 65, 29]` | `38×31` |
| `kills` | `skull` | `[28, -4, 68, 30]` | `40×34` |
| `assists` | `handshake` | `[40, -5, 73, 30]` | `33×35` |
| `participation` | `participation` | `[38, -4, 80, 34]` | `42×38` |
| `damage` | `damage` | `[39, -6, 132, 31]` | `93×37` |
| `rp_delta` | `rp` | `[-52, 0, -3, 29]` | `49×29` |

> [!IMPORTANT]
> **已知边界**：
> - `rank_division`（段位）为罗马数字，不进入当前数字/符号字符集，后续独立模板匹配。
> - `zh-TW`（繁体中文）「剩餘小隊數」比简体少 1 字，`remaining_squads` 相对 `player` 锚点右移约 19–25 px，回接 Evo 主仓前需按语言补偏移或左侧搜索。

---

## 单通道色盲鲁棒前端

![单通道色盲鲁棒前端对比](docs/images/single_channel_colorblind_compare.png)

训练与 ONNX 推理统一调用 [`model/preprocess_crop.py`](model/preprocess_crop.py) 的 `crop_bgr_to_tensor()`，保证训练与部署零前处理漂移：

- **为何弃用传统灰度（`1ch_gray`）**：色盲模式下彩色字与灰底常具有相同 Rec.601 亮度，转灰度后字形直接消失，双位数色盲压测暴跌至 `93.61%`。
- **`1ch_bg_dist_zpad`（默认）**：取 Crop 四周边界中位 BGR 作背景基准，计算像素 RGB 欧氏色距 + `uint8` 直方图 `2%–98%` 归一化 + 等比 `32×96` 零填充；无论彩字、白字还是红底黑字均稳定高亮，整张 HUD 张量化仅 **0.59 ms**。
- **`1ch_pca_fast`（色盲最强）**：对降采样 BGR 像素求 1D PCA 最大色差主轴并对齐极性，极端等亮度色盲（**93.68%**）与低码率录像表现最佳，张量化耗时 **1.23 ms**。
- **`2ch_orig` / `2ch_aligned`**：完整兼容 v1 两通道 `[gray, max(R,G,B)]` 并修复了原版训练集两通道独立位移错位。

<details>
<summary>查看 v1 两通道输入历史示意图</summary>

![两通道输入示例](docs/images/two_channel_input.png)

</details>

---

## 模型结构：CRNN-2ch-v1 → ConvCTC-1ch-v1.1

![CRNN-2ch-v1 与 ConvCTC-1ch-v1.1 结构对比](docs/images/conv_ctc_architecture.png)

两套架构共用字符集 [`model/charset.py`](model/charset.py)（`blank(0) + 0123456789+-?`，共 14 类），通过 `--arch conv_ctc | crnn` 切换：

- **`ConvCTC`（[`model/conv_ctc.py`](model/conv_ctc.py)，v1.1 主推）**：**76,102 参数 / 0.292 MiB**。3 层标准 `Conv3×3`（`1→24→48→80`）+ 1 层深度可分离 `Conv3×3`（`80→96`）+ 可学习 `(2×1)` 深度垂直压缩卷积（保留 `6/9`、`?` 上下不对称几何）+ 2 层残差空洞深度可分离 `Conv1D`（`k=5, d=1, 2`，感受野 `13` 步 ≈ `52 px`）+ `1×1` CTC 分类头。单核 CPU 全并行，Batch=1 仅 **0.31 ms/Crop**。
- **`CRNN`（[`model/crnn.py`](model/crnn.py)，v1 基线）**：**246,174 参数 / 0.942 MiB**。5 层标准 `Conv3×3` + `BiGRU(80→64×2)` + `Linear(128→14)`。

---

## 训练、导出与评测

### 1. 数据划分与零泄漏字形合成

[`data_pipeline/split.py`](data_pipeline/split.py) 先按物理文件 SHA-256 与 `match_key` 连通分量去重，再按 `8:1:1` 分组切分并硬断言三路 `id` / `file` / `match_key` 零重叠：

| 集合 | 源 HUD 图 | 验证标签 | 覆盖范围 |
|---|---:|---:|---|
| `train` | 1,696 | 8,569 | 全 9 种比例、7 字段、13 字符 |
| `val` | 212 | 1,079 | 早停与权重选优 |
| `test` | 212 | 1,087 | 锁定测试集（零泄漏） |
| **合计** | **2,180** | **10,735** | 相比 v1（486 图 / 2,642 条）扩增 4.1× |

[`data_pipeline/synth_crops.py`](data_pipeline/synth_crops.py) 严格从 `train.jsonl` 提取真实字形并锁定基线合成 **S1（3,500 条）** 补足两位数 K/A/P 与色盲配色，并仅从 `val.jsonl` 独立合成 360 条零泄漏 `stress_2digit` 压测集：

```bash
# 合成 S1 训练增广（仅读 train.jsonl）
.venv/bin/python -m data_pipeline.synth_crops \
  --data-dir out/hud_ocr_crops \
  --source-split out/hud_ocr_crops/splits/train.jsonl \
  --output-dir out/synth/s1_train \
  --mode train_s1 --count 3500 --seed 42

# 合成零泄漏双位数色盲压测集（仅读 val.jsonl）
.venv/bin/python -m data_pipeline.synth_crops \
  --data-dir out/hud_ocr_crops \
  --source-split out/hud_ocr_crops/splits/val.jsonl \
  --output-dir out/synth/stress_2digit \
  --mode stress_2digit --count 360 --seed 1024
```

### 2. 训练、导出 ONNX 与一键多维评测

```bash
# 1. 创建训练环境（按本机 CUDA 驱动选择对应 PyTorch wheel）
python3 -m venv .venv
.venv/bin/pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu130
.venv/bin/pip install onnx onnxruntime opencv-python pillow numpy

# 2. 训练 v1.1 ConvCTC（默认极速版 1ch_bg_dist_zpad）
.venv/bin/python -m model.train \
  --arch conv_ctc --input-mode 1ch_bg_dist_zpad \
  --data-dir out/hud_ocr_crops --splits-dir out/hud_ocr_crops/splits \
  --extra-train-manifest out/synth/s1_train/synth_train.jsonl \
  --output-dir runs/conv_bgz_s1 \
  --epochs 100 --batch-size 64 --lr 0.002 --warmup-epochs 5 --patience 25 \
  --color-augment --glare-augment --ema-decay 0.995 --cache-images --device cuda

# 3. 导出 ONNX（自动生成 model.onnx.meta.json）
.venv/bin/python -m model.export_onnx \
  --checkpoint runs/conv_bgz_s1/best.pt --output runs/conv_bgz_s1/model.onnx

# 4. 一键评测（真实 / 色盲 / 等亮度 / 双位数 / PyTorch-ONNX 一致性 / 单核耗时）
.venv/bin/python -m data_pipeline.eval_suite \
  --checkpoint runs/conv_bgz_s1/best.pt --onnx runs/conv_bgz_s1/model.onnx \
  --data-dir out/hud_ocr_crops --test-split out/hud_ocr_crops/splits/test.jsonl \
  --stress-manifest out/synth/stress_2digit/stress_2digit.jsonl \
  --source-root "$EVO_POOL" --fast-match --output runs/conv_bgz_s1/eval_report.json
```

> [!TIP]
> 训练极端色盲增强版只需将 `--input-mode` 改为 `1ch_pca_fast`；复现 v1 基线请用 `--arch crnn --input-mode 2ch_orig`。

---

## 零 PyTorch 单核部署推理

纯部署环境只需 `pip install -r requirements-deploy.txt`（`opencv-python`、`numpy`、`onnxruntime`）：

```bash
OMP_NUM_THREADS=1 python3 -m model.infer_onnx \
  --image path/to/hud.png \
  --model path/to/conv_ctc_1ch_bg_dist_zpad_s1.onnx \
  --threads 1 --fast-match --benchmark 300
```

212 张测试 HUD（平均 5.13 字段/图，全单线程内存 BGR 图）的阶段耗时对比：

| 阶段 | v1 `CRNN-2ch` | `ConvCTC bg_dist` | `ConvCTC pca_fast` |
|---|---:|---:|---:|
| 预处理（规范化 + 梯度 + 匹配 + 裁剪） | 2.15 ms | 1.80 ms *(快匹配 1.39)* | 1.81 ms *(快匹配 1.44)* |
| Crop 张量化（`32×96`） | 1.51 ms | **0.59 ms** | 1.23 ms |
| ONNX Runtime 前向 | 3.09 ms | **1.71 ms** | **1.71 ms** |
| CTC Greedy Decode | 0.03 ms | 0.03 ms | 0.03 ms |
| **合计（内存图 → 字段）** | **6.78 ms** | **4.13 ms（快匹配 3.72）** | **4.78 ms（快匹配 4.41）** |

---

## 离线造标、目录结构与测试

<details>
<summary>展开查看：离线 PaddleOCR 双模型造标命令 & 预处理 CLI</summary>

离线造标依赖 `PP-OCRv6_medium_rec` + `PP-OCRv5_server_rec` 双模型交叉校验与人工复核（部署推理完全不依赖 PaddleOCR）：

```bash
# 1. 预处理裁剪素材池
EVO_POOL=/path/to/evo-pool
python3 -m preprocess --labels "$EVO_POOL/labels.jsonl" --root "$EVO_POOL" \
  --out out/hud_ocr_crops --save-crops --exclude-ids preprocess/assets/excluded_ids.txt

# 2. 双模型打标与复核（独立 .venv-paddle 环境）
.venv-paddle/bin/python -m data_pipeline.paddle_ocr --output out/hud_ocr_crops/paddle_raw.jsonl --model PP-OCRv6_medium_rec
.venv-paddle/bin/python -m data_pipeline.paddle_ocr --output out/hud_ocr_crops/paddle_raw_v5_server.jsonl --model PP-OCRv5_server_rec
.venv-paddle/bin/python -m data_pipeline.tight_recheck
python3 -m data_pipeline.review
python3 -m data_pipeline.finalize

# 3. 手工重新框选模板（按需）
EVO_POOL=/path/to/evo-pool python3 -m preprocess.template_picker
```

</details>

```text
preprocess/          # 梯度模板匹配、快速早停、锚点裁剪、可视化与 CLI
preprocess/assets/   # hud_layout.json（[4.0, 6.8]）、12 张锚点模板、修正/排除清单
model/               # preprocess_crop / conv_ctc / crnn / augment / dataset / train / export / infer
data_pipeline/       # 离线造标、连通分量去重划分、零泄漏合成（synth_crops）、一键评测（eval_suite）
tests/               # 预处理、色盲前处理、去重切分与模型单元测试
docs/images/         # 流程、色盲前端、架构演进与实测总览配图
docs/reports/        # v1 / v1.1 机器可读指标与 Evo 对比 JSON
CHANGELOG.md         # 版本演进记录、实测对比与贡献者致谢
```

运行单元测试（含模型测试请用 `.venv/bin/python`）：

```bash
python3 -m unittest discover -s tests -v
```

---

## 迭代记录与致谢

- 完整版本演进、性能对比与贡献分工见 **[CHANGELOG.md](CHANGELOG.md)**。
- 本项目由 **@Jas0nG** 发起并首创 `v1`（`CRNN-2ch-v1`）梯度模板锚点预处理、双模型离线造标流水线与基准评测架构；`v1.1`（`ConvCTC-1ch`）基于 `v1` 演进，由 **@Relogys** 完成多比例全量扩增、单通道色盲鲁棒前端、零 GRU `ConvCTC` 与零泄漏合成评测落地，**@Jas0nG** 参与关键方案评审。
- 感谢 Evo 主仓 Owner **@AugustHuangMX** 建立合规脱敏素材池体系（由 **@Relogys** 打通同步通道并参与建设处理），感谢 **@weeplies** 提供游戏字形参考，以及所有匿名向 Evo Tracker 素材池贡献脱敏样本的社区玩家。
