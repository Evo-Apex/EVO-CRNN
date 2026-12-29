# EVO-CRNN

面向 **Apex Legends** 的超轻量、全本地多界面数字识别与实时流式 HUD 引擎仓库。

- **单模型三界面统一**：`v2.0` 仅凭 **77.4K 参数 / 0.300 MiB** 的纯 4D **`ConvCTCv2`**，将字符集克制扩至 **15 字符（`0-9 + - ? : /`）**，单模型通吃 **局内 HUD 7 格 + 总结页自己与两队友 17 格 + 经验值页 12 格**（7,171 测试集最高 **99.92%**）。
- **纯 OpenCV `cv2.dnn` 零额外依赖**：重构为纯 4D 张量布局，无需 PyTorch、甚至无需 `onnxruntime`，单核 CPU 扫完单格变化 HUD 仅 **0.61 ms**、整张总结页 17 格仅 **12.80 ms**（`onnxruntime` 下分别为 **0.51 ms / 9.87 ms**）。
- **高召回拒识与实时流式 DPS**：内置 `valid_logit` 合法性头（空白/强反光 **100%** 拦截）与字段语法 DFA，并配套 `stream/` 像素变化门控、双水位单调防抖与交火分段模块。

> 快速导航：[v2.0 核心成果](#v20-核心成果总览) · [权重下载](#预训练权重下载) · [实时流式引擎](#零-pytorch-实时流式-hud-引擎) · [色盲前端](#单通道色盲鲁棒前端) · [模型结构](#模型结构演进) · [训练与评测](#训练导出与评测) · [版本记录与致谢](CHANGELOG.md)

---

## v2.0 核心成果总览

![ConvCTC v2 统一 15 字符全界面实测总览](docs/images/v2_unified_benchmark_overview.png)

三界面联合零泄漏测试集公平实测（**648 张独立测试图 / 7,171 条验证标签**，Intel i7-13650HX 全单线程 `OpenCV=1`、`ORT=1`）：

| 模型 | ONNX 体积 | 7,171 总精度 | 总结页 5,862 | 经验页 222 | HUD 1,087 | 等亮度色盲 | 单核总结页 17 格 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`ConvCTCv2 bg_dist`** *(默认)* | **0.300 MiB** | **99.89%** | **99.93%** | **100.00%** | 99.63% | 93.13% | **9.87 ms** *(cv2 12.80)* |
| **`ConvCTCv2 pca_fast`** *(色盲)* | **0.300 MiB** | **99.92%** | **99.95%** | **100.00%** | **99.72%** | **93.62%** | 12.38 ms *(cv2 15.51)* |
| `ConvCTC-1ch v1.1` *(仅 HUD)* | 0.292 MiB | — | — | — | 99.72% | 93.68% | — |
| `CRNN-2ch v1` *(仅 HUD)* | 0.942 MiB | — | — | — | 99.72% | 91.11% | — |

> [!NOTE]
> - 门控校验后，`ConvCTCv2 bg_dist` 在总结页达成 **99.98%** 精确率（覆盖率 `99.93%`），经验值页 **100.00%**，双位数色盲压测（360 条）门控精确率 **100.00%**，`pca_fast` 双位数压测原始即达 **360/360 (100.00%)**。
> - 非法空白与强反光审计（200 条）双权重均达成 **200/200 (100.00%)** 拦截；`cv2.dnn` 与 `onnxruntime` 在各动态宽度（`W=96` / `W=128`）上最大绝对误差 `≤ 2.1e-5`。
> - 完整机器可读指标见 [`model_v2_unified_15ch_metrics.json`](docs/reports/model_v2_unified_15ch_metrics.json)（v1.1 与 v1 历史基准保留于 [`docs/reports/`](docs/reports/)）。

---

## 预训练权重下载

模型权重默认被 `.gitignore` 忽略，统一在 **[Releases](https://github.com/Evo-Apex/EVO-CRNN/releases)** 随同名 `.onnx.meta.json` 分发。推理模块自动读取 `.meta.json` 中的输入前端、字符集、动态宽度与校准拒识阈值，无需手动传参：

| Release 权重 | 体积 / 单核耗时 | 推荐场景 |
|---|---|---|
| [`conv_ctc_v2_15ch_bg_dist_zpad.onnx`](https://github.com/Evo-Apex/EVO-CRNN/releases/tag/v2.0-unified-15ch) | `0.300 MiB` · **0.61 ms / 格** | **v2.0 默认推荐**：三界面统一、极速均衡、空白/强反光 100% 拒识 |
| [`conv_ctc_v2_15ch_pca_fast.onnx`](https://github.com/Evo-Apex/EVO-CRNN/releases/tag/v2.0-unified-15ch) | `0.300 MiB` · **0.78 ms / 格** | **v2.0 色盲增强**：极端等亮度色盲（93.62%）与双位数压测 100% |
| [`v1.1-conv-1ch` 双权重](https://github.com/Evo-Apex/EVO-CRNN/releases/tag/v1.1-conv-1ch) | `0.292 MiB` · **3.72 ms / HUD** | 历史兼容：仅需局内 HUD 13 字符的旧版管线 |

<details>
<summary>查看 v2.0 与 v1.1 权重 SHA-256 校验码</summary>

```text
# v2.0-unified-15ch
ebc5a59e49bf728982c8fe252845f497194eab5ff13f6664fc805e4d3f672c93  conv_ctc_v2_15ch_bg_dist_zpad.onnx
32aa63dacb3176bd923b72fcdae1f3e448987800cfed051b39c7154668cff6fc  conv_ctc_v2_15ch_pca_fast.onnx

# v1.1-conv-1ch
a8832261380bf36f69460a907eafe4c4d252ae946c1fe00e0484a8fc5a704fd9  conv_ctc_1ch_bg_dist_zpad_s1.onnx
8f3d70621b997afaf05698a038f67b8e0e20cd03630a6af75321a102b9225072  conv_ctc_1ch_pca_fast_s1.onnx
```

</details>

---

## 零 PyTorch 实时流式 HUD 引擎

![零 PyTorch 实时流式 HUD 引擎与交火分段管线](docs/images/v2_stream_dps_pipeline.png)

`stream/hud_stream.py` 提供完整的单核低开销实时流式处理核心，专为 3.33 Hz 对局流与离线复盘设计：

1. **抗滑动背景像素门控（`InkMaskDiff`）**：先以边框中位 RGB 色距抑制半透明动态背景，再做 `2×2` 局部均值差分，静默帧耗时约 **0.05 ms** 直接跳过前向推理，同时保留待复核字段强制重测。
2. **纯 4D 按需推理与双头拒识**：仅把发生变化或待复核的格子打包送入 `cv2.dnn` 或 `onnxruntime`，结合 `valid_logit` 合法性头、字符白名单与严格字段语法 DFA（拦截前导零如 `00`/`05`、`+0` 与非法时间）高召回拒识异常帧。
3. **双水位单调防抖（`DamageStreamTracker`）**：伤害字段采用单调递增棘轮确认，小幅增量与大幅跳变分别执行确认机制，击杀/助攻/参与采用连续稳定确认，拦截瞬时遮挡与毛刺。
4. **交火自动分段（`FightSegmenter`）**：自动切分每场交火窗口（默认 8 秒无新增伤害闭合），实时输出 3s / 5s 滚动峰值 DPS、有效 DPS 与交火明细。

---

## 预处理流程与全比例兼容

![HUD 预处理与裁剪流程](docs/images/hud_preprocess_pipeline.png)

1. **全比例宽高比门控与规范画布**：[`hud_layout.json`](preprocess/assets/hud_layout.json) 覆盖 `[4.0, 6.8]`，原生支持 `16:9`、`16:10`、`21:9`、`4:3-stretch`、`4:3-bars`、`16:11`、`5:4`、`9:8`、`29:20` 全部 HUD 条并归一化到 `585 × 120`，拒绝误传入的整屏图。
2. **跨界面裁剪统一（[`preprocess/screen_cropper.py`](preprocess/screen_cropper.py)）**：
   - **局内 HUD 7 格**：梯度幅值 + 6 固定图标双模板快速匹配裁剪。
   - **总结页 17 格**：覆盖小队名次、小队总击杀，以及自己与左右两队友的 KDA、伤害、生存时间、急救、重生；原生忽略千位逗号 `,` 与「第」字，直接输出规范数值。
   - **经验值页 12 格**：拆分排位明细纯数字区（顶部总分、段内进度、战斗/奖励/定级合计、击杀/助攻次数与得分、名次与定级分、参赛花费），原生忽略 `RP` / `排位点数`。

> [!IMPORTANT]
> **已知边界**：
> - `rank_division`（段位罗马数字）与玩家 ID / 传奇名不进入 15 字符模型，由宿主应用走独立模板或 OCR 兜底。
> - `zh-TW`（繁体中文）局内「剩餘小隊數」相对 `player` 锚点右移约 19–25 px，接入繁体 HUD 需补语言偏移；经验值页多语言前缀（`#` / `第`）与第 30/31 赛季布局切换由宿主路由按配置适配。

---

## 单通道色盲鲁棒前端

![单通道色盲鲁棒前端对比](docs/images/single_channel_colorblind_compare.png)

训练与部署统一调用 [`model/preprocess_crop.py`](model/preprocess_crop.py) 的 `crop_bgr_to_tensor()`，保证前处理零漂移：

- **`1ch_bg_dist_zpad`（默认）**：取四周边界中位 BGR 作背景基准，计算像素 RGB 欧氏色距 + `uint8` 直方图 `2%–98%` 归一化 + 等比零填充；单格张量化仅 **0.09 ms**。
- **`1ch_pca_fast`（色盲最强）**：对降采样 BGR 像素求 1D PCA 最大色差主轴并对齐极性，极端等亮度色盲（**93.62%**）与双位数色盲压测（**100.00%**）表现最佳。
- **`2ch_orig` / `2ch_aligned`**：完整保留 v1 两通道兼容路径。

<details>
<summary>查看 v1 两通道输入历史示意图</summary>

![两通道输入示例](docs/images/two_channel_input.png)

</details>

---

## 模型结构演进

![CRNN-2ch-v1 与 ConvCTC-1ch-v1.1 结构对比](docs/images/conv_ctc_architecture.png)

仓库支持 `--arch conv_ctc_v2 | conv_ctc | crnn` 三代架构：

- **`ConvCTCv2`（[`model/conv_ctc_v2.py`](model/conv_ctc_v2.py)，v2.0 主推）**：**77,441 参数 / 0.300 MiB**。在 `ConvCTC` 基础上重构为**纯 4D 张量结构**（`Conv2d(k=(1,5))` 替代 3D `Conv1d`，消除 `Squeeze`/`Reshape` 算子对 OpenCV DNN 的动态尺寸限制），支持单权重动态宽度 `W=96`（HUD）与 `W=128`（总结页/经验页），并新增 `valid_logit` 二分类合法性头与 16 类 CTC 输出头（`blank + 0123456789+-?:/`）。
- **`ConvCTC`（[`model/conv_ctc.py`](model/conv_ctc.py)，v1.1）**：76,102 参数 / 0.292 MiB，14 类 HUD 专用纯卷积网络。
- **`CRNN`（[`model/crnn.py`](model/crnn.py)，v1 基线）**：246,174 参数 / 0.942 MiB，5×Conv2D + BiGRU(64×2)。

---

## 训练、导出与评测

### 1. 三界面零泄漏数据集划分

[`data_pipeline/v2_build_dataset.py`](data_pipeline/v2_build_dataset.py) 按物理文件 SHA-256 与 `match_key` 连通分量联合聚类后再按 `8:1:1` 切分，并硬断言三路 `id` / `file` / `match_key` 零重叠：

| 集合 | 源图数 | 验证标签总计 | 局内 HUD | 总结页 17 格 | 经验值页 12 格 |
|---|---:|---:|---:|---:|---:|
| `train` | 5,127 | 57,387 | 8,569 | 46,850 | 1,968 |
| `val` | 634 | 6,992 | 1,079 | 5,661 | 252 |
| `test` | 648 | 7,171 | 1,087 | 5,862 | 222 |
| **合计** | **6,409** | **71,550** | **10,735** | **58,373** | **2,442** |

### 2. 训练、难例回炉、导出与评测

```bash
# 1. 构建总结页与经验值页双核验数据集，并与 HUD 数据合并做零泄漏切分
.venv/bin/python -m data_pipeline.v2_build_dataset --pool-root "$EVO_POOL" --out-dir out/v2_raw
.venv/bin/python -m data_pipeline.v2_merge_split \
  --hud-data-dir out/hud_ocr_crops --hud-splits-dir out/hud_ocr_crops/splits \
  --v2-dir out/v2_raw --out-dir out/v2_unified

# 2. 训练 v2.0 ConvCTCv2（bg_dist_zpad 极速默认 / pca_fast 色盲增强）
.venv/bin/python -m model.train \
  --arch conv_ctc_v2 --charset v2 --input-mode 1ch_bg_dist_zpad --input-width 128 \
  --data-dir out/v2_unified --splits-dir out/v2_unified/splits \
  --output-dir runs/v2_bgz_stage1 \
  --epochs 60 --batch-size 128 --lr 0.002 --warmup-epochs 5 --patience 15 \
  --balance-domains --neg-ratio 0.08 --color-augment --glare-augment \
  --ema-decay 0.995 --cache-images --device cuda

# 3. 导出纯 4D 动态宽度 ONNX（自动校验 cv2.dnn 与 ORT 一致性并生成 .meta.json）
.venv/bin/python -m model.export_onnx \
  --checkpoint runs/v2_bgz_stage1/best.pt --output runs/v2_bgz_stage1/model.onnx --dynamic-width

# 4. 训练集难例挖掘（严禁触碰 val/test），随后配合 --init-from 与 --hard-manifest 回炉微调
.venv/bin/python -m data_pipeline.v2_mine_hard \
  --onnx runs/v2_bgz_stage1/model.onnx \
  --train-manifest out/v2_unified/splits/train.jsonl \
  --output out/v2_hard_mine.jsonl --colorblind-mine

# 5. 一键全维评测（三界面 / 色盲 / 双位数 / 空白拒识 / 单核 cv2 & ORT 延迟）
.venv/bin/python -m data_pipeline.v2_eval_suite \
  --checkpoint runs/v2_bgz_stage2/best.pt --onnx runs/v2_bgz_stage2/model.onnx \
  --splits-dir out/v2_unified/splits \
  --output docs/reports/model_v2_unified_15ch_metrics.json
```

> [!TIP]
> 仅部署推理时不需要 PyTorch，甚至可跳过 `onnxruntime` 直接使用纯 OpenCV `cv2.dnn`（`pip install opencv-python numpy`）。

---

## 零 PyTorch 单核部署推理

```bash
# 纯 OpenCV cv2.dnn 后端（零 PyTorch、零 onnxruntime）
OMP_NUM_THREADS=1 python3 -m model.infer_onnx \
  --image path/to/hud.png \
  --model path/to/conv_ctc_v2_15ch_bg_dist_zpad.onnx \
  --backend cv2 --threads 1 --fast-match --benchmark 300
```

单核 CPU（`OpenCV=1` / `ORT=1`）各场景端到端延迟（含张量化 + 前向 + 合法性头与字段 DFA 解码）：

| 场景（Batch × Width） | `bg_dist` ORT | `bg_dist` cv2.dnn | `pca_fast` ORT | `pca_fast` cv2.dnn |
|---|---:|---:|---:|---:|
| 局内 HUD 单格变化（`1×96`） | **0.51 ms** | **0.61 ms** | 0.66 ms | 0.78 ms |
| 局内 HUD 整组 7 格（`7×96`） | **3.27 ms** | **4.28 ms** | 4.31 ms | 5.53 ms |
| 经验值页 12 格（`12×128`） | **7.00 ms** | **9.85 ms** | 8.68 ms | 11.32 ms |
| 总结页 17 格（`17×128`） | **9.87 ms** | **12.80 ms** | 12.38 ms | 15.51 ms |

---

## 目录结构与单元测试

```text
preprocess/          # HUD 梯度锚点匹配、快速早停与多界面裁剪（screen_cropper）
preprocess/assets/   # hud_layout.json（[4.0, 6.8]）、12 张锚点模板、修正与排除清单
model/               # ConvCTCv2 / ConvCTC / CRNN / 色盲前端 / 15 字符 DFA 解码 / 双后端导出与推理
stream/              # 实时流式引擎：InkMaskDiff 门控、双水位防抖、FightSegmenter 交火分段
data_pipeline/       # 离线双模型造标、连通分量零泄漏划分、难例挖掘、多维评测套件
tests/               # 预处理、色盲前处理、去重切分、V2 模型解码与流式防抖单元测试（28 项）
docs/images/         # 流程、色盲前端、架构演进、v2.0 全界面实测与流式管线配图
docs/reports/        # v1 / v1.1 / v2.0 机器可读评测报告 JSON
CHANGELOG.md         # 版本演进记录、实测对比与贡献者致谢
```

运行全部单元测试（含流式与部署自检）：

```bash
python3 -m unittest discover -s tests -v
```

---

## 迭代记录与致谢

- 完整版本演进、性能对比与贡献分工见 **[CHANGELOG.md](CHANGELOG.md)**。
- 本项目由 **@Jas0nG** 发起并首创 `v1` 梯度模板锚点预处理、离线双模型造标与基准评测架构，并共同敲定 `v2` 字符集扩展方向；`v1.1` 与 `v2.0` 基于 `v1` 演进，由 **@Relogys** 完成 71K 三界面联合数据构建、单通道色盲鲁棒前端、纯 4D `ConvCTCv2` 零依赖推理、双头拒识与流式 HUD 核心落地。
- 感谢 Evo 主仓 Owner **@AugustHuangMX** 建立合规脱敏素材池体系（由 **@Relogys** 打通同步通道并参与建设处理），感谢 **@jackliu1111** 指出总结页千位逗号与斜杠跨界面字符边界并共同探讨端到端验证思路，感谢 **@weeplies** 提供游戏字形参考，以及所有匿名向 Evo Tracker 素材池贡献脱敏样本的社区玩家。
