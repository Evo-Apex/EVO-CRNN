# Changelog & 版本演进记录

本文件记录 **EVO-CRNN** 从初版架构奠基、单通道色盲轻量化到统一 15 字符全界面纯 4D 引擎与流式 HUD 核心的完整迭代脉络、实测数据与贡献者分工。

---

## [v2.1-hardened-15ch] — 2026-12-30

> **问题驱动与协作**：针对 **@jackliu1111** 300 份全分辨率端到端总结页测试暴露的三类真实边角翻车（冠军页纯金空栏暗水印 `#1`、滑入半路纯中文「小隊排名」、不对称非标黑边空顶栏），结合 **@Jas0nG** 精准定位的暗水印归一化显影根因、`#` 模板动态锚定建议与“0.3 MiB 微模型以预处理前置拦截为主、保持高纯度专精”原则，由 **@Relogys** 完成确定性总结页门控、前端物理底噪地板、零泄漏真实负样本挖掘与 `v2.1` 双权重重训验收。

### 核心演进（`v2.0` → `v2.1`）
| 维度 | `v2.0 bg_dist` | `v2.0 pca_fast` | **`v2.1 bg_dist`** *(瘦身精炼)* | **`v2.1 pca_fast`** *(物理 RMS)* |
|---|---:|---:|---:|---:|
| 7,171 正样本总精度 | 99.89% | 99.92% | **99.85%** *(7,160/7,171)* | **99.86%** *(7,161/7,171)* |
| 总结页门控精确率 | 99.98% | 99.95% | **99.97%** *(覆盖 99.80%)* | **99.98%** *(覆盖 99.69%)* |
| 经验值页 XP 222 | 100.00% | 100.00% | **100.00%** | **100.00%** |
| 双位数色盲压测 360 | 99.72% | 100.00% | **100.00%** | **100.00%** |
| 真实非数字 1,414 拒识 *(纯模型)* | — | — | **96.04%** *(纯卡/随机 100%)* | **99.43%** *(4 类 100%)* |
| 三类实拍翻车原图拦截 | 1/3 | 2/3 | **3/3 (100%)** | **3/3 (100%)** |
| 单核总结页 17 格 (`ORT` / `cv2`) | 9.87 / 12.80 ms | 12.38 / 15.51 ms | **9.63 / 13.21 ms** | **12.61 / 15.38 ms** |

### 新增与改进
- **确定性总结页预处理层（[`preprocess/summary_gate.py`](preprocess/summary_gate.py) + [`preprocess/screen_cropper.py`](preprocess/screen_cropper.py)）**：
  - 新增 `detect_bars_universal()` 四边独立平坦度 + 水平直线阶跃黑边检测，突破固定对称黑边假设，兼容不对称非标黑边且正常总结页 `0/80` 零误裁。
  - 新增 `SummaryTopAnchor` 三语色盲安全 `#` / `第` 轮廓双模板动态锚定（[`preprocess/assets/summary_templates/`](preprocess/assets/summary_templates/)）：搭配原始 3D BGR 跨度门槛（`>= 48`）拦截冠军暗水印、剥离左侧纯文字标签、在滑入半路带右缘两位数安全边距救援 `#10` 并同步屏蔽 `squad_kills` 防串框。
  - 新增入批前物理色差短路 `has_foreground_signal()`、单双排空队友槽三带检测 `teammate_slot_present()` 与实机连帧顶栏静帧门控 `TopBannerStillnessGate`。
- **物理底噪地板与 `pca_fast` RMS 重构（[`model/preprocess_crop.py`](model/preprocess_crop.py)）**：
  - `1ch_bg_dist_zpad` 升级物理色差归一化底噪地板 `BG_DIST_MIN_SPAN=40.0`；`1ch_pca_fast` 取消低方差 `1e-6` 无限拉伸改为保留主轴物理欧氏 RMS 跨度，`.onnx.meta.json` 新增 `preprocess_version=2` 与 `norm_min_span=40.0` 防部署漂移。
- **零泄漏真实负样本挖掘与防松弛阈值校准**：
  - 新增 [`data_pipeline/v2_mine_real_negatives.py`](data_pipeline/v2_mine_real_negatives.py) 严格对齐正样本 SHA-256 与 `match_key` 切分，构建 10/10 零重叠真实负样本池（锁定 1,414 测试审计集）；`model/train.py` 与 `model/dataset.py` 新增 `--real-neg-manifest` 与防泄漏断言。
  - 实测对比验证了微模型容量边界：默认 `bg_dist` 采用 1,851 条瘦身精准边界负样本从头训练 50 轮，在保住 `99.85%` 正样本精度与 `0.53 ms` 极速的同时 3/3 拦截实拍翻车图；`pca_fast` 从头训练 46 轮达成 `99.86%` 正样本 + `99.43%` 真实负样本双料全能。
  - `data_pipeline/v2_eval_suite.py` 新增真实负样本分项审计与安全阈值校准下界；`model/infer_onnx.py` 支持 Windows 非 ASCII 路径内存缓冲加载；单元测试扩充至 **35 项全通过**。

---

## [v2.0-unified-15ch] — 2026-12-29

> **迭代基线**：基于 **@Jas0nG** 发起的 `v1` 架构与 `v1.1` 单通道 `ConvCTC` 路线演进，并结合 **@Jas0nG** 的字符集收敛思路与 **@jackliu1111** 对总结页千位逗号与斜杠边界的提醒完成全界面统一设计。  
> **本版推进**：由 **@Relogys** 完成 6,409 图 / 71,550 标签三界面联合数据集构建、纯 4D `ConvCTCv2` 架构、双后端零依赖 `cv2.dnn` 推理、合法性头 + 语法 DFA 门控、难例挖掘回炉与 `stream/` 实时流式引擎落地。

### 核心演进（`v1` → `v1.1` → `v2.0`）
| 维度 | `v1`（`CRNN-2ch`） | `v1.1`（`ConvCTC-1ch`） | `v2.0`（`ConvCTCv2-15ch`） |
|---|---:|---:|---:|
| 覆盖界面 | 仅局内 HUD | 仅局内 HUD（全 9 比例） | **局内 HUD + 总结页 17 格 + 经验页 12 格** |
| 字符集 | 13 类 | 13 类 | **15 类（新增 `:` 与 `/`）** |
| 参数量 / ONNX 体积 | 246K / `0.942 MiB` | 76.1K / `0.292 MiB` | **77.4K / `0.300 MiB`** |
| 推理依赖 | `cv2` + `onnxruntime` | `cv2` + `onnxruntime` | **纯 OpenCV `cv2.dnn`（零 PyTorch、零 ORT）** |
| 数据规模（总标签） | 2,642 *(test 264)* | 10,735 *(test 1,087)* | **71,550 *(test 7,171)*** |
| 三界面总精度 | — | — | **99.89% (`bg_dist`) / 99.92% (`pca_fast`)** |
| 空白 / 强反光拒识 | 无合法性头 | 无合法性头 | **200/200 (100.00%)** |
| 单核总结页 17 格耗时 | — | — | **9.87 ms (`ort`) / 12.80 ms (`cv2`)** |

### 新增与改进
- **统一 15 字符纯 4D `ConvCTCv2`（[`model/conv_ctc_v2.py`](model/conv_ctc_v2.py)）**：
  - 将 3D `Conv1d` 重构为纯 4D `Conv2d(k=(1,5))`，彻底消除动态宽度下的 `Squeeze`/`Reshape` 算子限制，在 OpenCV `cv2.dnn` 与 `onnxruntime` 上单权重同时支持 `W=96` 与 `W=128`，双后端最大绝对误差 `≤ 2.1e-5`。
  - 字符集扩展至 `0123456789+-?:/`（16 类含 blank），总结页自动忽略千位逗号 `,` 与「第」字，经验值页自动忽略 `RP` / `排位点数`，统一吐出干净数值。
  - 新增独立 `valid_logit` 合法性二分类头，并配套 [`model/decode_v2.py`](model/decode_v2.py) 严格字段字符白名单与正规语法 DFA（拒绝前导零 `00`/`05`、`+0` 等非法串），空白/强反光 200/200 零漏放。
- **三界面联合数据工程与难例回炉**：
  - 新增 [`preprocess/screen_cropper.py`](preprocess/screen_cropper.py) 与 [`data_pipeline/v2_build_dataset.py`](data_pipeline/v2_build_dataset.py)，联合汇聚 HUD（10,735）+ 总结页自己与两队友（58,373）+ 经验值页 12 格（2,442）共 **71,550** 条验证标签，按物理文件 SHA-256 与 `match_key` 连通分量零泄漏切分。
  - 新增 [`data_pipeline/v2_mine_hard.py`](data_pipeline/v2_mine_hard.py) 与 [`data_pipeline/v2_eval_suite.py`](data_pipeline/v2_eval_suite.py)，严格仅在训练集执行错题/低置信/色盲难例回炉，并在 7,171 测试集上实测：`bg_dist` 总结页 **99.93%**（门控 **99.98%**）、经验页 **100.00%**、HUD **99.63%**；`pca_fast` 总结页 **99.95%**、经验页 **100.00%**、HUD **99.72%**、双位数色盲压测 **100.00%**。
- **实时流式 HUD 与交火分段引擎（[`stream/hud_stream.py`](stream/hud_stream.py)）**：
  - 新增 `InkMaskDiff` 抗背景滑动像素门控（`2×2` 局部均值防漏检，静默帧约 `0.05 ms`）、`DamageStreamTracker` 双水位单调递增防抖与 `FightSegmenter` 交火分段引擎（实时 3s / 5s 峰值 DPS 与交火明细）。
- **部署硬化与全套测试**：
  - `model/infer_onnx.py` 支持 `--backend auto | cv2 | ort`，自动读取 `.onnx.meta.json` 字符集与校准拒识阈值，纯 Python 3.14 零 PyTorch 环境通过校验；`pyproject.toml` 完整声明 `stream*` 子包；新增流式与解码单元测试至 **28 项全通过**。
- **双权重发布（GitHub Releases `v2.0-unified-15ch`）**：
  - `conv_ctc_v2_15ch_bg_dist_zpad.onnx`（默认极速均衡，0.300 MiB，单格 0.61 ms）
  - `conv_ctc_v2_15ch_pca_fast.onnx`（极端色盲与低码率增强，0.300 MiB，7,171 总精度 99.92%）

---

## [v1.1-conv-1ch] — 2026-12-29

> **迭代基线**：基于 **@Jas0nG** 发起并在 `v1`（`CRNN-2ch-v1`）建立的梯度模板匹配预处理管线、离线双模型打标流水线与 CTC 训练评估框架演进。  
> **本版推进**：由 **@Relogys** 完成多比例全量数据扩展、单通道色盲鲁棒前端与零 GRU `ConvCTC` 架构研发及 13 组消融实测；**@Jas0nG** 参与关键技术方案评审。

### 核心演进（vs `v1`）
| 维度 | `v1`（`CRNN-2ch-v1`） | `v1.1`（`ConvCTC-1ch`） | 变化 |
|---|---:|---:|---:|
| 主干架构 | 5×Conv2D + BiGRU(64×2) | 4×Conv2D + (2×1) 垂直压缩 + 2×残差空洞 Conv1D | 移除串行 GRU |
| 输入前端 | 2ch `gray + max(R,G,B)` | 1ch `bg_dist_zpad` / `pca_fast` | 通道减半、抗等亮度色盲 |
| 参数量 / ONNX 体积 | 246,174 / `0.942 MiB` | **76,102 / `0.292 MiB`** | **-69.1%（小 3.2×）** |
| 训练/评测数据规模 | 486 图 / 2,642 标签（test 264） | **2,180 图 / 10,735 标签（test 1,087）** | **×4.1 规模，覆盖 9 种比例** |
| 双位数色盲压测（360 条） | 98.33% *(纯灰度对照组仅 93.61%)* | **360/360 (100.00%)** | **零失误** |
| 极端等亮度色盲准确率 | 91.11% | **92.58% (`bg_dist`) / 93.68% (`pca_fast`)** | **+1.47% ~ +2.57%** |
| 单核整张 HUD 耗时 | 6.78 ms *(同 212 测试集)* | **3.72 ms (`bg_dist`) / 4.41 ms (`pca_fast`)** | **提速 1.54× ~ 1.82×** |

### 新增与改进
- **架构与输入前端**：
  - 新增 [`model/conv_ctc.py`](model/conv_ctc.py)：76K 参数零 GRU 纯卷积 CTC 网络，Batch=1 单核前向仅 `0.31 ms`。
  - 新增 [`model/preprocess_crop.py`](model/preprocess_crop.py)：统一训练与 ONNX 推理前处理，提供 `1ch_bg_dist_zpad` 与 `1ch_pca_fast` 两种色盲鲁棒模式，并完整兼容 `2ch_orig` / `2ch_aligned`。
  - `model/export_onnx.py` 自动写出 `.onnx.meta.json`，`model/infer_onnx.py` 启动时自动读取输入模式与尺寸；`model/__init__.py` 改为延迟导入 PyTorch，纯部署环境零 `torch` 依赖。
- **全比例兼容与速度优化**：
  - `preprocess/assets/hud_layout.json` 将宽高比门控由 `[4.0, 5.5]` 放宽至 `[4.0, 6.8]`，原生支持全部 9 种屏幕比例。
  - `preprocess/detector.py` 新增可选 `fast_early_exit`（CLI `--fast-match`），在 212 张测试 HUD 上达成 212/212 零差异早停。
- **零泄漏数据工程与评测**：
  - 修复 `data_pipeline/split.py` 按 SHA-256 + `match_key` 连通分量零泄漏划分；新增 [`data_pipeline/synth_crops.py`](data_pipeline/synth_crops.py) 零泄漏字形合成与 [`data_pipeline/eval_suite.py`](data_pipeline/eval_suite.py) 一键评测。
- **双权重发布（GitHub Releases `v1.1-conv-1ch`）**：
  - `conv_ctc_1ch_bg_dist_zpad_s1.onnx`（3.72 ms）与 `conv_ctc_1ch_pca_fast_s1.onnx`（4.41 ms）。

---

## [v1] — 2026-12-29

> **核心作者**：**@Jas0nG**（项目发起、架构设计、预处理管线、训练与评估首版实现） · **@Relogys**（仓库初始化与素材池数据通道对接）

### 核心成果
- **首创固定图标梯度模板匹配管线（`preprocess/`）**：提出 `585×120` 规范画布 + `7×7` 高斯平滑 + Sobel 梯度幅值匹配 6 锚点 + 相对偏移裁剪 7 字段方案，并配套交互式 `template_picker` 工具。
- **提出两通道轻量 `CRNN-2ch-v1`（`model/`）**：以 `[gray, max(R,G,B)]` 双通道 + 5 层 Conv2D + BiGRU(64×2) + CTC 实现 **246,174 参数 / 0.942 MiB** 模型，在首版 486 图数据上达成 **99.62%（263/264）** 准确率、单核测试 HUD 均值 **5.67 ms**。
- **建立离线双模型交叉打标与复核流水线（`data_pipeline/`）**：落地 `PP-OCRv6_medium_rec` + `PP-OCRv5_server_rec` 双模型校验与人工复核治理机制。

---

## 致谢

- **@Jas0nG**：EVO-CRNN 项目发起人，奠定预处理锚点范式、v1 模型与离线造标工程基石，并参与 v1.1 方案评审与 v2 字符集边界讨论。
- **@AugustHuangMX**：Evo 主仓 Owner，构建 Evo 识别架构与合规脱敏素材池体系。
- **@Relogys**：打通素材池同步通道并参与脱敏素材池建设，负责 v1.1 与 v2.0 全界面数据工程、单通道色盲鲁棒前端、纯 4D `ConvCTCv2` 极速轻量化、零依赖推理与实时流式引擎落地。
- **@jackliu1111**：敏锐指出总结页千位逗号与斜杠跨界面字符边界，并以 300 份全分辨率端到端测试集推动 `v2.1` 冠军暗水印、滑入纯标签与不对称黑边专项加固。
- **@weeplies**：提供 Apex 游戏字形参考资源，助力字形结构分析与多界面扩展评估。
- **Evo Tracker 社区贡献者**：感谢所有匿名贡献脱敏多比例、多语言与色盲配色游戏截图的玩家，让轻量离线 OCR 能够在真实复杂对局环境中持续进化。
