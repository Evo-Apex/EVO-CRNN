# Changelog & 版本演进记录

本文件记录 **EVO-CRNN** 从初版架构奠基到单通道极速轻量化的完整迭代脉络、实测数据演进与核心贡献者分工。

---

## [v1.1-conv-1ch] — 2026-12-29（单通道色盲鲁棒 + 无 GRU 极速轻量）

> **迭代基线**：基于 **@Jas0nG** 发起并在 `v1`（`CRNN-2ch-v1`）建立的梯度模板匹配预处理管线、离线双模型打标流水线与 CTC 训练评估框架演进。  
> **本版推进**：由 **@Relogys** 完成多比例全量数据扩展、单通道色盲鲁棒前端与零 GRU `ConvCTC` 架构研发及 13 组消融实测；**@Jas0nG** 参与关键技术方案评审。

### 核心演进（vs `v1`）
| 维度 | `v1`（`CRNN-2ch-v1`） | `v1.1`（`ConvCTC-1ch`） | 变化 |
|---|---:|---:|---:|
| 主干架构 | 5×Conv2D + BiGRU(64×2) | 3×Conv3×3 + DW-Sep Conv3×3 + (2×1) 垂直压缩 + 2×残差空洞 Conv1D (`k=5, d=1,2`) | 移除串行 GRU |
| 输入前端 | 2ch `gray + max(R,G,B)` | 1ch `bg_dist_zpad` / `pca_fast` | 通道减半、抗等亮度色盲 |
| 参数量 / ONNX 体积 | 246,174 / `0.942 MiB` | **76,102 / `0.292 MiB`** | **-69.1%（小 3.2×）** |
| 训练/评测数据规模 | 486 图 / 2,642 标签（test 264） | **2,180 图 / 10,735 标签（test 1,087）** | **×4.1 规模，覆盖 9 种比例** |
| 双位数色盲压测（360 条） | 98.33% *(纯灰度对照组仅 93.61%)* | **360/360 (100.00%)** | **零失误** |
| 极端等亮度色盲准确率 | 91.11% | **92.58% (`bg_dist`) / 93.68% (`pca_fast`)** | **+1.47% ~ +2.57%** |
| 单核整张 HUD 耗时 | 6.78 ms *(同 212 测试集)* | **3.72 ms (`bg_dist`) / 4.41 ms (`pca_fast`)** | **提速 1.54× ~ 1.82×** |

### 新增与改进
- **架构与输入前端**：
  - 新增 [`model/conv_ctc.py`](model/conv_ctc.py)：76K 参数零 GRU 纯卷积 CTC 网络，Batch=1 单核前向仅 `0.31 ms`。
  - 新增 [`model/preprocess_crop.py`](model/preprocess_crop.py)：统一训练与 ONNX 推理前处理，提供 `1ch_bg_dist_zpad`（边框中位 RGB 欧氏色距 + `uint8` 直方图归一化 + 0-pad）与 `1ch_pca_fast`（快速 1D PCA 色彩主轴）两种色盲鲁棒模式，并完整兼容 `2ch_orig` / `2ch_aligned`。
  - `model/export_onnx.py` 自动写出 `.onnx.meta.json`，`model/infer_onnx.py` 启动时自动读取输入模式与尺寸；`model/__init__.py` 改为延迟导入 PyTorch，纯部署环境零 `torch` 依赖。
- **全比例兼容与速度优化**：
  - `preprocess/assets/hud_layout.json` 将宽高比门控由 `[4.0, 5.5]` 放宽至 `[4.0, 6.8]`，原生支持 `16:9`、`16:10`、`21:9`、`4:3-stretch`、`4:3-bars`、`16:11`、`5:4`、`9:8`、`29:20`（测试集 `16:9` 279/279 = 100.00%，`4:3-stretch` 331/332 = 99.70%），同时继续拦截 `ar=1.78` 整屏图。
  - `preprocess/detector.py` 新增可选 `fast_early_exit`（CLI `--fast-match`），在 212 张测试 HUD 上达成 212/212（100.00%）零差异早停。
- **零泄漏数据工程与评测**：
  - 修复 `data_pipeline/split.py`：先按源文件 SHA-256 去重，再按 `match_key` 分组切分，并硬断言 `train / val / test` 之间 `id`、`file`、`match_key` 零重叠。
  - 修复 `model/dataset.py` 旧版 2 通道独立随机位移问题；`data_pipeline/finalize.py` 放开 5 位伤害数字 `\d{1,5}`；`model/augment.py` 新增 Apex 色盲调色板模拟与局部高光反光增强；`model/train.py` 支持 EMA、增量微调 `--init-from` 与内存缓存 `--cache-images`。
  - 新增 [`data_pipeline/synth_crops.py`](data_pipeline/synth_crops.py)（严格仅从 `train.jsonl` 提取真实字形并锁定共享字高/基线合成 S1 = 3,500 条；独立从 `val.jsonl` 合成 360 条无泄漏双位数色盲压测集）与 [`data_pipeline/eval_suite.py`](data_pipeline/eval_suite.py)。
- **文档与可视化**：
  - 新增机器可读报告 [`docs/reports/model_v1_1_conv_1ch_metrics.json`](docs/reports/model_v1_1_conv_1ch_metrics.json) 与 [`docs/reports/evo_comparison_1087.json`](docs/reports/evo_comparison_1087.json)，并补充 3 张零隐私架构/色盲/实测配图。
- **双权重发布（GitHub Releases）**：
  - `conv_ctc_1ch_bg_dist_zpad_s1.onnx`（极速默认，3.72 ms）
  - `conv_ctc_1ch_pca_fast_s1.onnx`（极端色盲与低码率录像最强，4.41 ms）

### 已知边界与下一步（v2 规划）
- `zh-TW`（繁体中文）「剩餘小隊數」比简体少 1 字，`remaining_squads` 相对 `player` 锚点右移约 19–25 px，回接 Evo 主仓前需补语言偏移或左侧搜索。
- 下一阶段 **v2** 计划将字符集克制扩至 15 字符 `0123456789+-?:/`，联合训练 HUD + 总结页 + 经验加分页数值格，用一套 ~0.3 MiB 小模型统一覆盖三类高频界面（罗马数字段位保持独立模板匹配避免与 `1` 混淆）。

---

## [v1] — 2026-12-29（初版 `CRNN-2ch-v1` 架构奠基）

> **核心作者**：**@Jas0nG**（项目发起、架构设计、预处理管线、训练与评估首版实现） · **@Relogys**（仓库初始化与素材池数据通道对接）

### 核心成果
- **首创固定图标梯度模板匹配管线（`preprocess/`）**：提出 `585×120` 规范画布 + `7×7` 高斯平滑 + Sobel 梯度幅值匹配 6 锚点（12 张红/浅双套模板）+ 相对偏移裁剪 7 字段方案，并配套交互式 `template_picker` 工具，彻底摆脱通用场景文本检测器开销。
- **提出两通道轻量 `CRNN-2ch-v1`（`model/`）**：以 `[gray, max(R,G,B)]` 双通道（`2×32×96`）+ 5 层 Conv2D + BiGRU(64×2) + CTC 实现 **246,174 参数 / 0.942 MiB** 模型，在首版 486 图 / 2,642 标签数据上达成 **99.62%（263/264）** 准确率、单核测试 HUD 均值 **5.67 ms**，相对 Evo 生产 RapidOCR 提速 **17.6×**。
- **建立离线双模型交叉打标与复核流水线（`data_pipeline/`）**：落地 `PP-OCRv6_medium_rec` + `PP-OCRv5_server_rec` 双模型校验、斜边字段紧裁剪复核、可视化审核表与 `manual_label_corrections.json` / `excluded_ids.txt` 治理机制。
- **完成端到端单核耗时剖析与 Evo 基线对比**：建立透明可复现的阶段计时基准与 `docs/reports/` 机器可读指标规范，发布首版 `v1` ONNX Release 权重。

---

## 致谢（Acknowledgements）

- **@Jas0nG**：EVO-CRNN 项目发起人，奠定预处理锚点范式、v1 模型与离线造标工程基石，并参与 v1.1 关键技术方案评审。
- **@AugustHuangMX**：Evo 主仓 Owner，构建 Evo 识别架构与合规脱敏素材池体系。
- **@Relogys**：打通素材池同步通道并参与脱敏素材池建设与处理，负责 v1.1 全比例数据扩展、单通道色盲鲁棒前端、`ConvCTC` 极速轻量化与零泄漏合成评测体系落地。
- **@weeplies**：感谢提供 Apex 游戏字形参考资源，助力字形结构分析与后续多界面扩展评估。
- **Evo Tracker 社区贡献者**：感谢所有匿名贡献脱敏多比例、多语言与色盲配色游戏截图的玩家，让轻量离线 OCR 能够在真实复杂对局环境中持续进化。
