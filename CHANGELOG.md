# Changelog 与版本演进记录

本文件记录 **EVO-CRNN** 从首版梯度锚点构建、单通道抗色盲轻量化、多界面纯 4D 引擎、总结页确定性门控加固到局内赛后复盘扩展的迭代记录、实测指标与协作分工。

---

## [v2.2-replay-15ch] — 2026-12-30

> **演进背景与协作分工**：面向赛后全景复盘场景，由 **@Relogys** 主导完成五域 78,383 标签零泄漏数据构建、双子权重重训验收、局内缩圈与指南针物理时序解算以及 7 画幅小地图轨迹预研；结合 **@Jas0nG** 提出的对比光流加 RANSAC 帧间追踪及控制局内落盘开销建议，以及 **@jackliu1111** 指出的局内 Ping 标点局部遮挡边界，补充完成了稀疏 LK 光流加 RANSAC 与 96×96 掩码 2D FFT 同台压测并定型双路融合里程计。在不改变 `77,441` 参数、`314,703 B` 即 `0.3001 MiB` 纯 4D `ConvCTCv2` 模型体积、15 字符集 `0123456789+-?:/` 与 `.onnx.meta.json` 全部 13 项热插拔元数据契约的前提下，将单模型覆盖范围由三域 36 格扩充至五域 **38 格**，新增局内左上角缩圈倒计时 `ring_clock` 与顶部指南针方位角 `compass_heading`，并完成 7 画幅小地图锚点验证。

### 核心指标对比：`v2.1` vs `v2.2`

| 评测维度 | `v2.1 bg_dist` | `v2.1 pca_fast` | **`v2.2 bg_dist`** 默认主推 | **`v2.2 pca_fast`** 色盲切换 |
|---|---:|---:|---:|---:|
| 覆盖字段规模 | 三域 36 格 | 三域 36 格 | **五域 38 格** | **五域 38 格** |
| 五域 7,882 正样本总准确率 | — | — | **99.87%** · 7,872/7,882 | **99.86%** · 7,871/7,882 |
| 历史三域 7,171 综合准确率 | 99.85% · 7,160/7,171 | 99.86% · 7,161/7,171 | **99.874%** · 7,162/7,171 | **99.861%** · 7,161/7,171 |
| 总结页 5,862 准确率 / 门控精确率 | 99.90% / 99.97% | 99.90% / 99.98% | **99.91% / 100.00%** | 99.90% / 99.98% |
| 排位经验值页 222 准确率 | 100.00% | 100.00% | **100.00%** | **100.00%** |
| 局内右上角 HUD `W=96` 1,087 准确率 | 99.54% | 99.63% | **99.63%** · 1,083/1,087 | **99.63%** · 1,083/1,087 |
| 新增局内缩圈倒计时 364 准确率 | — | — | **100.00%** · 门控精度 100.00% | **100.00%** · 覆盖率 100.00% |
| 新增顶部指南针方位角 347 准确率 | — | — | **99.71%** · 346/347 | **99.71%** · 覆盖率 100.00% |
| 双位数色盲压测 360 准确率 | 100.00% | 100.00% | **100.00%** | **100.00%** |
| 9 种色盲变换总精确率 / 等亮度色盲 | 97.45% / 93.13% | 97.50% / 93.26% | 97.38% / 92.89% | **97.49% / 93.22%** |
| 真实非数字 1,414 纯模型拒识率 | 96.04% · 1,358/1,414 | 99.43% · 1,406/1,414 | **98.02%** · 1,386/1,414 | **97.17%** · 三大类 100.00% |
| `cv2.dnn` vs `ORT` 最大绝对误差 | `<= 3.24e-5` | `<= 1.72e-5` | **`<= 2.48e-5`** | **`<= 1.72e-5`** |
| 单核 `b1_w96` 耗时 ORT / cv2 | 0.53 / 0.64 ms | 0.64 / 0.95 ms | **0.57 / 0.68 ms** | **0.66 / 0.83 ms** |
| 单核总结页 17 格耗时 ORT / cv2 | 9.63 / 13.21 ms | 12.61 / 15.38 ms | **9.95 / 13.65 ms** | **12.60 / 16.37 ms** |

### 新增与改进

- **局内缩圈倒计时与顶部指南针采集及物理时序解算**：实现于 [preprocess/inmatch_cropper.py](preprocess/inmatch_cropper.py)、[preprocess/compass_reader.py](preprocess/compass_reader.py) 与 [model/decode_v2.py](model/decode_v2.py)
  - `model/decode_v2.py` 新增 `ring_clock` 与 `compass_heading` 两类字段字符掩码及正规语法规则：`ring_clock` 兼容等待态前导零 `00:46` 与缩圈态 `1:28` 并保持既有 `duration` 对前导零的拒识不变；`compass_heading` 校验 `0` 至 `359` 度合法整数范围并保持既有 `integer` 规则不变。
  - `preprocess/inmatch_cropper.py` 新增 `has_minimap_frame` `0.1 ms` 小地图白边与右缘中段刻度在场检测、`detect_ring_closing_bar` 缩圈进度条全宽亮框加左端暖色填充双特征状态检测、`unsqueeze_crop_to_base_aspect` 拉伸画幅反归一化以及 `solve_ring_clock_timeline` `-1 s/s` 斜率一维 RANSAC 锁相器，支持跨短时天空过曝空档回填秒数并在共识不足时安全输出空值。
  - `preprocess/compass_reader.py` 新增 `read_compass_heading_frame`、`estimate_compass_strip_shift_px` 与 `bridge_compass_sequence` 256 点一维水平梯度相位互相关桥接器，单步耗时约 `0.15 ms`，由相邻有效读数在线自标定 `px_per_deg` 适配不同 FOV，并新增 `detect_minimap_rotation_mode` 环形掩码梯度比值法判别小地图固定北向或随视角旋转模式。
- **五域 78,383 标签零泄漏数据集与双子权重重训验收**：实现于 [data_pipeline/v22_build_inmatch_dataset.py](data_pipeline/v22_build_inmatch_dataset.py) 与 [data_pipeline/v2_eval_suite.py](data_pipeline/v2_eval_suite.py)
  - 锁定既有 `v2.1` 正负样本的 `file_key` 与 `match_key` 连通分量归属，构建并双模型交叉核验 `ring_clock` 3,541 条与 `compass` 3,292 条多画幅样本，合并为五域零泄漏数据集 `train 62,819 / val 7,682 / test 7,882`，与 `1,414` 真实非数字测试集跨 `id / file_key / match_key` 的 15 项重叠断言全部为 `0`。
  - 默认权重 `conv_ctc_v2_15ch_bg_dist_zpad.onnx` 校准门限为 `min_conf=0.85`、`min_valid_prob=0.60`，历史三域 7,171 格升至 `99.874%`、总结页门控精确率达 `100.00%`、真实负样本拒识率升至 `98.02%`；色盲切换权重 `conv_ctc_v2_15ch_pca_fast.onnx` 校准门限为 `min_conf=0.70`、`min_valid_prob=0.30`，新增两域准确率与门控覆盖率均达 `99.71%–100.00%`，金冠空栏、纯字卡与非数字背景三类拒识率均为 `100.00%`。完整指标见 [docs/reports/model_v22_replay_15ch_metrics.json](docs/reports/model_v22_replay_15ch_metrics.json)。
- **P2 赛后连续轨迹几何里程计实测与锚点表**：归档于 [docs/reports/p2_minimap_trajectory_rfc.md](docs/reports/p2_minimap_trajectory_rfc.md) 与 [preprocess/assets/minimap_layout.json](preprocess/assets/minimap_layout.json)
  - 完成 7 种主流画幅小地图、缩圈条、倒计时与指南针参考框验证，预测框与实测边缘中位偏差在 `±1` 至 `3 px` 以内。
  - 在 159 对实机 `2 Hz` 连续帧与 400 对已知亚像素位移样本上完成稀疏 LK 光流加双向校验加纯平移 RANSAC 与 `96×96` 环形掩码梯度场 2D FFT 相位相关同台实测，明确双路融合帧间里程计与赛季同源底图、自定义房 LiveAPI 标定清单。
  - 新增 [tests/test_inmatch_replay.py](tests/test_inmatch_replay.py)，全仓单元测试扩充至 **41 项**。

---

## [v2.1-hardened-15ch] — 2026-12-30

> **问题背景与协作分工**：针对 **@jackliu1111** 使用 300 份全分辨率真实端到端总结页测试集测出的三类边角误识——冠军页纯金空栏暗水印 `#1`、滑入半路纯中文标签、不对称非标黑边空顶栏，结合 **@Jas0nG** 指出的低色差暗水印归一化显影根因、顶栏 `#` 模板动态锚定方案以及前置预处理拦脏框以保持 `0.3001 MiB` 微模型数字专精的设计原则，由 **@Relogys** 完成总结页确定性门控、前端物理底噪地板、零泄漏真实负样本挖掘与 `v2.1` 双权重重训验收。

### 核心指标对比：`v2.0` vs `v2.1`

| 评测维度 | `v2.0 bg_dist` | `v2.0 pca_fast` | **`v2.1 bg_dist`** 默认精炼 | **`v2.1 pca_fast`** 物理 RMS |
|---|---:|---:|---:|---:|
| 7,171 正样本总精度 | 99.89% | 99.92% | **99.85%** · 7,160/7,171 | **99.86%** · 7,161/7,171 |
| 总结页 5,862 门控精确率 / 覆盖率 | 99.98% / 99.93% | 99.95% / 100.00% | **99.97% / 99.80%** | **99.98% / 99.69%** |
| 排位经验值页 222 准确率 | 100.00% | 100.00% | **100.00%** | **100.00%** |
| 双位数色盲压测 360 准确率 | 99.72% | 100.00% | **100.00%** | **100.00%** |
| 真实非数字 1,414 纯模型拒识率 | — | — | **96.04%** · 纯卡与随机背景 100% | **99.43%** · 四大类 100% |
| 三类实拍端到端异常原图拦截 | 1 / 3 | 2 / 3 | **3 / 3 · 100%** | **3 / 3 · 100%** |
| 单核总结页 17 格耗时 ORT / cv2 | 9.87 / 12.80 ms | 12.38 / 15.51 ms | **9.63 / 13.21 ms** | **12.61 / 15.38 ms** |

### 新增与改进

- **总结页确定性预处理与动态锚定**：实现于 [preprocess/summary_gate.py](preprocess/summary_gate.py) 与 [preprocess/screen_cropper.py](preprocess/screen_cropper.py)
  - 新增 `detect_bars_universal` 四边独立亮度平坦度与 16 分段直线阶跃黑边检测，解除固定比例与上下对称假设，裁除不对称非标黑边，在 80 张正常无黑边总结页上保持 `0/80` 零误裁。
  - 新增 `SummaryTopAnchor` 三语色盲兼容 `#` 与 `第` 高通轮廓双模板动态锚定，模板位于 [preprocess/assets/summary_templates/](preprocess/assets/summary_templates/)。结合峰值框原始 3D BGR 色差门槛 `>= 48.0` 过滤冠军金条暗水印并剥离左侧纯文字标签；在 `x > 1765` 右缘禁区直接拒识避免 `#10` 截半误读为 `#1`；在 `1555 < x <= 1765` 半路滑入区校验右侧两位数安全边距与尾列回落后救援名次，并同步抑制 `summary_squad_kills` 防止串框。
  - 新增入批前内带物理色差短路 `has_foreground_signal`、单双排空队友卡三带跳过 `teammate_slot_present` 与实机连帧顶栏静帧门控 `TopBannerStillnessGate`。
- **物理底噪色差地板与 `pca_fast` 物理均方根尺度重构**：实现于 [model/preprocess_crop.py](model/preprocess_crop.py)
  - `1ch_bg_dist_zpad` 直方图分位数归一化引入物理色差地板 `BG_DIST_MIN_SPAN=40.0`，抑制低对比度暗纹被放大为伪白字。
  - `1ch_pca_fast` 取消低方差 `1e-6` 无下限极差拉伸，改为乘 `PCA_RMS_SCALE` 保留主轴物理欧氏均方根色差跨度并接入同一 `40.0` 底噪地板；导出 `.onnx.meta.json` 新增 `preprocess_version=2` 与 `norm_min_span=40.0` 防止部署端前处理参数偏移。
- **零泄漏真实负样本挖掘与微模型容量配比优化**
  - 新增 [data_pipeline/v2_mine_real_negatives.py](data_pipeline/v2_mine_real_negatives.py)，复用正样本原图 SHA-256 与对局 `match_key` 划分构建五类真实非数字负样本集，锁定 1,414 条测试审计集，跨集重叠检查全部为 `0`；[model/train.py](model/train.py) 与 [model/dataset.py](model/dataset.py) 新增 `--real-neg-manifest` 及防泄漏断言。
  - 默认 `bg_dist` 权重采用 1,851 条边界负样本训练 50 轮，兼顾 **0.53 ms** 单格耗时、**99.85%** 正样本精度与 3/3 实拍异常图拦截；`pca_fast` 权重训练 46 轮达成 **99.86%** 正样本精度与 **99.43%** 真负样本纯模型拒识。
  - [data_pipeline/v2_eval_suite.py](data_pipeline/v2_eval_suite.py) 新增真实负样本分项审计与校准阈值下界；[model/infer_onnx.py](model/infer_onnx.py) 支持 Windows 非 ASCII 路径内存缓冲读取；全仓单元测试扩充至 **35 项**。

---

## [v2.0-unified-15ch] — 2026-12-29

> **演进基线与协作分工**：基于 **@Jas0nG** 构建的 `v1` 梯度锚点架构与字符集收敛思路，结合 **@jackliu1111** 指出的总结页千位逗号及斜杠跨界面字符边界，由 **@Relogys** 完成 6,409 图 / 71,550 标签三界面联合数据集构建、纯 4D `ConvCTCv2` 网络、零 ORT `cv2.dnn` 双后端推理、合法性头与语法 DFA 门控、难例回炉及 `stream/` 实时流式 DPS 引擎落地。

### 核心指标对比：`v1` → `v1.1` → `v2.0`

| 评测维度 | `v1 CRNN-2ch` | `v1.1 ConvCTC-1ch` | **`v2.0 ConvCTCv2-15ch`** |
|---|---:|---:|---:|
| 覆盖游戏界面 | 仅 16:9 局内 HUD | 局内 HUD 全 9 比例 | **局内 HUD 7 格 + 总结页 17 格 + 经验页 12 格** |
| 识别字符集 | 13 字符 `0-9+-?` | 13 字符 `0-9+-?` | **15 字符 `0-9+-?:/`** |
| 参数量 / ONNX 体积 | 246,174 / `0.9422 MiB` | 76,102 / `0.2921 MiB` | **77,441 / `0.3001 MiB`** |
| 最小部署依赖 | `cv2` + `numpy` + `onnxruntime` | `cv2` + `numpy` + `onnxruntime` | **纯 `opencv-python` + `numpy`** |
| 验证标签总规模 | 2,642 · 测试 264 | 10,735 · 测试 1,087 | **71,550 · 测试 7,171** |
| 三界面测试总精度 | — | — | **99.89% `bg_dist` / 99.92% `pca_fast`** |
| 空白与强反光合成拒识 | 无合法性头 | 无合法性头 | **200 / 200 · 100.00%** |
| 单核总结页 17 格耗时 | — | — | **9.87 ms ORT / 12.80 ms cv2** |

### 新增与改进

- **统一 15 字符纯 4D `ConvCTCv2` 网络**：实现于 [model/conv_ctc_v2.py](model/conv_ctc_v2.py)
  - 将 3D `Conv1d` 重构为纯 4D 空洞深度可分离 `Conv2d` `1×5`，配合训练期非对称多分支 `RepConv2d` 与部署期代数合并，单权重在 OpenCV `cv2.dnn` 与 `onnxruntime` 上同时支持 `W=96` 与 `W=128`，双后端最大绝对误差不超过 `2.1e-5`。
  - 字符集扩展为 `0123456789+-?:/` 共 16 类含空白符，CTC 自动忽略千位逗号 `,`、`第`、`#`、`RP` 与 `排位点数`。
  - 新增 `GlobalMaxPool` 右零填充宽度不变的 `valid_logit` 合法性头，配套 [model/decode_v2.py](model/decode_v2.py) 字段字符白名单、最弱跨度置信度与正规语法 DFA 拒识。
- **三界面联合数据工程与难例回炉**
  - 新增 [preprocess/screen_cropper.py](preprocess/screen_cropper.py)、[data_pipeline/v2_build_dataset.py](data_pipeline/v2_build_dataset.py) 与 [data_pipeline/v2_merge_split.py](data_pipeline/v2_merge_split.py)，构建 71,550 条三界面双核验标签并按文件 SHA-256 与 `match_key` 连通分量零泄漏划分。
  - 新增 [data_pipeline/v2_mine_hard.py](data_pipeline/v2_mine_hard.py) 与 [data_pipeline/v2_eval_suite.py](data_pipeline/v2_eval_suite.py)，仅在训练集挖掘错题、低置信与色盲难例并隔离高置信疑似标噪。
- **零 PyTorch 实时流式 HUD 引擎**：实现于 [stream/hud_stream.py](stream/hud_stream.py)
  - 新增 `InkMaskDiff` `0.05 ms` 抗背景滑动门控、`DamageStreamTracker` 双水位单调棘轮、`FightSegmenter` 实时 3s / 5s 峰值 DPS 交火分段器与 `build_ffmpeg_roi_atlas_filter` 离线视频裁剪滤镜生成。

---

## [v1.1-conv-1ch] — 2026-12-29

> **演进基线与协作分工**：基于 **@Jas0nG** 构建的 `v1` 预处理锚点与双模型打标框架，由 **@Relogys** 完成 9 比例 HUD 数据扩展、单通道抗色盲前端与零 GRU `ConvCTC` 架构研发及 13 组消融实测；**@Jas0nG** 参与技术方案评审。

### 核心指标对比：`v1` vs `v1.1`

| 评测维度 | `v1 CRNN-2ch` | **`v1.1 ConvCTC-1ch`** | 演进变化 |
|---|---:|---:|---|
| 网络主干 | 5 层 `Conv2d` + `BiGRU` | 4 层 `Conv2d` + `2×1` 压缩 + 2 层残差空洞 `Conv1d` | 移除串行循环层 |
| 输入前端 | 2 通道 `gray + max_rgb` | 1 通道 `bg_dist_zpad` / `pca_fast` | 通道减半、适配等亮度色盲 |
| 参数量 / ONNX 体积 | 246,174 / `0.9422 MiB` | **76,102 / `0.2921 MiB`** | 体积缩小至约三分之一 |
| HUD 数据集规模 | 486 图 / 2,642 标签 | **2,180 图 / 10,735 标签** | 覆盖 9 种画幅 |
| 双位数色盲压测 360 | 98.33% | **360 / 360 · 100.00%** | 纯灰度基线为 93.61% |
| 等亮度色盲准确率 | 91.11% | **92.58% `bg_dist` / 93.68% `pca_fast`** | 提升 1.47 至 2.57 个百分点 |
| 单核整张 HUD 端到端耗时 | 6.78 ms | **3.72 ms `bg_dist` / 4.41 ms `pca_fast`** | 耗时缩短 35% 至 45% |

### 新增与改进

- 新增 [model/conv_ctc.py](model/conv_ctc.py) 零 GRU 纯卷积网络与 [model/preprocess_crop.py](model/preprocess_crop.py) 统一前处理模块；导出自动生成 `.onnx.meta.json`，推理侧实现 PyTorch 延迟解耦。
- [preprocess/assets/hud_layout.json](preprocess/assets/hud_layout.json) 长宽比门控放宽至 `4.0` 至 `6.8`；[preprocess/detector.py](preprocess/detector.py) 新增 `--fast-match` 早停逻辑。
- 修复 [data_pipeline/split.py](data_pipeline/split.py) 为文件 SHA-256 加 `match_key` 连通分量零泄漏划分，新增 [data_pipeline/synth_crops.py](data_pipeline/synth_crops.py) 与 [data_pipeline/eval_suite.py](data_pipeline/eval_suite.py)。

---

## [v1] — 2026-12-29

> **核心贡献**：**@Jas0nG** 负责项目发起、整体架构设计、梯度锚点预处理、双通道 CRNN 训练与评测首版实现；**@Relogys** 负责仓库初始化与脱敏素材池通道对接。

### 核心成果

- 构建 `585×120` 规范画布、高斯平滑、Sobel 梯度幅值 6 图标锚点定位与相对偏移 7 字段裁剪管线，配套 `template_picker` 交互式选框工具。
- 实现 `246,174` 参数、`0.9422 MiB` 的两通道 `CRNN-2ch-v1` 模型，在首版 486 图测试集上达成 **99.62%** 准确率与单核 **5.67 ms** 平均耗时。
- 建立 `PP-OCRv6_medium_rec` 与 `PP-OCRv5_server_rec` 离线双模型交叉造标与人工复核流水线。

---

## 贡献者与致谢

- **@Jas0nG**：EVO-CRNN 项目发起人，构建梯度模板锚点预处理、`v1` 模型与离线造标工程基线，参与 `v1.1` 评审与 `v2` 字符集收敛设计；在 `v2.1` 定位暗水印归一化根因、提出 `#` 模板动态锚定方案与微模型数字专精原则；在 `v2.2` 建议对比光流加 RANSAC 小地图帧间追踪，并提醒控制局内小文件落盘开销。
- **@AugustHuangMX**：Evo 主仓 Owner，构建 Evo 识别架构与合规脱敏素材池体系。
- **@Relogys**：打通素材池同步通道并参与脱敏素材池建设，负责 `v1.1`、`v2.0`、`v2.1`、`v2.2` 五域 78,383 标签与真实负样本数据工程、物理底噪抗色盲前端、纯 4D `ConvCTCv2` 零依赖推理、总结页门控、局内缩圈与指南针赛后复盘管线、P2 小地图几何里程计预研与 `stream/` 实时流式引擎落地。
- **@jackliu1111**：指出总结页千位逗号与斜杠跨界面字符边界，以 300 份全分辨率端到端总结页测试集推动 `v2.1` 与 `v2.2` 冠军暗水印、滑入纯标签与不对称黑边专项加固；在 `v2.2` 指出局内 Ping 标点对小地图光流的局部遮挡边界，推动补充遮挡与毒圈叠加压测。
- **@weeplies**：提供 Apex 游戏字形参考资源，支持字形结构分析与多界面扩展评估。
- **Evo Tracker 社区贡献者**：感谢所有匿名向脱敏素材池贡献多比例、多语言与色盲配色游戏截图的玩家。
