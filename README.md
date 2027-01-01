# EVO-CRNN

面向 **Apex Legends** 的轻量本地多界面纯卷积数字识别与零 PyTorch 赛后全景复盘视觉引擎。

> 仓库名 `EVO-CRNN` 沿用自 `v1` 历史版本；自 `v1.1` 起已彻底移除 `BiGRU` 等循环层，当前主力识别架构为无循环层的纯 4D 卷积 CTC 网络 **`ConvCTCv2`**（`v2.3-slim` 沿用同一架构，通道瘦身为 `[16, 32, 64, 80]`）。

- **单一通用瘦身权重覆盖五域 38 格**：`v2.3-slim-universal-15ch` 采用 AVX2 16 通道对齐配置 `[16, 32, 64, 80]`，部署参数仅 **46,225**、ONNX 体积 **190,094 B（0.1813 MiB）**，以单份通用权重取代旧版双权重（`0.600 MiB`），总部署体积缩减 **3.3×**，100% 兼容既有 `.onnx.meta.json` 全部 13 项热插拔元数据契约。在 7,882 条零泄漏五域测试集上总准确率达 **99.886%（7,873 / 7,882）**，开启动态宽度分桶 `width="auto"` 同样 **99.886%**，门控放行精确率 **99.975%（7,853 / 7,855，全集仅漏 2 错）**；缩圈倒计时 364、顶部指南针 347、排位经验页 222 与双位数色盲 360 全部 **100.00%**。
- **前置确定性门控、4.7× 向量化解码与低延迟流式核心**：前置几何与色差门控配合 `norm_min_span=40.0` 物理底噪地板、纯净到退化教师帧蒸馏与横向劈字负样本，使 1,414 条真实非数字测试集纯模型拒识率达 **98.59%**（固定 `W=128`）与 **98.73%**（`width="auto"`）；`decode_batch_v2` 向量化加代数消元将 17 格解码由 `0.928 ms` 压至 **0.198 ms（提速 4.70×，误差 0.0000）**；单核端到端单格 `B1 W48` 压至 `ORT 0.252 ms / cv2.dnn 0.306 ms`，17 格总结页降至 `ORT 6.221 ms / cv2.dnn 8.067 ms`；`stream/` 新增按宽分桶、错峰心跳与置信门控跨帧对数后验 EMA。
- **零 PyTorch 赛后全景复盘引擎与 5/6 图精确 R1 标定**：顶层零 PyTorch 复盘包 [`replay/`](replay/__init__.py) 由 **15 个单职责模块**组成，包含 `v1` 有底图 `96×96` 队友残差热图头（`replay/teammate_heatmap.py`）与 `v2` 无底图 `160×160` 队友燕尾标检测器（`replay/teammate_dart160.py`）、全队 3 人护甲/三态（存活/倒地/阵亡）提取与遮挡防护，以及 `preprocess/damage_locator.py` 动态伤害右斜边定位。4 局零 M 键真实实录固定北定位中位误差压至 **3.53–4.15 m**，Match 2 热路径 P90 由 `162.8 m` 降至 **11.95 m（下降 13.6×）**；[`config/map_calibration.json`](config/map_calibration.json) 覆盖 **5 / 6** 主图精确 R1；全仓 **92 项单元测试**在 Python 3.12 与零 PyTorch Python 3.14 均通过。

快速导航：[系统架构](#端到端系统架构) · [v2.3 实测总览](#v23-实测总览) · [适用范围与工程边界](#适用范围与工程边界) · [权重下载](#预训练权重下载) · [赛后全景复盘引擎](#零-pytorch-赛后全景复盘引擎-replay) · [多界面 OCR 预处理与门控](#多界面-ocr-预处理与门控) · [抗色盲前端](#物理底噪抗色盲单通道前端) · [网络演进与语法拒识](#网络结构演进与双头语法拒识) · [实时流式引擎](#零-pytorch-实时流式-hud-引擎) · [训练与评测](#数据工程与训练评测流水线) · [部署推理](#零-pytorch-单核部署推理) · [版本记录与致谢](CHANGELOG.md)

---

## 端到端系统架构

![ConvCTCv2 v2.3-slim + replay/ 双线分层架构](docs/images/v23_slim_architecture.png)

> [!NOTE]
> 上图展示 `v2.3-slim` 阶段的双线分层架构：主线 A 以单份 `0.1813 MiB` 无循环层纯 4D `ConvCTCv2` 权重取代旧版双权重，保持 `.onnx.meta.json` 13 项热插拔契约零改动，并引入动态宽度分桶、4.7× 向量化解码与跨帧对数后验 EMA；主线 B 由顶层零 PyTorch 包 `replay/` 的 13 个单职责模块构成，负责赛后全景轨迹、安全区、血甲、阵型与死因速诊。`preprocess/` 专注纯 OCR 裁剪与门控，原有 5 个复盘路径保留延迟转发兼容层。

46K–77K 参数微模型的表征容量有限。若将大量非数字文本与背景噪点全部交由网络分类，汉字与拉丁字母笔画会挤占数字分类裕度。系统采用前置确定性过滤、微模型数字专精与纯几何赛后复盘解耦的设计：

1. **主线 A · 多界面 OCR 裁剪与确定性门控**：`preprocess/` 通过 6 个固定图标梯度锚点定位局内右上角 HUD；通过四边不对称黑边裁剪、`#` 与 `第` 高通轮廓双模板动态锚定、右缘两位数安全边距、内带色差短路与空队友三带检测过滤赛后总结页异常框；按 12 个独立纯数字区域拆分排位经验值页。
2. **主线 A · 物理底噪前端与动态宽度分桶**：`model/preprocess_crop.py` 统一采用 `1ch_bg_dist_zpad` 配合 `min_span=40.0` 底噪地板将各类色盲配色转化为亮字暗底单通道张量；`model/infer_onnx.py` 新增 `select_width_bucket` 与 `width="auto"`，按有效字宽自动选择 `48 / 64 / 96 / 128` 宽度分桶。
3. **主线 A · 瘦身纯 4D `ConvCTCv2`、向量化解码与流式引擎**：`ConvCTCv2` 瘦身通道 `[16, 32, 64, 80]` 在部署期将多分支重参数化卷积代数合并为单层标准卷积，并行输出 16 类 CTC 序列与 `GlobalMaxPool` 宽度不变的 `valid_logit` 合法性评分；`model/decode_v2.py` 通过向量化代数消元实现 4.70× 解码提速；`stream/hud_stream.py` 串联 `0.05 ms` 像素跳帧、按宽分桶、错峰心跳、跨帧对数后验 EMA 与交火 DPS 分段。
4. **主线 B · `replay/` 13 模块零 PyTorch 赛后全景复盘引擎**：基于纯 NumPy 与 OpenCV 串联局内裁片与圈号模板、`-1 s/s` 缩圈锁相、指南针 1D 相位桥接、参考帧锚定 `O(N)` 静止门控与固定北/旋转双路里程计、官方 6 图标定（5/6 精确 R1）与 3 档跨图盲认、全局 256 / 局部 512 与 `gray_1024` 亚像素精修、捍卫者黑条拦截全屏 M 键与零 M 键安全区重建、轨迹融合、5 槽护甲/血条 1D 提取、队友阵型追踪与 3 秒客观死因速诊。

<details>
<summary>查看历史架构图（v2.2 / v2.1）</summary>

![ConvCTCv2 v2.2 + replay/ 双线分层架构](docs/images/v22_replay_architecture.png)

![ConvCTCv2 v2.1 四阶段工程架构](docs/images/v21_full_architecture_pipeline.png)

</details>

---

## v2.3 实测总览

![ConvCTCv2 v2.3-slim + replay/ 全链路实测基准](docs/images/v23_slim_benchmark.png)

OCR 评测基准由零泄漏五域正样本测试集 **1,136 张原图 / 7,882 条标签**、独立双位数色盲压测集 **360 条**、真实非数字负样本审计集 **1,414 条** 与合成退化集 **400 条** 组成；其中五域正样本包含历史三域 **7,171 条**、局内缩圈倒计时 **364 条** 与顶部指南针方位角 **347 条**。全部单核 CPU 延迟均在 Intel i7-13650HX 单线程 `threads=1` 条件下实测。

### 1. `v2.3-slim` 单权重与历代模型核心指标对比

| 模型版本 | 参数 / ONNX 体积 | 五域 7,882 | 历史三域 7,171 | 缩圈 364 / 指南针 347 | 双位数色盲 360 | 真实非数字 1,414 拒识 | 总结页 17 格 ORT / cv2 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`ConvCTCv2 v2.3-slim` 通用单权重** | **46K · 0.1813 MiB** | **99.886%** · 7,873/7,882 | **99.874%** · 7,162/7,171 | **100.00% / 100.00%** | **100.00%** | **98.59% / auto 98.73%** | **6.22 / 8.07 ms** |
| `ConvCTCv2 bg_dist v2.2` 历史 | 77K · 0.3001 MiB | 99.873% · 7,872/7,882 | 99.874% · 7,162/7,171 | 100.00% / 99.71% | 100.00% | 98.02% · 1,386/1,414 | 9.95 / 13.65 ms |
| `ConvCTCv2 pca_fast v2.2` 历史 | 77K · 0.3001 MiB | 99.860% · 7,871/7,882 | 99.861% · 7,161/7,171 | 100.00% / 99.71% | 100.00% | 97.17% · 1,374/1,414 | 12.60 / 16.37 ms |
| `ConvCTCv2 bg_dist v2.1` 历史 | 77K · 0.3001 MiB | — | 99.847% · 7,160/7,171 | — | 100.00% | 96.04% · 1,358/1,414 | 9.63 / 13.21 ms |
| `ConvCTCv2 pca_fast v2.1` 历史 | 77K · 0.3001 MiB | — | 99.861% · 7,161/7,171 | — | 100.00% | 99.43% · 1,406/1,414 | 12.61 / 15.38 ms |
| `ConvCTCv2 bg_dist v2.0` 历史 | 77K · 0.3001 MiB | — | 99.888% · 7,163/7,171 | — | 99.72% | — | 9.87 / 12.80 ms |
| `ConvCTC-1ch bg_dist v1.1` 仅 HUD | 76K · 0.2921 MiB | — | — | — | 100.00% | — | — |
| `CRNN-2ch v1` 仅 HUD | 246K · 0.9422 MiB | — | — | — | 98.33% | — | — |

### 2. `v2.3-slim` 五域 7,882 条正样本与色盲评测分项明细

单权重 `conv_ctc_v2_slim_15ch_bg_dist_zpad.onnx` 校准门限为 `min_conf=0.80`、`min_valid_prob=0.60`：

| 评测分项 | 测试样本数 | `v2.3-slim` 准确率 | `v2.3-slim` 门控精确率 / 覆盖率 | `v2.2 bg_dist` 对照 |
|---|---:|---:|---:|---:|
| 局内右上角 HUD `W=96` | 1,087 | 1,082 / 1,087 · 99.54% | **99.91%**（1,077 仅漏 1 错） / 99.08% | 99.63%（门控 99.82%） |
| 赛后总结页 17 格 `W=128` | 5,862 | **5,858 / 5,862 · 99.93%** | **99.98% / 99.86%** | 99.91%（覆盖 99.74%） |
| 排位经验值页 12 格 `W=128` | 222 | **222 / 222 · 100.00%** | **100.00% / 100.00%** | 100.00% |
| 局内缩圈倒计时 `ring_clock` `W=128` | 364 | **364 / 364 · 100.00%** | **100.00% / 99.45%** | 100.00% |
| 顶部指南针方位角 `compass` `W=128` | 347 | **347 / 347 · 100.00%** | **100.00% / 99.42%** | 99.71% |
| **五域正样本合计（固定宽度 / `width="auto"`）** | **7,882** | **7,873 / 7,882 · 99.886%** | **99.975%（7,853 / 7,855，仅漏 2 错）** | 99.873%（7,872 / 7,882） |
| 独立双位数色盲压测 `stress_2digit` | 360 | **360 / 360 · 100.00%** | **100.00% / 99.44%** | 100.00% |
| 9 种色盲变换总精确率 / 等亮度色盲 | 9 × 1,087 | 97.32% / 92.82% | 真实可读等亮度色盲样本精度 **> 99.5%** | 97.38% / 92.89% |

> 说明：9 种色盲合成基准中，约 7% 的红底黑字样本会被旧色盲合成器直接擦白为无字块；剔除不可读合成擦白样本后，`v2.3-slim` 在真实可读等亮度色盲样本上的精度超过 **99.5%**，因此单份 `bg_dist` 权重即可覆盖常态与色盲模式。

### 3. 真实非数字 1,414 条与合成退化集纯模型拒识明细

下表为未启用 [preprocess/summary_gate.py](preprocess/summary_gate.py) 前置几何拦截时，直接将非数字或退化裁片输入单模型测得的纯模型拒识率：

| 非数字与异常测试分项 | 样本数 | `v2.3-slim` 纯模型拒识 | `v2.2 bg_dist` 对照 | 前置门控协同机制 |
|---|---:|---:|---:|---|
| 卡片纯文字标签 `pure_label_card` | 357 | **357 / 357 · 100.00%** | 100.00% | 固定紧缩数字框与语法 DFA 隔离 |
| 随机非数字背景 `random_non_digit_bg` | 312 | **312 / 312 · 100.00%** | 99.68% | `has_foreground_signal` 低色差短路 |
| 冠军纯金暗水印 `champ_gold_empty` | 193 | **193 / 193 · 100.00%** | 99.48% | `SummaryTopAnchor` 色差门槛与 `min_span=40` 过滤 |
| 顶栏纯文字标签 `pure_label_banner` | 305 | **303 / 305 · 99.34%** | 98.69% | 未命中 `#` 或 `第` 前缀直接跳过顶栏推理 |
| 滑入边缘截断 `slide_in_clipped` | 247 | **229 / 247 · 92.71%** | 91.09% | `SummaryTopAnchor` 右缘禁区与横向劈字负样本联合抑制 |
| **真实非数字总计（固定 `W=128`）** | **1,414** | **1,394 / 1,414 · 98.59%** | 98.02% | **线上叠加 `summary_gate` 前置几何与色差过滤** |
| **真实非数字总计（动态 `width="auto"`）** | **1,414** | **1,396 / 1,414 · 98.73%** | — | **窄幅空白与截断裁片自动落入小宽桶，拒识再升** |
| 合成空白与强反光 `empty_glare` | 200 | **200 / 200 · 100.00%** | 99.50% | CTC 全空输出与 `valid_logit` 联合拦截 |
| 合成裁切渐隐 `clipped_fade` | 200 | 182 / 200 · 91.00% | 99.00% | 真实滑入截断优先优化，配合右缘禁区前置拦截 |

`v2.3-slim` 在 `cv2.dnn` 与 `onnxruntime` 下的最大绝对误差 `<= 2.48e-5`（`PyTorch vs ORT = 1.72e-5`）。完整机器可读指标见 [docs/reports/model_v23_slim_universal_15ch_metrics.json](docs/reports/model_v23_slim_universal_15ch_metrics.json)。

### 4. 赛后全景复盘引擎实测基准

基于 4 局真实配对实录（固定北 1080p × 2 与旋转 720p 4:3 × 2，全程零 M 键）、28 局多图跨图盲认集与 9,151 帧多画幅全量实拍压测，本轮定位提精后零 PyTorch 复盘引擎 `replay/` 实测指标如下：

| 评测维度 | 评测口径与样本规模 | 实测结果 |
|---|---|---|
| **定位 · 固定北 Match 1** | 1080p · 全程零 M 键 | 8s BGR 混合热路径 **med 3.53 m / locked 3.53 m / p90 7.42 m**；全量离线 **med 3.57 m / p90 9.21 m** |
| **定位 · 固定北 Match 2** | 1080p · 含飞塔重连与 R5/R6 自动缩放 | 8s BGR 混合热路径 **med 4.15 m / locked 4.14 m / p90 11.95 m**（较旧 `162.8 m` P90 降 **13.6×**）；全量离线 **med 4.44 m / p90 14.88 m** |
| **定位 · 旋转 Match 1** | 720p 4:3 · 旋转小地图 · 零 M 键 | 8s BGR 混合热路径 **locked 8.01 m / p90 48.40 m**；全量离线 **med 7.17 m / locked 5.66 m / p90 33.43 m** |
| **定位 · 旋转 Match 2** | 720p 4:3 · 旋转小地图 · 零 M 键 | 8s BGR 混合热路径 **p90 40.86 m**；全量离线 **med 7.05 m / locked 5.86 m / p90 45.91 m** |
| **官方 R1 首圈半径标定** | 4K 底图配准外缘亚像素验证 | 补齐残月 `28,500 u` 与电力区域 `26,500 u`，现覆盖 **5 / 6** 主图精确 R1（对照组风暴点实测 `30,997.4 u` vs 官方 `31,000 u`，误差 `-2.6 u`） |
| **全程零 M 键安全区重建** | 14 轮安全区弧线 + 极坐标引导线 | **14 / 14 轮全中** · 圆心中位 **5.62 m**（最大 `19.10 m`，半径误差 `0.00 m`，`0` 假圈）；有 M 键 2-DoF 精修 **2.93 m** |
| **圈号 1–6 纯内核 6 模板** | `1,140 B` 模板 · 留出 / 旋转 / 多分辨率目检 | 固定北 **56 / 56**、旋转 720p **64 / 64**、目检 **24 / 24** 均 **100.00%**，单帧 **0.091 ms** |
| **跨图与变体盲认** | 世界尽头 4 局（6/12 图）+ 24 局非世界尽头 | 世界尽头 **4 / 4 = 100%**；非目标 24 局（残月/电力区域/风暴点/奥林匹斯）**0 / 24 零误判**，盲图已扩至前 3 视野档 `tiers[:3]` |
| **血甲 1D 提取对账真值** | 16:9 两局 + 720p 4:3 色盲两局 | 16:9 HP/护甲中位误差 **0.0 / 0.0**；720p 色盲 **0.0–1.0 / 0.0–1.0**，单核 **~0.14 ms** |
| **队友阵型距离追踪** | 4 局实录 · 热路径 `96×96` 即采即弃 | 相对中位误差 **9.1–21.6 m**，`<=30m` 精度 **55.3%–76.5%**，内存 **<60 KB / 局** |
| **多画幅稳定性全量压测** | 12+ 真实分辨率（16:9 / 16:10 / 21:9 / 4:3 / 4K） | **9,151 / 9,151 帧 0 崩溃、0 NaN/Inf** · 血甲有效率 **97.36%** · 队友色标命中率 **94.60%** |

<details>
<summary>查看历史基准图（v2.2 / v2.1）</summary>

![ConvCTCv2 v2.2 + replay/ 赛后全景复盘引擎实测基准](docs/images/v22_replay_benchmark.png)

![ConvCTCv2 v2.1 三界面基线实测总览](docs/images/v2_unified_benchmark_overview.png)

</details>

---

## 适用范围与工程边界

- **定框单行数字快速识别（Fast Rec）**：`ConvCTCv2` 是面向 15 字符集 `0123456789+-?:/` 的定框单行识别器，专精覆盖游戏内五域 38 格结构化数值字段。它不包含任意位置文本检测框（Det），适合作为上游 OCR Pipeline 的 Fast Rec 路径，与通用检测或开放文本识别引擎分层配合。
- **不包含小数点与开放多语种文本**：段位罗马数字 `I / II / III / IV`、模式与地图名称以及任意 Unicode 玩家昵称不进入 15 字符数字模型，由宿主程序按独立图标或开放文本通道处理。
- **最后 10 秒缩圈秒表推算**：缩圈倒计时在最后 10 秒切换为 `S.CC` 小数秒表格式，因字符集不含小数点 `.`，单帧解码会按语法拒识，由 [replay/ring_clock.py](replay/ring_clock.py) 的三层别名护栏结合前序 `-1 s/s` 锁相零点在有效边界内平滑推算。
- **繁体中文局内 HUD 偏移**：繁体中文局内右上角 HUD `剩餘小隊數` 相比简体少一字，数字相对 `player` 锚点右移约 19–25 基准像素，宿主接入繁体局内 HUD 时需按语言配置补齐偏移。

---

## 预训练权重下载

模型权重由 `.gitignore` 排除，统一通过 **[GitHub Releases](https://github.com/Evo-Apex/EVO-CRNN/releases)** 随同名 `.onnx.meta.json` 发布。`v2.3-slim-universal-15ch` 100% 保留 `.onnx.meta.json` 既有 13 项热插拔契约字段，推理器启动时自动读取 `input_mode`、`preprocess_version`、`norm_min_span`、`charset`、`dynamic_width` 与 `calibrated_thresholds`，可直接单文件热替换升级，不再需要同时维护两份权重。

| Release 权重文件 | 参数 / 体积与单核单格耗时 | 定位与适用场景 |
|---|---|---|
| [`conv_ctc_v2_slim_15ch_bg_dist_zpad.onnx`](https://github.com/Evo-Apex/EVO-CRNN/releases/tag/v2.3-slim-universal-15ch) | **46K · 0.1813 MiB** · **B1 W48 0.252 / 0.306 ms** · **W96 0.331 / 0.543 ms** | **OCR 主推**：单权重取代旧双权重（体积缩 3.3×），五域 99.886%、门控 99.975%、真负拒识 auto 98.73% |
| [`teammate_dart160_6ch_40_fp16.onnx`](https://github.com/Evo-Apex/EVO-CRNN/releases/tag/v2.4-teammate-dart160-v2)（含 FP32） | **17,775 部署参数 · 38.84 KB FP16 / 72.39 KB FP32** · Py3.14 端到端 **1T 1.01 ms / 20T 0.67 ms** | **v2.4 队友定位首选（无底图）**：无需底图与配准，支持多画幅裁剪，3 级回退链首层 |
| [`teammate_heatmap_5ch_48.onnx`](https://github.com/Evo-Apex/EVO-CRNN/releases/tag/v2.4-teammate-dart160-v2)（含 FP16） | **8,665 参数 · 73.23 KB FP32 / 43.79 KB FP16** · Py3.14 前向 **0.50 ms** / 端到端 **0.75 ms** | **v2.4 队友定位（有底图）**：配合已配准 `96×96` 底图残差与 `<=15 m` 近身场景 |
| [`v2.2-replay-15ch` 双权重](https://github.com/Evo-Apex/EVO-CRNN/releases/tag/v2.2-replay-15ch) | 77K · 0.3001 MiB × 2 · 0.57 / 0.68 ms | 历史兼容：初代五域 38 格 `bg_dist` + `pca_fast` 双权重 |
| [`v2.1-hardened-15ch` 双权重](https://github.com/Evo-Apex/EVO-CRNN/releases/tag/v2.1-hardened-15ch) | 77K · 0.3001 MiB × 2 · 0.53 / 0.64 ms | 历史兼容：`preprocess_version=2` 三界面 36 格加固权重 |
| [`v2.0-unified-15ch` 双权重](https://github.com/Evo-Apex/EVO-CRNN/releases/tag/v2.0-unified-15ch) | 77K · 0.3001 MiB × 2 · 0.51 / 0.61 ms | 历史兼容：`preprocess_version=1` 初代三界面 15 字符权重 |
| [`v1.1-conv-1ch` 双权重](https://github.com/Evo-Apex/EVO-CRNN/releases/tag/v1.1-conv-1ch) | 76K · 0.2921 MiB × 2 · 3.72 ms / 整组 HUD | 历史兼容：局内 HUD 专用 13 字符权重 |

<details>
<summary>查看 v2.4 / v2.3 / v2.2 / v2.1 / v2.0 / v1.1 发布权重 SHA-256 校验码</summary>

```text
# v2.4-teammate-dart160-v2（无底图 v2 队友燕尾标检测器 + 有底图 v1 队友残差热图头）
824c3ce6c4c3a0e656927ab3d6482689d3448e4a772f8bf2c6f6158d55ece737  teammate_dart160_6ch_40_fp16.onnx
26aa6bb0100c932f0edcd37939d92acd31d891648eb02317df9f7e86520ab798  teammate_dart160_6ch_40.onnx
dddbe498503b7a19cf11e88cff330deb79f6d5f41f7c1bccdcbcba42f04b577f  teammate_heatmap_5ch_48.onnx
529d1eba37622220089df4ac8bace3d9079e834e3c6bf77689a59c49bc679e87  teammate_heatmap_5ch_48_fp16.onnx

# v2.3-slim-universal-15ch
6ca83c8e78c2b5ebb0fbbb667a30d2572da7b95ed223807c173de91296cddd6a  conv_ctc_v2_slim_15ch_bg_dist_zpad.onnx

# v2.2-replay-15ch
5211a9e5ec60841721971097792b540d461b6114f9a6711154dfd2c5608a6754  conv_ctc_v2_15ch_bg_dist_zpad.onnx
2fcace43e66dd8cf06b81c0fa050ba0d85e07498c2868a6e793f00761b3a162c  conv_ctc_v2_15ch_pca_fast.onnx

# v2.1-hardened-15ch
0ba0c2e41aaf01cc618d83546a8ca79a0a4ee6ccbef5de907ad624ce64021e9e  conv_ctc_v2_15ch_bg_dist_zpad.onnx
1458f4552faa0898319ba50e268587e79e95bd6689991577a8def4373287f2c3  conv_ctc_v2_15ch_pca_fast.onnx

# v2.0-unified-15ch
ebc5a59e49bf728982c8fe252845f497194eab5ff13f6664fc805e4d3f672c93  conv_ctc_v2_15ch_bg_dist_zpad.onnx
32aa63dacb3176bd923b72fcdae1f3e448987800cfed051b39c7154668cff6fc  conv_ctc_v2_15ch_pca_fast.onnx

# v1.1-conv-1ch
a8832261380bf36f69460a907eafe4c4d252ae946c1fe00e0484a8fc5a704fd9  conv_ctc_1ch_bg_dist_zpad_s1.onnx
8f3d70621b997afaf05698a038f67b8e0e20cd03630a6af75321a102b9225072  conv_ctc_1ch_pca_fast_s1.onnx
```

</details>

---

## 零 PyTorch 赛后全景复盘引擎 `replay/`

赛后全景复盘引擎独立封装为顶层包 [`replay/`](replay/__init__.py)，全部基于纯 NumPy 与 OpenCV 实现，无任何 PyTorch 或 GPU 依赖。全包共 **15 个单职责模块**（每文件约 137–968 行），配套资产 [replay/assets/minimap_layout.json](replay/assets/minimap_layout.json)（7 画幅验证，预测与实测框偏差 `±1–3 px`）与 `1,140 B` 圈号模板 [replay/assets/ring_phase_templates.npz](replay/assets/ring_phase_templates.npz)。

> [!TIP]
> `preprocess/` 专注纯 OCR 裁剪与门控，5 个旧模块路径（`preprocess/inmatch_cropper.py`、`preprocess/compass_reader.py`、`preprocess/minimap_vo.py`、`preprocess/map_register.py`、`preprocess/inmatch_micro_hud.py`）保留薄兼容转发层，[`preprocess/__init__.py`](preprocess/__init__.py) 采用按需延迟导入，无循环依赖，保持现有调用方 100% 向下兼容。

### 1. 15 个单职责模块总览

| 模块路径 | 行数 | 核心职责与关键算法 |
|---|---:|---|
| [replay/inmatch_hud.py](replay/inmatch_hud.py) | 313 | 局内反拉伸裁片、小地图在场检测 `has_minimap_frame`（`~0.1 ms`）、缩圈进度条双态判别、圈号 1–6 纯内核 6 模板识别（`1,140 B`，`0.091 ms`） |
| [replay/ring_clock.py](replay/ring_clock.py) | 244 | `-1 s/s` 缩圈倒计时一维 RANSAC 锁相与最后 10 秒 `S.CC` 小数格式别名三层防漂移护栏 |
| [replay/compass.py](replay/compass.py) | 331 | 顶部指南针 `0..359°` 读取、256 点 1D 梯度相位桥接（`0.15 ms`，在线自标定 `px_per_deg`）、刚体光流小地图旋转模式判别 |
| [replay/minimap_vo.py](replay/minimap_vo.py) | 585 | 参考帧锚定 `O(N)` 静止门控（零慢蠕动漂移、去除每帧排序开销）、轻量固定北 LK 加 RANSAC / 旋转刚体 2D LK 与 `96×96` 环形掩码 2D FFT 双路里程计 |
| [replay/atlas.py](replay/atlas.py) | 655 | 官方 6 图标定与 5/6 精确 R1 读取、`MapAtlasPyramid` 进程级 LRU 缓存与惰性 Sobel 梯度金字塔、低掩码不足 `70%` 自动切精确 NCC（不足 `24%` 或 `<160 px` 弃权防边缘假峰） |
| [replay/minimap_register.py](replay/minimap_register.py) | 963 | `0.008 ms` 平稳帧差、全局 256 / 局部 512 配准、补齐 `tiers_4k[0]`（`664` 档）与单调缩放护栏、宽视野复活档、高置信 BGR 固定北锚点 `gray_1024`（`pad_1k=4`）亚像素微精修、旋转全局指南针常偏角 3→1 提速、飞塔维特比链与单弱锚拦截 |
| [replay/map_identifier.py](replay/map_identifier.py) | 219 | 未知地图跨 6 图盲认与已知主图季节/昼夜变体择优，盲图搜索扩展至前 3 视野档 `tiers[:3]`，分档独立超底噪维特比链 |
| [replay/fullmap_anchor.py](replay/fullmap_anchor.py) | 772 | `<0.15 ms` 全屏 M 键检测、捍卫者小队展示页顶部黑条拦截门控、512 裁片、紧邻小地图自定位防色盲/队友箭头误认、固定半径 2-DoF 安全区圆心精修与缩放视口低置信门控 |
| [replay/track_fusion.py](replay/track_fusion.py) | 267 | 不确定度加权双向融合 + 有界 2D 相似锚点闭合 + 显式四态 `skydive / locked / estimated / lost`；`skydive` 屏障置空，首尾无锚外推上限收紧至 `35s`，超出 `[0.01, 0.99]` 截断，高地速空中跨度提高 `lost` 步权重防飞塔位移错摊 |
| [replay/safe_zone_solver.py](replay/safe_zone_solver.py) | 725 | 抗闪烁轮次切分与全程零 M 键安全区白圈弧线 + 极坐标引导线圆心重建 |
| [replay/vitals.py](replay/vitals.py) | 968 | 左下角全队 3 人 5 槽定宽护甲与血条 1D 提取（`~0.14 ms`）、三态识别（`alive / knocked / dead`）、受击红闪与遮挡拒识、低饱和色盲色标采样与每波双向换血比 |
| [replay/teammate_heatmap.py](replay/teammate_heatmap.py) | 328 | v1 有底图 `96×96` 5 通道残差热图推理器（`cv2.dnn`、`8,665` 参数），配合已配准底图做双槽亚像素峰值解码 |
| [replay/teammate_dart160.py](replay/teammate_dart160.py) | 550 | v2 无底图 `160×160` 6 通道圆锥色相查询燕尾标检测器（`cv2.dnn`、`17,775` 部署参数），内置多画幅 `crop_minimap_160`、OpenCV SIMD 预分配预处理与暗屏拦截 |
| [replay/teammate_spread.py](replay/teammate_spread.py) | 327 | 热路径 `96×96` 队友点即采即弃（`<60 KB/局`）、旋转圆形外框贴边诚实标记越界、双坐标系运动学 Ping 与水印剥离 |
| [replay/diagnosis.py](replay/diagnosis.py) | 137 | 基于实证数据的 3 秒顶栏客观死因速诊标签：`final_trade` / `low_entry_shield` / `squad_spread` / `squad_spread_oor` / `outside_safe_zone` |

### 2. 队友定位双模块职责分工（v1 有底图 vs v2 无底图）

| 对比项 | `replay/teammate_heatmap.py`（v1 有底图） | `replay/teammate_dart160.py`（v2 无底图） |
|---|---|---|
| 输入前置条件 | 依赖已配准底图残差（`mm_bgr_96 - atlas_bgr_96`） | **无需底图与配准**，直接输入小地图或全屏帧 |
| 输入 / 输出尺寸 | `5 × 96 × 96` → `2 × 48 × 48` | `6 × 160 × 160` → `7 × 40 × 40`（形态 + 双槽 + 亚像素偏移） |
| 参数量与 ONNX 体积 | `8,665` 参数 · `73.23 KB` FP32 / `43.79 KB` FP16 | `17,775` 部署参数 · `72.39 KB` FP32 / `38.84 KB` FP16 |
| Py3.14 `cv2.dnn` 耗时 | 单核前向 `0.50 ms` / 端到端 `0.75 ms` | 单核端到端 **`1.01 ms`** / 多核 20T **`0.67 ms`**（预处理 `0.18 ms`） |
| 典型适用场景 | 已有稳定配准底图、注重 `<=15 m` 近身重叠加权召回 | 缺少底图、未见新图、实机实时缓冲或需要更低静态图标误报的场景 |
| 4 折 LOMO 实测 | 高召回 `74.81% F1`（`<15 m` `89.44%`）；平衡 `73.16% F1 / 81.74% P` | `0.24`: `69.68% F1`；`0.36`: **`69.37% F1 / 84.48% P / 0.39% idSw`**；`0.44`: **`66.75% F1 / 90.15% P / 0.00% idSw`** |
| 多画幅与未见实录验证 | 依赖上层底图配准覆盖率 | 992 帧冻结考卷 `DeadOffCtr@40 = 0.00%`、`DeadFP@50 = 0.00%`、`MP@45 = 0.77%`；2,537 帧全集 `DeadFP@50 = 0.00%`（0/76）；3 局未见实录无静态过滤稳定跟踪 |

宿主集成按 3 级顺序回退：**`teammate_dart160`（无底图 v2）→ `teammate_heatmap`（有底图 v1）→ 纯 CV 色块（`teammate_spread`）**。`decode_dart160_peaks` 同时输出兼容 v1 跟踪器的正北 `px96` 坐标（`dx / dy / r_px / prob`）与原生 `160×160` 坐标（`u_160 / v_160 / dx_160 / dy_160 / p_slot / p_shape`），缺权重或损坏元数据时返回 `None` 并安全回退下一级；默认阈值字典统一使用 `t_birth / t_birth_2f / t_keep / ctr_birth_margin` 四键契约。

### 3. 官方 6 张大逃杀主图坐标与 R1 首圈标定

[config/map_calibration.json](config/map_calibration.json) 统一以左上角正北归一化坐标 `[0.0, 1.0]` 映射 `4096×4096` 原生底图与 `2048×2048` 展示底图，提供精确世界尺度、小地图多档缩放视野、标准安全区半径及季节/昼夜变体元数据。本轮经 4K 底图配准外缘亚像素验证（已知对照组风暴点实测 `30,997.4 u` vs 官方 `31,000 u`，误差 `-2.6 u`），补齐残月与电力区域首圈半径，现已覆盖 **5 / 6** 主图精确 R1：

| 地图标识 | 中文名 / 英文名 | 地图边长（米） | R1 首圈半径（units / norm） | 小地图常规 / 决赛圈尺度档（4K px） | 变体支持 |
|---|---|---:|---|---|---|
| `worlds_edge` | 世界尽头 / World's Edge | `2,288.84` | `26,500 u` · `0.294078`（LiveAPI） | `664, 830, 920` / `384, 512` | `worlds_edge__holiday` |
| `olympus` | 奥林匹斯 / Olympus | `2,288.84` | `22,000 u` · `0.244141`（LiveAPI） | `664, 830, 920` / `384, 512` | `olympus__uh_winter`（冬季） |
| `storm_point` | 风暴点 / Storm Point | `2,600.96` | `31,000 u` · `0.302734`（LiveAPI） | `584, 728, 808` / `336, 448` | `storm_point__hopscotch` |
| `broken_moon` | 残月 / Broken Moon | `2,184.81` | **`28,500 u` · `0.331334`**（4K 亚像素标定） | `696, 872, 968` / `400, 536` | `broken_moon__uh` |
| `e_district` | 电力区域 / E-District | `2,184.81` | **`26,500 u` · `0.308082`**（4K 亚像素标定） | `696, 872, 968` / `400, 536` | `e_district__night`（暗夜）、`e_district__uh` |
| `kings_canyon` | 诸王峡谷 / Kings Canyon | `2,080.77` | `null`（待改图后补标） | `730, 912, 1012` / `422, 564` | 默认标准版 |

---

## 多界面 OCR 预处理与门控

![HUD 预处理与锚点裁剪流程](docs/images/hud_preprocess_pipeline.png)

### 1. 全画幅坐标映射与通用不对称黑边检测

- **多画幅基准映射**：[preprocess/assets/hud_layout.json](preprocess/assets/hud_layout.json) 将右上角 HUD 长宽比门限设为 `4.0` 至 `6.8`；[preprocess/screen_cropper.py](preprocess/screen_cropper.py) 中的 `ScreenMapping` 按顶、中、底、左、右锚点换算 `16:9`、`16:10`、`4:3` 拉伸、`4:3` 黑边、`5:4`、`21:9`、`16:11`、`29:20`、`9:8` 等画幅坐标。
- **四边独立不对称黑边检测**：`detect_bars_universal` 独立扫描上下左右四条边缘的 98% 分位亮度与相邻差分平坦度，并校验交界处 16 个分段的直线亮度阶跃。实测可裁除窗口化截去标题栏或画布偏移产生的不对称黑边，同时在 80 张正常无黑边总结页上保持 `0/80` 零误裁。

### 2. 总结页确定性门控 `preprocess/summary_gate.py`

针对赛后总结页右上角名次与小队总击杀从右向左滑入动画及冠军页纯金暗纹顶栏，`crop_summary_gated` 按四级条件顺序过滤：

- **`SummaryTopAnchor` 双模板动态锚定**：使用 [preprocess/assets/summary_templates/](preprocess/assets/summary_templates/) 中的 `#` 与 `第` 高通轮廓模板在顶栏宽带 `1350..1910` 内匹配名次前缀，兼容色盲模式与红金底色。峰值框内原始 3D BGR 色差跨度低于 `48.0` 时判为无名次空栏，过滤冠军金条暗纹与未滑入的纯文字标签。
- **右缘截断禁区与半路安全救援**：当前缀横坐标 `x > 1765` 时判为屏幕右缘截断禁区并拒识，避免两位数名次 `#10` 刚露出一半被误读为 `#1`；当 `1555 < x <= 1765` 处于半路滑入区时，校验前缀右侧留足两位数宽度与尾列色差回落后动态裁出名次，同时抑制尚未滑入的 `summary_squad_kills` 防止串框。
- **`has_foreground_signal` 入批前物理短路**：计算裁片内带背景色距 `2%–98%` 跨度，低于 `26.0` 的空白栏在组批前直接短路返回空值。
- **`teammate_slot_present` 与 `TopBannerStillnessGate`**：前者检查左右队友卡核心三行色差跨度，单排或双排空槽整卡跳过；后者以 `135×30` 顶栏缩略图帧差供实机连帧分离即时中卡读取与停稳顶栏读取。

### 3. 五域 38 个纯数值字段清单

| 界面或数据域 | 推理宽度 | 字段数 | 覆盖字段与门控特性 |
|---|---:|---:|---|
| 局内右上角 HUD | `auto` / `W=96` | 7 格 | `remaining_squads`、`players`、`kills`、`assists`、`participation`、`damage`、`rp_delta`；6 图标双模板定位 |
| 局内缩圈倒计时 | `auto` / `W=128` | 1 格 | `ring_clock`，由 [replay/inmatch_hud.py](replay/inmatch_hud.py) `detect_ring_closing_bar` 自动路由 `ring_clock_wait` 前导零 `MM:SS` 与 `ring_clock_close` `M:SS` 状态 |
| 局内顶部指南针 | `auto` / `W=96` | 1 格 | `compass_heading`，`0` 至 `359` 度整数方位角，简繁英三语主方向刻度统一为英文字母 |
| 赛后总结页 | `auto` / `W=128` | 17 格 | `summary_placement`、`summary_squad_kills`，以及自己与左右两队友各自的 `kda`、`damage`、`survival_time`、`revives`、`respawns`；CTC 自动忽略千位逗号 `,` 与 `#`、`第` |
| 排位经验值页 | `auto` / `W=128` | 12 格 | `xp_rp_shown`、`xp_progress`、`xp_combat_total`、`xp_bonus_total`、`xp_placement_total`、`xp_kills_count`、`xp_kills_pts`、`xp_assists_count`、`xp_assists_pts`、`xp_placement_rank`、`xp_placement_pts`、`xp_entry_fee`；CTC 自动忽略 `RP` 与 `排位点数` |

---

## 物理底噪抗色盲单通道前端

![单通道色盲鲁棒前端对比](docs/images/single_channel_colorblind_compare.png)

训练数据集与线上推理统一调用 [model/preprocess_crop.py](model/preprocess_crop.py) 中的 `crop_bgr_to_tensor`，固定高度 `H=32` 等比缩放，仅对有效字宽执行 `uint8` 直方图 `2%–98%` 分位数归一化后再做右侧零填充，避免斜向分割线被边缘复制拉伸成伪横笔画。

- **`1ch_bg_dist_zpad` 统一默认前端**：采样裁片上下边框与左缘像素取中位 BGR 背景色，逐像素计算 RGB 欧氏均方根色距，对三维色彩空间正交旋转保持不变，配合 `BG_DIST_MIN_SPAN=40.0` 物理色差底噪地板抑制低对比度底纹放大。`v2.3-slim` 借助冻结 `v2.2` 教师纯净视图向色盲、等亮度与眩光退化视图蒸馏，仅用单一 `1ch_bg_dist_zpad` 权重即可同时覆盖常态与色盲场景。
- **`1ch_pca_fast` 与 `2ch_*` 历史兼容路径**：保留 `3×3` 协方差主轴投影加物理均方根尺度前端（供历史 `v2.2 / v2.1 / v2.0` 双权重使用）与 `v1` 双通道路径。

<details>
<summary>查看 v1 双通道输入历史示意图</summary>

![v1 双通道输入示例](docs/images/two_channel_input.png)

</details>

---

## 网络结构演进与双头语法拒识

![CRNN-2ch-v1 与 ConvCTC-1ch-v1.1 结构对比](docs/images/conv_ctc_architecture.png)

仓库支持 `--arch conv_ctc_v2 | conv_ctc | crnn` 三代模型结构，其中 `ConvCTCv2` 支持通过 `--cnn-channels` 配置通道宽度：

| 架构代际 | 源码模块 | 通道与参数量 | ONNX 体积 | 字符类数 | 核心结构特征 |
|---|---|---:|---:|---:|---|
| **`ConvCTCv2`（`v2.3-slim` 主推）** | [model/conv_ctc_v2.py](model/conv_ctc_v2.py) | `[16,32,64,80]` · **46,225** | **0.1813 MiB** | 16 类 | AVX2 16 通道对齐、零 RNN/GRU 纯 4D 卷积 + `RepConv2d` 融合 + `GlobalMaxPool` 合法性头 |
| `ConvCTCv2`（`v2.0–v2.2`） | [model/conv_ctc_v2.py](model/conv_ctc_v2.py) | `[24,48,80,96]` · 77,441 | 0.3001 MiB | 16 类 | 同结构标准宽度配置，需双权重覆盖色盲切换 |
| `ConvCTC`（`v1.1`） | [model/conv_ctc.py](model/conv_ctc.py) | 76,102 | 0.2921 MiB | 14 类 | 零 GRU 纯卷积 + `2×1` 垂直压缩 + 残差空洞 1D 序列卷积 |
| `CRNN`（`v1` 历史基线） | [model/crnn.py](model/crnn.py) | 246,174 | 0.9422 MiB | 14 类 | 历史 `v1` 架构：5 层 `Conv2d` + 双向 `BiGRU` 隐藏层 64 |

### `ConvCTCv2`、`infer_onnx.py` 与 `decode_v2.py` 关键工程设计

1. **训练期多分支重参数化、部署期单分支推理**：四个卷积阶段采用 `RepConv2d` 并行训练 `3×3 + 1×3 + 3×1 + 1×1 + Identity` 分支，序列层采用 `RepDW1x5` 并行训练 `1×5 + 1×3 + 1×1` 空洞分支；导出 ONNX 前通过 `switch_to_deploy` 代数合并为单层标准 `Conv2d` 与偏置，不增加部署参数量。`v2.3-slim` 将四阶段通道对齐为 `[16, 32, 64, 80]`，契合 AVX2 SIMD 向量宽度并降低单核缓存占用。
2. **纯 4D 动态宽度分桶与原始对数接口**：全程维持 4D 张量，无 3D `Conv1d`、`Squeeze` 与 `Transpose`。`model/infer_onnx.py` 新增 `select_width_bucket` 与 `width="auto"` 动态宽度分桶（`48 / 64 / 96 / 128`），自动为短字段选择最小宽度并避免冗余零填充计算，同时提供 `infer_crops_v2_raw` 原始对数输出接口供流式跨帧融合使用。
3. **右零填充宽度不变的 `GlobalMaxPool` 合法性头**：`ConvCTCv2` 采用 `GlobalMaxPool` 配合 `97%` 梯度隔离与两层 `1×1` 瓶颈头，使同一数字在 `W=48 / 64 / 96 / 128` 下的合法性评分保持一致。
4. **4.70× 向量化字段语法 DFA 解码**：[model/decode_v2.py](model/decode_v2.py) 按 `integer`、`players`、`rp_delta`、`kda`、`duration`、`ring_clock`、`compass_heading` 七类字段规则施加前置负无穷字符掩码，计算最弱字符跨度置信度与语法对数概率差。本轮将 `decode_batch_v2` 向量化并通过代数消元省去无约束 LSE 重复计算，`B17 W128` 解码耗时由 `0.928 ms` 压至 **0.198 ms（提速 4.70×）**，数值与原实现最大差为 `0.0000`。

---

## 零 PyTorch 实时流式 HUD 引擎

![零 PyTorch 实时流式 HUD 引擎与交火分段管线](docs/images/v2_stream_dps_pipeline.png)

[stream/hud_stream.py](stream/hud_stream.py) 面向 `3.33–5 Hz` 实机被动截屏流与离线 4K60 录像快速扫描提供同源确定性流式核心，内部由显式媒体时间戳 `t_sec` 驱动，不耦合系统墙钟：

1. **`InkMaskDiff` 抗半透明背景滑动门控**：对 2 倍降采样灰度裁片执行 `5×5` 均值高通滤波并施加 `22.0` 死区阈值，过滤镜头旋转时半透明 HUD 背后的地形与云层亮度变化。静默帧耗时约 **0.05 ms** 并直接跳过推理，在巡航态 `3.33 Hz` 与交火态 `5.0 Hz` 之间自动切换采样率。
2. **脏字段动态宽分桶、错峰心跳与跨帧对数后验 EMA**：`StreamingHudPipeline` 将发生像素变化的脏字段按宽度分桶（`48 / 64 / 96 / 128`）分组推理，单核单格压至 **0.252–0.543 ms**；静默心跳改为轮询错峰策略，每次最多刷新 2 个静默字段以消除整组同步尖峰；调用 `infer_crops_v2_raw` 在置信门控下对连续稳定帧执行跨帧 CTC 对数后验 EMA（`alpha=0.60`），一旦字墨突变即刻清零历史缓冲，兼顾抗闪烁与零拖影。
3. **`DamageStreamTracker` 双水位单调棘轮**：依据局内累计伤害、击杀、助攻、参与分单调不减的规则，分离已确认水位 `damage_committed` 与待确认候选，过滤遮挡引起的向下跌落毛刺，防止单帧向上误读锁死单调下界，并支持断线重连大幅追平的双帧确认。
4. **`FightSegmenter` 交火分段与离线 4K 滤镜构建**：维护 3 秒与 5 秒滑动窗口峰值 DPS，默认间隔 `6.0s` 无新增伤害自动闭合交火波次并结算有效 DPS；提供 `build_ffmpeg_roi_atlas_filter` 生成兼容精简版静态 FFmpeg 白名单的 `fps + hwdownload + crop + scale + showinfo` 硬件解码裁剪滤镜串。

---

## 数据工程与训练评测流水线

### 1. 五域零泄漏正样本集与真实非数字审计集

[data_pipeline/v2_build_dataset.py](data_pipeline/v2_build_dataset.py)、[data_pipeline/v2_merge_split.py](data_pipeline/v2_merge_split.py) 与 [data_pipeline/v22_build_inmatch_dataset.py](data_pipeline/v22_build_inmatch_dataset.py) 按原图 SHA-256 `file_key` 与对局 `match_key` 连通分量联合聚类后按 `8:1:1` 切分；[data_pipeline/v2_mine_real_negatives.py](data_pipeline/v2_mine_real_negatives.py) 绑定同一连通分量挖掘五类真实非数字切片，跨 `id`、`file_key`、`match_key` 的 15 项正负样本跨集重叠检查全部为 `0`：

| 数据划分 | 源图数 | 正样本总计 | 局内 HUD | 总结页 17 格 | 经验页 12 格 | 缩圈倒计时 | 顶部指南针 | 真实非数字负样本池 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `train` | 8,927 | 62,819 | 8,569 | 46,850 | 1,968 | 2,826 | 2,606 | 10,414 |
| `val` | 1,102 | 7,682 | 1,079 | 5,661 | 252 | 351 | 339 | 1,441 |
| `test` | 1,136 | 7,882 | 1,087 | 5,862 | 222 | 364 | 347 | 1,414 |
| **合计** | **11,165** | **78,383** | **10,735** | **58,373** | **2,442** | **3,541** | **3,292** | **13,269** |

### 2. `v2.3-slim` 防过拟合训练配方与命令

`v2.3-slim` 通过以下四项防过拟合策略以 46K 参数反超旧版 77K 双权重：
- **纯净到退化教师帧蒸馏**：冻结 `v2.2` 教师在共享亚像素平移对齐的纯净视图上产出帧级软目标（`T=2.0, w=0.30`），蒸馏学生色盲、等亮度与眩光退化视图；
- **温和 EnCTC 熵正则（`0.003`）**：防止 CTC 尖峰过拟合，提升校准门限裕度；
- **横向半截劈字负样本与训练集重平衡**：按真实字墨跨度定位生成横向半截劈字负样本，并对零泄漏训练集内的 `slide_in_clipped` 重平衡，提升真实滑入边缘拒识；
- **EMA（`0.997`）+ 末 12 轮 SWA 加 BN 重估**：平滑终盘权重并重新标定批归一化统计量。

```bash
# 1. 构建总结页与经验值页双核验数据集，并与局内 HUD 合并执行零泄漏切分
.venv/bin/python -m data_pipeline.v2_build_dataset \
  --pool-root /path/to/desensitized_pool --out-dir out/v2_raw
.venv/bin/python -m data_pipeline.v2_merge_split \
  --hud-data-dir out/hud_ocr_crops --hud-splits-dir out/hud_ocr_crops/splits \
  --v2-dir out/v2_raw --out-dir out/v2_unified

# 2. 挖掘与正样本切分对齐的五类真实非数字负样本集
.venv/bin/python -m data_pipeline.v2_mine_real_negatives \
  --pool-root /path/to/desensitized_pool \
  --unified-splits-dir out/v2_unified/splits --out-dir out/v21_real_neg

# 3. 提取并双模型核验局内 ring_clock 与 compass_heading 数据，锁定既有切分合并为五域数据集
.venv/bin/python -m data_pipeline.v22_build_inmatch_dataset \
  --stage all --pool-dir /path/to/desensitized_inmatch \
  --out-dir out/v22_inmatch --unified-splits-dir out/v2_unified/splits \
  --real-neg-dir out/v21_real_neg --merged-out-dir out/v22_unified

# 4. 训练 v2.3-slim 通用单权重 ConvCTCv2 模型（[16,32,64,80] + 教师帧蒸馏 + EnCTC + SWA）
.venv/bin/python -m model.train \
  --arch conv_ctc_v2 --cnn-channels 16,32,64,80 --charset v2 \
  --input-mode 1ch_bg_dist_zpad --input-width 128 \
  --data-dir out/v22_unified --splits-dir out/v22_unified/splits \
  --real-neg-manifest out/v21_real_neg/train_real_neg.jsonl \
  --teacher-checkpoint runs/v22_bgz/best.pt --kd-weight 0.30 --kd-temp 2.0 \
  --entropy-weight 0.003 --swa-epochs 12 \
  --output-dir runs/v23_slim \
  --epochs 50 --batch-size 128 --lr 0.0022 --warmup-epochs 5 --patience 16 \
  --balance-domains --neg-ratio 0.03 --valid-loss-weight 0.30 \
  --color-augment --glare-augment --ema-decay 0.997 --cache-images --device cuda

# 5. 代数合并 RepConv 并导出纯 4D 动态宽度 ONNX，自动校验 cv2.dnn 与 ORT 数值一致性
.venv/bin/python -m model.export_onnx \
  --checkpoint runs/v23_slim/best.pt --output runs/v23_slim/model.onnx --dynamic-width

# 6. 运行五域全维评测套件：五域精度、色盲压测、1,414 真负样本分项拒识与双后端单核延迟
.venv/bin/python -m data_pipeline.v2_eval_suite \
  --checkpoint runs/v23_slim/best.pt --onnx runs/v23_slim/model.onnx \
  --splits-dir out/v22_unified/splits \
  --val-real-neg out/v21_real_neg/val_real_neg.jsonl \
  --test-real-neg out/v21_real_neg/test_real_neg.jsonl \
  --output docs/reports/model_v23_slim_universal_15ch_metrics.json
```

---

## 零 PyTorch 单核部署推理

> [!TIP]
> 生产环境仅需 `pip install opencv-python numpy` 即可通过 `--backend cv2` 完成全部多界面裁剪、门控、推理与 `replay/` 赛后全景复盘解算；若环境已安装 `onnxruntime>=1.22`，设为 `--backend auto` 或 `--backend ort` 可进一步降低单次推理耗时。

### 1. 命令行单图推理与基准测速

```bash
# 纯 OpenCV cv2.dnn 单线程推理与 300 轮端到端测速
OMP_NUM_THREADS=1 python3 -m model.infer_onnx \
  --image path/to/hud.png \
  --model path/to/conv_ctc_v2_slim_15ch_bg_dist_zpad.onnx \
  --backend cv2 --threads 1 --fast-match --benchmark 300
```

### 2. Python 集成动态宽分桶与 `replay/` 赛后全景复盘

```python
import cv2
from model.infer_onnx import OnnxHudInferencer
from preprocess.summary_gate import crop_summary_gated
from replay import (
    RingClockSample,
    attach_safe_zones_to_track,
    bridge_compass_sequence,
    build_death_diagnosis_tags,
    crop_inmatch_regions,
    estimate_trajectory_odometry,
    extract_minimap_teammate_blobs_96,
    extract_squad_vitals_1d,
    fuse_vo_and_anchors,
    has_minimap_frame,
    identify_map_from_minimap,
    infer_ring_windows_from_clock,
    load_map_calibration,
    read_compass_heading_frame,
    read_ring_phase_badge,
    reconstruct_safe_zones_from_minimap,
    register_vo_mosaic_to_map,
    solve_ring_clock_timeline,
    solve_teammate_spread_timeline,
    solve_vitals_timeline,
)

engine = OnnxHudInferencer("conv_ctc_v2_slim_15ch_bg_dist_zpad.onnx", threads=1, backend="cv2")

# 1. 赛后总结页前置门控与 17 格批量读取（支持 width="auto" 自动宽度分桶）
summary_img = cv2.imread("summary.png", cv2.IMREAD_COLOR)
crops_map, skipped_reasons = crop_summary_gated(summary_img, aspect="auto", bars="auto")
field_names = list(crops_map.keys())
decoded = engine.infer_crops_v2([crops_map[k] for k in field_names], fields=field_names, width="auto")
summary_values = {name: (None if item.rejected else item.text) for name, item in zip(field_names, decoded)}

# 2. 局内帧抽取缩圈倒计时、圈号、指南针、96x96 小地图、血甲 1D 与队友点
clock_samples, ring_phases, compass_raw, compass_strips = [], [], [], []
frames_96, timestamps, seg_ids, vitals_ticks, blobs_per_frame = [], [], [], [], []
for t_sec, frame in [(0.0, cv2.imread("inmatch_0.png")), (0.5, cv2.imread("inmatch_1.png"))]:
    present, _ = has_minimap_frame(frame, aspect="auto", bars="auto")
    if not present:
        continue
    regions = crop_inmatch_regions(frame, aspect="auto", bars="auto")
    mm_96 = cv2.resize(regions.minimap, (96, 96), interpolation=cv2.INTER_AREA)
    clk_dec = engine.infer_crops_v2([regions.ring_clock], fields=["ring_clock"], width="auto")[0]
    phase, _ = read_ring_phase_badge(frame, aspect="auto", bars=regions.bars, ring_closing=regions.ring_closing)
    clock_samples.append(
        RingClockSample(
            t=t_sec,
            raw_text=None if clk_dec.rejected else clk_dec.text,
            ring_closing=regions.ring_closing,
            confidence=clk_dec.confidence,
        )
    )
    ring_phases.append(phase)
    compass_raw.append(read_compass_heading_frame(frame, engine, aspect="auto", bars=regions.bars))
    compass_strips.append(regions.compass_strip)
    frames_96.append(mm_96)
    timestamps.append(t_sec)
    seg_ids.append(0)
    vitals_ticks.append(extract_squad_vitals_1d(frame, t_sec=t_sec, segment_id=0, bars=regions.bars))
    blobs_per_frame.append(extract_minimap_teammate_blobs_96(mm_96))

# 3. 赛后时序解算、地图盲认、轨迹配准、零 M 键安全区重建与 3 秒客观死因速诊
solved_clocks = solve_ring_clock_timeline(clock_samples)
bridged_headings, _ = bridge_compass_sequence(compass_raw, compass_strips, timestamps)
headings_deg = [r.heading_deg for r in bridged_headings]
vo_steps = estimate_trajectory_odometry(frames_96, timestamps, seg_ids, headings_deg=headings_deg)

calib = load_map_calibration()  # 默认读取 config/map_calibration.json 官方 6 图标定（含 5/6 精确 R1）
atlas_candidates = {"worlds_edge": "path/to/worlds_edge_atlas.png"}
map_slug, _ = identify_map_from_minimap(frames_96, vo_steps, atlas_candidates, calib, headings_deg=headings_deg)
if map_slug is not None:
    map_entry = calib["maps"][map_slug]
    atlas_path = atlas_candidates[map_slug]
    anchors = register_vo_mosaic_to_map(frames_96, vo_steps, atlas_path, map_entry, headings_deg=headings_deg)
    track = fuse_vo_and_anchors(vo_steps, anchors, map_entry)
    ring_windows = infer_ring_windows_from_clock(
        timestamps,
        [c.ring_clock_sec for c in solved_clocks],
        [c.ring_closing for c in solved_clocks],
        ring_phases=ring_phases,
    )
    safe_zones = reconstruct_safe_zones_from_minimap(
        frames_96, track, vo_steps, atlas_path, map_entry, ring_windows=ring_windows, anchors=anchors, headings_deg=headings_deg
    )
    track = attach_safe_zones_to_track(track, safe_zones)
    solved_vitals, _, fight_vitals = solve_vitals_timeline(vitals_ticks)
    spread_points = solve_teammate_spread_timeline(
        blobs_per_frame, track, vo_steps, map_entry, vitals_ticks=vitals_ticks, anchors=anchors, headings_deg=headings_deg
    )
    diagnosis_tags = build_death_diagnosis_tags(
        fight_vitals=fight_vitals, spread_points=spread_points, track_points=track, map_calib=map_entry
    )
```

### 3. 无底图 `160×160` 队友燕尾标检测（`TeammateDart160Inferencer`）

```python
import cv2
from replay import TeammateDart160Inferencer, crop_minimap_160

dart_engine = TeammateDart160Inferencer(model_dir="path/to/weights", strict=False)
full_frame = cv2.imread("inmatch.png", cv2.IMREAD_COLOR)

# 方式一：全屏多画幅自动裁剪（支持 16:9 / 16:10 / 21:9 / 4:3 / 4K / 黑边自适应）
preds = dart_engine.predict_full_frame(
    full_frame,
    mate1_hue_deg=176.0,
    mate2_hue_deg=38.0,
    aspect="auto",
    bars="auto",
    is_rot=False,
)

# 方式二：直接传入已裁出的小地图（非 160x160 自动缩放）
mm_160 = crop_minimap_160(full_frame, aspect="4:3-stretch", bars=None)
preds_mm = dart_engine.predict_frame(mm_160, mate1_hue_deg=176.0, mate2_hue_deg=None, is_rot=True, heading_deg=125.0)
# 返回 {0: [{slot, dx, dy, r_px, prob, u_160, v_160, dx_160, dy_160, p_slot, p_shape}, ...], 1: [...]}
```

### 4. 单核单线程端到端延迟明细

测试平台为 Intel i7-13650HX，固定 `threads=1`，耗时包含色盲前端张量化、网络前向、合法性头与向量化语法 DFA 解码全流程：

| 推理场景与批次尺寸 | `v2.3-slim` ORT | `v2.3-slim` cv2.dnn | `v2.2 bg_dist` ORT | `v2.2 bg_dist` cv2.dnn |
|---|---:|---:|---:|---:|
| 流式单格 `B1 W48`（`width="auto"`） | **0.252 ms** | **0.306 ms** | — | — |
| 流式单格 `B1 W64`（`width="auto"`） | **0.283 ms** | **0.322 ms** | — | — |
| 局内单格变化或指南针 `B1 W96` | **0.331 ms** | **0.543 ms** | 0.57 ms | 0.68 ms |
| 局内右上角 HUD 整组 7 格 `B7 W96` | **2.461 ms** | **2.810 ms** | 3.27 ms | 4.26 ms |
| 排位经验值页 12 格 `B12 W128` | **5.110 ms** | **5.997 ms** | 7.46 ms | 9.89 ms |
| 赛后总结页 17 格 `B17 W128` | **6.221 ms** | **8.067 ms** | 9.95 ms | 13.65 ms |

相比 `v2.2`，`v2.3-slim` 在 `ORT` 提速 **1.33×–1.72×**，在 `cv2.dnn` 批处理场景提速 **1.52×–1.69×**。

---

## 目录结构与单元测试

```text
config/              # map_calibration.json：官方 6 张大逃杀主图坐标、5/6 精确 R1 首圈半径与季节/昼夜变体元数据
replay/              # 零 PyTorch 赛后全景复盘引擎（15 个单职责模块：局内 HUD、锁相、指南针、里程计、多图配准、盲认、M 键、安全区、全队血甲三态、v1/v2 队友定位、阵型、速诊）
replay/assets/       # minimap_layout.json（7 画幅坐标标定）与 ring_phase_templates.npz（1,140 B 圈号 1–6 纯内核模板）
preprocess/          # 纯 OCR 裁剪与门控（HUD 6 锚点、动态伤害右斜边 damage_locator、四边不对称黑边、总结页 summary_gate）+ 5 个旧复盘路径薄兼容转发层
preprocess/assets/   # hud_layout.json、12 张 HUD 梯度模板与 2 张总结页前缀模板
model/               # 主力无循环纯 4D ConvCTCv2（含 v2.3-slim）/ ConvCTC、v1/v2 双槽置换等变队友检测网络与 ONNX 导出器、动态宽分桶与双后端推理器
stream/              # 零 PyTorch 流式引擎：InkMaskDiff 门控、按宽分桶、错峰心跳、跨帧 Logit EMA、双水位棘轮与交火分段
data_pipeline/       # 离线双模型造标、五域连通分量零泄漏划分、真实负样本挖掘、难例回炉与全维评测套件
tests/               # 覆盖预处理、总结页门控、色盲前端、动态分桶与向量化解码、流式 EMA 及 replay/ 复盘全链路的 92 项单元测试
docs/images/         # v2.3-slim 双线分层架构图、全链路实测基准图及历代工程配图
docs/reports/        # v1 / v1.1 / v2.0 / v2.1 / v2.2 / v2.3-slim 机器可读评测 JSON 与 P2 小地图连续轨迹调研报告
CHANGELOG.md         # 完整版本演进脉络、实测指标对比与贡献者分工记录
```

测试按模块拆分为 [tests/test_replay_fullmap.py](tests/test_replay_fullmap.py)、[tests/test_replay_register.py](tests/test_replay_register.py)、[tests/test_replay_safe_zone.py](tests/test_replay_safe_zone.py)、[tests/test_replay_micro_hud.py](tests/test_replay_micro_hud.py)、[tests/test_replay_teammate_heatmap.py](tests/test_replay_teammate_heatmap.py)、[tests/test_replay_teammate_dart160.py](tests/test_replay_teammate_dart160.py)、[tests/test_inmatch_replay.py](tests/test_inmatch_replay.py) 以及 [tests/test_preprocess.py](tests/test_preprocess.py)、[tests/test_summary_gate.py](tests/test_summary_gate.py)、[tests/test_model.py](tests/test_model.py)、[tests/test_stream.py](tests/test_stream.py)，全量 **92 项单元测试**在 Python 3.12 与零 PyTorch Python 3.14 环境均通过：

```bash
python3 -m unittest discover -s tests -v
```

---

## 版本演进与致谢

完整版本记录与历代指标对比见 **[CHANGELOG.md](CHANGELOG.md)**。

- **@Jas0nG**：发起 EVO-CRNN 项目并构建 `v1` 固定图标梯度锚点预处理、双通道 CRNN 与离线双模型造标基准；在 `v2.1` 定位冠军金条暗水印归一化显影根因，提出顶栏 `#` 模板动态锚定方案与前置门控保持微模型数字专精的架构原则；在 `v2.2` 建议对比光流加 RANSAC 小地图帧间追踪，并提醒控制局内小文件落盘开销。
- **@AugustHuangMX**：Evo 主仓 Owner，构建 Evo 整体识别架构与合规脱敏素材池体系。
- **@Relogys**：打通脱敏素材池同步通道并参与素材池建设，负责 `v1.1`、`v2.0`、`v2.1`、`v2.2` 与 `v2.3-slim` 数据工程、物理底噪抗色盲前端、纯 4D `ConvCTCv2` 瘦身蒸馏与向量化解码、`stream/` 实时流式引擎以及 `replay/` 13 模块零 PyTorch 赛后全景复盘引擎落地。
- **@jackliu1111**：指出总结页千位逗号与斜杠跨界面字符集边界，以 300 份全分辨率真实端到端总结页测试集定位冠军暗水印、滑入半路纯文字标签与不对称黑边三类边角问题；在 `v2.2` 指出局内 Ping 标点对小地图光流的局部遮挡边界，推动补充遮挡与毒圈叠加压测。
- **@weeplies**：提供 Apex 游戏字形参考资源，协助字形结构分析与多界面扩展评估。
- **Evo Tracker 社区贡献者**：感谢所有匿名向脱敏素材池贡献多比例、多语言与色盲配色游戏截图的玩家。
