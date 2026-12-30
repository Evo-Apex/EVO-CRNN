# EVO-CRNN

面向 **Apex Legends** 的轻量本地多界面数字识别与赛后复盘视觉引擎。

- **单模型覆盖五域 38 格**：`v2.2-replay-15ch` 保持 **77,441 参数**、**314,703 B** 即 **0.3001 MiB** 的纯 4D `ConvCTCv2` 结构与 **15 字符集 `0123456789+-?:/`**，向下兼容 `.onnx.meta.json` 全部 13 项热插拔元数据契约，单份权重同时覆盖局内右上角 HUD 7 格、局内缩圈倒计时 1 格、顶部指南针方位角 1 格、赛后总结页 17 格与排位经验值页 12 格共 **38 格**。在 7,882 条零泄漏五域测试集上总准确率达 **99.86%–99.87%**，其中历史三域 7,171 格达 **99.861%–99.874%**，新增 `ring_clock` 364 格双权重均达 **100.00%**，`compass_heading` 347 格均达 **99.71%**，双位数色盲 360 格均达 **100.00%**。
- **前置确定性门控与物理底噪前端**：前置几何与色差门控过滤四边不对称黑边、冠军金条暗纹、未滑稳纯文字标签、滑入右缘截断、空队友卡以及非大逃杀过渡画面；前端通过 `norm_min_span=40.0` 物理色差地板与 `pca_fast` 均方根尺度抑制低对比度底纹拉伸，默认 `bg_dist` 权重在 1,414 条真实非数字测试集上的纯模型拒识率达 **98.02%**，较 `v2.1` 提升 **1.98 个百分点**。
- **零额外推理依赖与赛后时序解算**：全图仅使用 4D 卷积与池化算子，部署无需 PyTorch，亦可脱离 `onnxruntime` 直接在 `cv2.dnn` 单线程运行，双后端最大绝对误差不超过 `2.48e-5`。单核 CPU 处理 `b1_w96` 单格耗时为 `ORT 0.57 ms`、`cv2.dnn 0.68 ms`，处理 17 格总结页为 `cv2.dnn 13.65 ms`；配套 `-1 s/s` 缩圈倒计时 RANSAC 锁相器、`0.15 ms` 指南针一维相位桥接以及 P2 小地图连续轨迹几何里程计实测基线。

快速导航：[系统架构](#端到端系统架构) · [v2.2 实测总览](#v22-实测总览) · [权重下载](#预训练权重下载) · [多界面预处理与赛后复盘解算](#多界面预处理与赛后复盘解算) · [抗色盲前端](#物理底噪抗色盲单通道前端) · [网络演进与语法拒识](#网络结构演进与双头语法拒识) · [实时流式引擎](#零-pytorch-实时流式-hud-引擎) · [训练与评测](#数据工程与训练评测流水线) · [部署推理](#零-pytorch-单核部署推理) · [版本记录与致谢](CHANGELOG.md)

---

## 端到端系统架构

![EVO-CRNN v2 系列四阶段工程架构](docs/images/v21_full_architecture_pipeline.png)

> [!NOTE]
> 上图展示 `v2` 系列通用的四阶段零依赖识别骨干。`v2.2-replay-15ch` 在不增加模型参数与权重体积的前提下，于阶段一和阶段四新增局内缩圈倒计时 `ring_clock`、顶部指南针方位角 `compass_heading` 及小地图锚点规范，将单模型覆盖范围由三域 36 格扩展至五域 38 格。

77,441 参数微模型的表征容量有限。若将大量非数字文本与背景噪点全部交由网络分类，汉字与拉丁字母笔画会挤占数字分类裕度。系统采用前置确定性过滤与后端物理时序约束相结合的四阶段流水线：

1. **阶段一 · 多界面裁剪与确定性门控**：局内右上角 HUD 通过 6 个固定图标梯度锚点定位；局内左上角缩圈倒计时、小地图与顶部指南针通过四边黑边解析、缩圈进度条状态判别与拉伸画幅反归一化还原标准比例；总结页通过四边不对称黑边裁剪、`#` 与 `第` 高通轮廓双模板动态锚定、右缘两位数安全边距、内带色差短路与空队友三带检测过滤异常框；经验值页按 12 个独立纯数字区域拆分裁剪。
2. **阶段二 · 物理底噪抗色盲单通道前端**：通过边框背景色距 `1ch_bg_dist_zpad` 或主轴均方根投影 `1ch_pca_fast` 将不同色盲配色转换为亮字暗底单通道张量，并以 `min_span=40.0` 物理色差地板抑制微弱暗纹放大。
3. **阶段三 · 纯 4D `ConvCTCv2` 双头网络**：部署期将多分支重参数化卷积代数合并为单层标准卷积，在保持 `0.3001 MiB` 体积与单核毫秒级耗时的同时，并行输出 16 类 CTC 字符序列与 `GlobalMaxPool` 宽度不变的 `valid_logit` 合法性评分。
4. **阶段四 · 字段语法 DFA 与时序解算引擎**：按字段类别施加字符白名单、最弱字符跨度置信度与正规语法校验，未通过门限的输入统一返回空值；局内实时流由 `stream/` 模块执行 `0.05 ms` 像素跳帧、双水位单调防抖与交火 DPS 分段，赛后复盘流由 `-1 s/s` RANSAC 锁相器与指南针一维相位互相关完成抗遮挡时序重建。

---

## v2.2 实测总览

评测基准由零泄漏五域正样本测试集 **1,136 张原图 / 7,882 条标签**、独立双位数色盲压测集 **360 条**、真实非数字负样本审计集 **1,414 条** 与合成退化集 **400 条** 组成；其中五域正样本包含历史三域 **7,171 条**、新增局内缩圈倒计时 **364 条** 与顶部指南针方位角 **347 条**。全部单核 CPU 延迟均在 Intel i7-13650HX 单线程 `threads=1` 条件下实测。

### 1. 双子权重与历代模型核心指标对比

| 模型版本 | ONNX 体积 | 历史三域 7,171 | 新增缩圈 364 | 新增指南针 347 | 双位数色盲 360 | 真实非数字 1,414 拒识 | 总结页 17 格 ORT / cv2 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`ConvCTCv2 bg_dist v2.2`** 默认主推 | **0.3001 MiB** | **99.874%** · 7,162/7,171 | **100.00%** | **99.71%** | **100.00%** | **98.02%** · 1,386/1,414 | **9.95 / 13.65 ms** |
| **`ConvCTCv2 pca_fast v2.2`** 色盲切换 | **0.3001 MiB** | **99.861%** · 7,161/7,171 | **100.00%** | **99.71%** | **100.00%** | **97.17%** · 1,374/1,414 | 12.60 / 16.37 ms |
| `ConvCTCv2 bg_dist v2.1` 历史 | 0.3001 MiB | 99.847% · 7,160/7,171 | — | — | 100.00% | 96.04% · 1,358/1,414 | 9.63 / 13.21 ms |
| `ConvCTCv2 pca_fast v2.1` 历史 | 0.3001 MiB | 99.861% · 7,161/7,171 | — | — | 100.00% | 99.43% · 1,406/1,414 | 12.61 / 15.38 ms |
| `ConvCTCv2 bg_dist v2.0` 历史 | 0.3001 MiB | 99.888% · 7,163/7,171 | — | — | 99.72% | — | 9.87 / 12.80 ms |
| `ConvCTC-1ch bg_dist v1.1` 仅 HUD | 0.2921 MiB | — | — | — | 100.00% | — | — |
| `CRNN-2ch v1` 仅 HUD | 0.9422 MiB | — | — | — | 98.33% | — | — |

### 2. 五域 7,882 条正样本与色盲评测分项明细

默认权重 `bg_dist v2.2` 校准门限为 `min_conf=0.85`、`min_valid_prob=0.60`；色盲自动切换权重 `pca_fast v2.2` 校准门限为 `min_conf=0.70`、`min_valid_prob=0.30`：

| 评测分项 | 测试样本数 | `bg_dist v2.2` 准确率 | `bg_dist v2.2` 门控精确率 / 覆盖率 | `pca_fast v2.2` 准确率 | `pca_fast v2.2` 门控精确率 / 覆盖率 |
|---|---:|---:|---:|---:|---:|
| 局内右上角 HUD `W=96` | 1,087 | **1,083 / 1,087 · 99.63%** | 99.82% / 99.45% | **1,083 / 1,087 · 99.63%** | 99.82% / 99.72% |
| 赛后总结页 17 格 `W=128` | 5,862 | **5,857 / 5,862 · 99.91%** | **100.00% / 99.74%** | 5,856 / 5,862 · 99.90% | 99.98% / 99.74% |
| 排位经验值页 12 格 `W=128` | 222 | **222 / 222 · 100.00%** | **100.00% / 100.00%** | **222 / 222 · 100.00%** | **100.00% / 100.00%** |
| 局内缩圈倒计时 `ring_clock` `W=128` | 364 | **364 / 364 · 100.00%** | **100.00% / 99.45%** | **364 / 364 · 100.00%** | **100.00% / 100.00%** |
| 顶部指南针方位角 `compass` `W=128` | 347 | **346 / 347 · 99.71%** | 99.71% / 99.71% | **346 / 347 · 99.71%** | 99.71% / **100.00%** |
| **五域正样本合计** | **7,882** | **7,872 / 7,882 · 99.87%** | — | **7,871 / 7,882 · 99.86%** | — |
| 独立双位数色盲压测 `stress_2digit` | 360 | **360 / 360 · 100.00%** | **100.00% / 100.00%** | **360 / 360 · 100.00%** | **100.00% / 100.00%** |
| 9 种色盲变换总精确率 / 等亮度色盲 | 9 × 1,087 | 97.38% / 92.89% | — | **97.49% / 93.22%** | — |

### 3. 真实非数字 1,414 条与合成退化集纯模型拒识明细

下表为未启用 `preprocess/summary_gate.py` 前置几何拦截时，直接将非数字或退化裁片输入单模型测得的纯模型拒识率：

| 非数字与异常测试分项 | 样本数 | `bg_dist v2.2` 纯模型拒识 | `pca_fast v2.2` 纯模型拒识 | 前置门控协同机制 |
|---|---:|---:|---:|---|
| 卡片纯文字标签 `pure_label_card` | 357 | **357 / 357 · 100.00%** | **357 / 357 · 100.00%** | 固定紧缩数字框与语法 DFA 隔离 |
| 随机非数字背景 `random_non_digit_bg` | 312 | 311 / 312 · 99.68% | **312 / 312 · 100.00%** | `has_foreground_signal` 低色差短路 |
| 冠军纯金暗水印 `champ_gold_empty` | 193 | 192 / 193 · 99.48% | **193 / 193 · 100.00%** | `SummaryTopAnchor` 色差门槛与 `min_span=40` 过滤 |
| 顶栏纯文字标签 `pure_label_banner` | 305 | 301 / 305 · 98.69% | **304 / 305 · 99.67%** | 未命中 `#` 或 `第` 前缀直接跳过顶栏推理 |
| 滑入边缘截断 `slide_in_clipped` | 247 | **225 / 247 · 91.09%** | 208 / 247 · 84.21% | `SummaryTopAnchor` 右缘禁区与静帧门控前置拦截 |
| **真实非数字测试集总计** | **1,414** | **1,386 / 1,414 · 98.02%** | **1,374 / 1,414 · 97.17%** | **线上叠加 `summary_gate` 前置几何与色差过滤** |
| 合成空白与强反光 `empty_glare` | 200 | **199 / 200 · 99.50%** | 196 / 200 · 98.00% | CTC 全空输出与 `valid_logit` 联合拦截 |
| 合成裁切渐隐 `clipped_fade` | 200 | **198 / 200 · 99.00%** | 191 / 200 · 95.50% | `GlobalMaxPool` 合法性头与跨度置信度拦截 |

双权重在 `cv2.dnn` 与 `onnxruntime` 动态宽度 `W=96` 及 `W=128` 下的输出最大绝对误差分别为 `bg_dist <= 2.48e-5` 与 `pca_fast <= 1.72e-5`。完整机器可读指标见 [docs/reports/model_v22_replay_15ch_metrics.json](docs/reports/model_v22_replay_15ch_metrics.json)。

<details>
<summary>查看 v2.1 三域 36 格基线实测总览图</summary>

下图记录 `v2.1-hardened-15ch` 阶段在三域 7,171 正样本与 1,414 真实负样本上的基线分布，`v2.2-replay-15ch` 最新五域 7,882 样本实测数据以上方表格为准。

![EVO-CRNN v2.1 三界面基线实测总览](docs/images/v2_unified_benchmark_overview.png)

</details>

---

## 预训练权重下载

模型权重由 `.gitignore` 排除，统一通过 **[GitHub Releases](https://github.com/Evo-Apex/EVO-CRNN/releases)** 随同名 `.onnx.meta.json` 发布。`v2.2` 完整保留 `.onnx.meta.json` 既有 13 项热插拔契约字段，推理器启动时自动读取 `input_mode`、`preprocess_version`、`norm_min_span`、`charset`、`dynamic_width` 与 `calibrated_thresholds`，支持直接替换升级。

| Release 权重文件 | 体积与单核单格耗时 | 定位与适用场景 |
|---|---|---|
| [`conv_ctc_v2_15ch_bg_dist_zpad.onnx`](https://github.com/Evo-Apex/EVO-CRNN/releases/tag/v2.2-replay-15ch) | `0.3001 MiB` · **0.57 ms ORT / 0.68 ms cv2** | **v2.2 默认主推**：五域 38 格统一、总结页门控精度 100.00%、真负样本拒识 98.02% |
| [`conv_ctc_v2_15ch_pca_fast.onnx`](https://github.com/Evo-Apex/EVO-CRNN/releases/tag/v2.2-replay-15ch) | `0.3001 MiB` · **0.66 ms ORT / 0.83 ms cv2** | **v2.2 色盲模式自动切换**：9 种色盲总精确率 97.49%、等亮度色盲 93.22%、新增两域覆盖率 100.00% |
| [`v2.1-hardened-15ch` 双权重](https://github.com/Evo-Apex/EVO-CRNN/releases/tag/v2.1-hardened-15ch) | `0.3001 MiB` · 0.53 ms ORT / 0.64 ms cv2 | 历史兼容：`preprocess_version=2` 三界面 36 格加固权重 |
| [`v2.0-unified-15ch` 双权重](https://github.com/Evo-Apex/EVO-CRNN/releases/tag/v2.0-unified-15ch) | `0.3001 MiB` · 0.51 ms ORT / 0.61 ms cv2 | 历史兼容：`preprocess_version=1` 初代三界面 15 字符权重 |
| [`v1.1-conv-1ch` 双权重](https://github.com/Evo-Apex/EVO-CRNN/releases/tag/v1.1-conv-1ch) | `0.2921 MiB` · 3.72 ms / 整组 HUD | 历史兼容：局内 HUD 专用 13 字符权重 |

<details>
<summary>查看 v2.2 / v2.1 / v2.0 / v1.1 发布权重 SHA-256 校验码</summary>

```text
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

## 多界面预处理与赛后复盘解算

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

### 3. 局内赛后复盘裁剪、时序解算与小地图里程计基线

`v2.2` 新增 [preprocess/inmatch_cropper.py](preprocess/inmatch_cropper.py)、[preprocess/compass_reader.py](preprocess/compass_reader.py) 与 [preprocess/assets/minimap_layout.json](preprocess/assets/minimap_layout.json)，全部基于纯 NumPy 与 OpenCV 实现：

- **小地图在场门控与拉伸反归一化**：`has_minimap_frame` 检测左上角小地图上下白边与右缘中段刻度，单帧耗时约 `0.1 ms`，过滤跳伞过渡、切桌面与非大逃杀画面，在 22 帧回归集上零误放；`unsqueeze_crop_to_base_aspect` 将 `4:3` 拉伸等非等比画幅的时钟与小地图裁片按 `sx / sy` 还原为 `1:1` 基准字形与正方形几何。
- **缩圈倒计时双态路由与 `-1 s/s` RANSAC 锁相**：`detect_ring_closing_bar` 综合全宽亮框连续性与左对齐暖色填充条检测缩圈进度条，自动在等待态前导零 `ring_clock_wait` 如 `00:46` 与缩圈态 `ring_clock_close` 如 `1:28` 之间切换裁剪框；赛后 `solve_ring_clock_timeline` 利用同一计时轮次内剩余秒数斜率恒为 `-1 s/s` 的物理约束执行一维零点共识拟合，剔除单帧误读并回填短时天空过曝空档，共识不足或超出有效锚点边界时返回空值。
- **顶部指南针读取、一维相位桥接与旋转模式判别**：`read_compass_heading_frame` 读取顶部中心 `0` 至 `359` 度整数方位角；`bridge_compass_sequence` 对指南针刻度条做 256 点一维水平梯度相位互相关，单步耗时约 `0.15 ms`，由相邻有效读数在线自标定每度像素数 `px_per_deg` 适配不同 FOV，仅对首尾闭合误差受控且不超过 `3.0s` 的亮天空短空档执行双向桥接；`detect_minimap_rotation_mode` 对比环形掩码地形梯度在直接帧差与按方位角反旋后的帧差比值，自动区分固定北向与随视角旋转小地图。
- **P2 赛后连续轨迹调研与里程计实测基线**：[preprocess/assets/minimap_layout.json](preprocess/assets/minimap_layout.json) 已在 `16:9`、`16:10`、`16:11`、`21:9`、`5:4`、`4:3` 黑边、`4:3` 拉伸共 7 种画幅上完成坐标验证，预测框与实测框边缘中位偏差在 `±1` 至 `3 px` 以内。[docs/reports/p2_minimap_trajectory_rfc.md](docs/reports/p2_minimap_trajectory_rfc.md) 在 159 对实机 `2 Hz` 连续帧与 400 对已知亚像素位移压测上对比了两种零模型帧间视觉里程计：`96×96` 环形掩码梯度场 2D FFT 相位相关单核中位耗时 `0.48 ms`，实拍锁定率 `100.0%`，半幅毒圈线性混色下锁定率仍为 `100.0%`；稀疏 LK 光流加双向校验加纯平移 RANSAC 单核中位耗时 `0.92 ms`，锁定帧亚像素中位误差达 `0.004–0.011 px`，在局部标点与技能圆环遮挡下锁定率占优，确立了 LK 主路精测与 2D FFT 毒圈兜底的双路融合方案。

### 4. 五域 38 个纯数值字段清单

| 界面或数据域 | 推理宽度 | 字段数 | 覆盖字段与门控特性 |
|---|---:|---:|---|
| 局内右上角 HUD | `W=96` | 7 格 | `remaining_squads`、`players`、`kills`、`assists`、`participation`、`damage`、`rp_delta`；6 图标双模板定位 |
| 局内缩圈倒计时 | `W=128` | 1 格 | `ring_clock`，由 `detect_ring_closing_bar` 自动路由 `ring_clock_wait` 前导零 `MM:SS` 与 `ring_clock_close` `M:SS` 状态 |
| 局内顶部指南针 | `W=96` / `W=128` | 1 格 | `compass_heading`，`0` 至 `359` 度整数方位角，简繁英三语主方向刻度统一为英文字母 |
| 赛后总结页 | `W=128` | 17 格 | `summary_placement`、`summary_squad_kills`，以及自己与左右两队友各自的 `kda`、`damage`、`survival_time`、`revives`、`respawns`；CTC 自动忽略千位逗号 `,` 与 `#`、`第` |
| 排位经验值页 | `W=128` | 12 格 | `xp_rp_shown`、`xp_progress`、`xp_combat_total`、`xp_bonus_total`、`xp_placement_total`、`xp_kills_count`、`xp_kills_pts`、`xp_assists_count`、`xp_assists_pts`、`xp_placement_rank`、`xp_placement_pts`、`xp_entry_fee`；CTC 自动忽略 `RP` 与 `排位点数` |

> [!IMPORTANT]
> **已知职责边界说明**：
> - 段位罗马数字 `I / II / III / IV`、模式地图名称与任意 Unicode 玩家昵称不进入 15 字符数字模型，由宿主程序按独立图标或文本通道处理。
> - 缩圈倒计时在最后 10 秒内切换为带小数点的秒表格式，因 15 字符集不含小数点 `.`，单帧解码会按语法拒识，由 `solve_ring_clock_timeline` 依据前序已锁定的 `-1 s/s` 相位零点在有效边界内平滑推算。
> - 繁体中文局内右上角 HUD `剩餘小隊數` 相比简体少一字，数字相对 `player` 锚点右移约 19–25 基准像素，宿主接入繁体局内 HUD 时需按语言配置补齐偏移；经验值页新旧赛季布局切换与 P2 赛季高清同源底图采集清单详见 [docs/reports/p2_minimap_trajectory_rfc.md](docs/reports/p2_minimap_trajectory_rfc.md)。

---

## 物理底噪抗色盲单通道前端

![单通道色盲鲁棒前端对比](docs/images/single_channel_colorblind_compare.png)

训练数据集与线上推理统一调用 [model/preprocess_crop.py](model/preprocess_crop.py) 中的 `crop_bgr_to_tensor`，固定高度 `H=32` 等比缩放，仅对有效字宽执行 `uint8` 直方图 `2%–98%` 分位数归一化后再做右侧零填充，避免斜向分割线被边缘复制拉伸成伪横笔画。

- **`1ch_bg_dist_zpad` 默认前端**：采样裁片上下边框与左缘像素取中位 BGR 背景色，逐像素计算 RGB 欧氏均方根色距。该距离对三维色彩空间正交旋转保持不变，可将色盲模式下的等亮度彩字与常规亮字暗字统一转化为亮前景。物理色差底噪地板 `BG_DIST_MIN_SPAN=40.0` 在 `hi - lo < 40` 时固定按 `40.0` 缩放，抑制低对比度底纹被放大为伪白字。
- **`1ch_pca_fast` 色盲前端**：隔点降采样求解 `3×3` 色彩协方差矩阵第一特征向量，结合边框中位与中心带偏离度自动对齐极性，处理三色场景下等欧氏球面距离的互补色碰撞。通过乘 `PCA_RMS_SCALE` 保留主轴物理欧氏均方根跨度并接入同一 `40.0` 底噪地板，在 `v2.2` 评测中 9 种色盲变换总精确率达 **97.49%**、等亮度色盲达 **93.22%**。
- **`2ch_orig` 与 `2ch_aligned`**：保留 `v1` 双通道灰度加最大通道历史兼容路径。

<details>
<summary>查看 v1 双通道输入历史示意图</summary>

![v1 双通道输入示例](docs/images/two_channel_input.png)

</details>

---

## 网络结构演进与双头语法拒识

![CRNN-2ch-v1 与 ConvCTC-1ch-v1.1 结构对比](docs/images/conv_ctc_architecture.png)

仓库支持 `--arch conv_ctc_v2 | conv_ctc | crnn` 三代模型结构：

| 架构代际 | 源码模块 | 参数量 | ONNX 体积 | 字符类数 | 核心结构特征 |
|---|---|---:|---:|---:|---|
| **`ConvCTCv2`** | [model/conv_ctc_v2.py](model/conv_ctc_v2.py) | **77,441** | **0.3001 MiB** | 16 类 | 纯 4D 张量 + 非对称 `RepConv2d` 融合 + `GlobalMaxPool` 合法性头 |
| `ConvCTC` | [model/conv_ctc.py](model/conv_ctc.py) | 76,102 | 0.2921 MiB | 14 类 | 零 GRU 纯卷积 + `2×1` 垂直压缩 + 残差空洞 1D 序列卷积 |
| `CRNN` | [model/crnn.py](model/crnn.py) | 246,174 | 0.9422 MiB | 14 类 | 5 层 `Conv2d` + 双向 `BiGRU` 隐藏层 64 |

### `ConvCTCv2` 与 `decode_v2.py` 关键工程设计

1. **训练期多分支重参数化、部署期单分支推理**：四个卷积阶段采用 `RepConv2d` 并行训练 `3×3 + 1×3 + 3×1 + 1×1 + Identity` 分支，序列层采用 `RepDW1x5` 并行训练 `1×5 + 1×3 + 1×1` 空洞分支，增强拉伸画幅下斜杠 `/` 与 `1`、`7` 的方向区分度；导出 ONNX 前通过 `switch_to_deploy` 代数合并为单层标准 `Conv2d` 与偏置，不增加部署参数量与计算图节点。
2. **全图纯 4D 算子兼容 OpenCV 动态宽度**：移除全部 3D `Conv1d`、`Squeeze` 与 `Transpose` 算子，从输入 `[B, 1, 32, W]` 到双头输出 `logits [B, 16, 1, T]`、`valid_logit [B, 1, 1, 1]` 全程维持 4D 张量，单份权重在 OpenCV `cv2.dnn` 与 `onnxruntime` 上直接支持 `W=96` 与 `W=128` 动态宽度切换。
3. **右零填充宽度不变的 `GlobalMaxPool` 合法性头**：对窄幅一位或两位数字右侧零填充至 `W=128` 时，全局均值池化会被空白填充列稀释；`ConvCTCv2` 采用 `GlobalMaxPool` 配合 `97%` 梯度隔离与两层 `1×1` 瓶颈头，使同一数字在 `W=96` 与 `W=128` 下的合法性评分保持一致。
4. **字段字符掩码与正规语法 DFA 拒识**：[model/decode_v2.py](model/decode_v2.py) 按 `integer`、`players`、`rp_delta`、`kda`、`duration`、`ring_clock`、`compass_heading` 七类字段规则对非法字符施加前置负无穷掩码，计算最弱字符跨度置信度 `weakest_span_conf` 与自由路径对数概率差 `grammar_delta`。其中 `duration` 继续拦截前导零如 `00:46`，`ring_clock` 允许等待态两位前导零分钟 `00:46` 与缩圈态 `1:28` 并校验分秒均在 `0..59`，`compass_heading` 严格限制在 `0..359` 合法角度范围；任一条件未满足即标记 `rejected=True`，由调用方映射为空值。

---

## 零 PyTorch 实时流式 HUD 引擎

![零 PyTorch 实时流式 HUD 引擎与交火分段管线](docs/images/v2_stream_dps_pipeline.png)

[stream/hud_stream.py](stream/hud_stream.py) 面向 `3.33–5 Hz` 实机被动截屏流与离线 4K60 录像快速扫描提供同源确定性流式核心，内部由显式媒体时间戳 `t_sec` 驱动，不耦合系统墙钟：

1. **`InkMaskDiff` 抗半透明背景滑动门控**：对 2 倍降采样灰度裁片执行 `5×5` 均值高通滤波并施加 `22.0` 死区阈值，过滤镜头旋转时半透明 HUD 背后的地形与云层亮度变化，再经 `2×2` 局部池化取峰值检测单数字跳变。静默帧耗时约 **0.05 ms** 并直接跳过神经网络推理，在巡航态 `3.33 Hz` 与交火态 `5.0 Hz` 之间自动切换采样率。
2. **`StreamingHudPipeline` 按需脏格组批**：仅将当前帧发生像素变化的字段与处于待确认状态的字段送入 `ConvCTCv2`，局内仅单格跳变时单核推理耗时为 **0.57–0.68 ms**，每 `3.0s` 执行一次全字段心跳同步。
3. **`DamageStreamTracker` 双水位单调棘轮**：依据局内累计伤害、击杀、助攻、参与分单调不减的规则，分离已确认水位 `damage_committed` 与待确认候选，过滤遮挡引起的向下跌落毛刺，避免单帧向上误读锁死单调下界，并支持断线重连大幅追平的双帧确认。
4. **`FightSegmenter` 交火分段与离线 4K 滤镜构建**：维护 3 秒与 5 秒滑动窗口峰值 DPS，默认间隔 `6.0s` 无新增伤害自动闭合交火波次并结算有效 DPS；提供 `build_ffmpeg_roi_atlas_filter` 生成兼容 Evo 精简版静态 FFmpeg 白名单的 `fps + hwdownload + crop + scale + showinfo` 硬件解码裁剪滤镜串。

---

## 数据工程与训练评测流水线

### 1. 五域零泄漏正样本集与真实非数字审计集

[data_pipeline/v2_build_dataset.py](data_pipeline/v2_build_dataset.py)、[data_pipeline/v2_merge_split.py](data_pipeline/v2_merge_split.py) 与 [data_pipeline/v22_build_inmatch_dataset.py](data_pipeline/v22_build_inmatch_dataset.py) 按原图 SHA-256 `file_key` 与对局 `match_key` 连通分量联合聚类后按 `8:1:1` 切分，新增局内复盘样本严格锁定既有 `train / val / test` 分量归属；[data_pipeline/v2_mine_real_negatives.py](data_pipeline/v2_mine_real_negatives.py) 绑定同一连通分量挖掘五类真实非数字切片，跨 `id`、`file_key`、`match_key` 的 15 项正负样本跨集重叠检查全部为 `0`：

| 数据划分 | 源图数 | 正样本总计 | 局内 HUD | 总结页 17 格 | 经验页 12 格 | 缩圈倒计时 | 顶部指南针 | 真实非数字负样本池 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `train` | 8,927 | 62,819 | 8,569 | 46,850 | 1,968 | 2,826 | 2,606 | 10,414 |
| `val` | 1,102 | 7,682 | 1,079 | 5,661 | 252 | 351 | 339 | 1,441 |
| `test` | 1,136 | 7,882 | 1,087 | 5,862 | 222 | 364 | 347 | 1,414 |
| **合计** | **11,165** | **78,383** | **10,735** | **58,373** | **2,442** | **3,541** | **3,292** | **13,269** |

### 2. 数据构建、训练、难例挖掘、导出与评测命令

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

# 4. 训练 v2.2 ConvCTCv2 模型
.venv/bin/python -m model.train \
  --arch conv_ctc_v2 --charset v2 --input-mode 1ch_bg_dist_zpad --input-width 128 \
  --data-dir out/v22_unified --splits-dir out/v22_unified/splits \
  --real-neg-manifest out/v21_real_neg/train_real_neg.jsonl \
  --output-dir runs/v22_bgz \
  --epochs 50 --batch-size 128 --lr 0.0022 --warmup-epochs 5 --patience 16 \
  --balance-domains --neg-ratio 0.03 --valid-loss-weight 0.30 \
  --color-augment --glare-augment --ema-decay 0.997 --cache-images --device cuda

# 5. 可选：仅在训练集挖掘错题、低置信与色盲难例并隔离高置信疑似标噪，用于二阶段 Focal-CTC 微调
.venv/bin/python -m data_pipeline.v2_mine_hard \
  --onnx runs/v22_bgz/model.onnx \
  --train-manifest out/v22_unified/splits/train.jsonl \
  --colorblind-mine --output runs/v22_bgz/hard_train.jsonl

# 6. 代数合并 RepConv 并导出纯 4D 动态宽度 ONNX，自动校验 cv2.dnn 与 ORT 数值一致性
.venv/bin/python -m model.export_onnx \
  --checkpoint runs/v22_bgz/best.pt --output runs/v22_bgz/model.onnx --dynamic-width

# 7. 运行五域全维评测套件：五域精度、色盲压测、1,414 真负样本分项拒识与双后端单核延迟
.venv/bin/python -m data_pipeline.v2_eval_suite \
  --checkpoint runs/v22_bgz/best.pt --onnx runs/v22_bgz/model.onnx \
  --splits-dir out/v22_unified/splits \
  --val-real-neg out/v21_real_neg/val_real_neg.jsonl \
  --test-real-neg out/v21_real_neg/test_real_neg.jsonl \
  --output docs/reports/model_v22_replay_15ch_metrics.json
```

---

## 零 PyTorch 单核部署推理

> [!TIP]
> 生产环境仅需 `pip install opencv-python numpy` 即可通过 `--backend cv2` 完成全部多界面裁剪、门控、推理与赛后时序解算；若环境已安装 `onnxruntime>=1.22`，设为 `--backend auto` 或 `--backend ort` 可进一步降低单次推理耗时。

### 1. 命令行单图推理与基准测速

```bash
# 纯 OpenCV cv2.dnn 单线程推理与 300 轮端到端测速
OMP_NUM_THREADS=1 python3 -m model.infer_onnx \
  --image path/to/hud.png \
  --model path/to/conv_ctc_v2_15ch_bg_dist_zpad.onnx \
  --backend cv2 --threads 1 --fast-match --benchmark 300
```

### 2. Python 集成总结页门控与局内赛后复盘时序读取

```python
import cv2
from model.infer_onnx import OnnxHudInferencer
from preprocess.compass_reader import bridge_compass_sequence, read_compass_heading_frame
from preprocess.inmatch_cropper import RingClockSample, crop_inmatch_regions, has_minimap_frame, solve_ring_clock_timeline
from preprocess.summary_gate import crop_summary_gated

engine = OnnxHudInferencer("conv_ctc_v2_15ch_bg_dist_zpad.onnx", threads=1, backend="cv2")

# 赛后总结页前置门控与 17 格批量读取
summary_img = cv2.imread("summary.png", cv2.IMREAD_COLOR)
crops_map, skipped_reasons = crop_summary_gated(summary_img, aspect="auto", bars="auto")
field_names = list(crops_map.keys())
decoded = engine.infer_crops_v2([crops_map[k] for k in field_names], fields=field_names, width=128)
summary_values = {name: (None if item.rejected else item.text) for name, item in zip(field_names, decoded)}

# 局内复盘序列读取缩圈倒计时与顶部指南针方位角
clock_samples, compass_raw, compass_strips, timestamps = [], [], [], []
for t_sec, frame in [(0.0, cv2.imread("inmatch_0.png")), (0.5, cv2.imread("inmatch_1.png"))]:
    present, _ = has_minimap_frame(frame, aspect="auto", bars="auto")
    if not present:
        continue
    regions = crop_inmatch_regions(frame, aspect="auto", bars="auto")
    clk_dec = engine.infer_crops_v2([regions.ring_clock], fields=["ring_clock"], width=128)[0]
    clock_samples.append(
        RingClockSample(
            t=t_sec,
            raw_text=None if clk_dec.rejected else clk_dec.text,
            ring_closing=regions.ring_closing,
            confidence=clk_dec.confidence,
        )
    )
    compass_raw.append(read_compass_heading_frame(frame, engine, aspect="auto", bars=regions.bars))
    compass_strips.append(regions.compass_strip)
    timestamps.append(t_sec)

solved_clocks = solve_ring_clock_timeline(clock_samples)
bridged_headings, px_per_deg = bridge_compass_sequence(compass_raw, compass_strips, timestamps)
```

### 3. 单核单线程端到端延迟明细

测试平台为 Intel i7-13650HX，固定 `threads=1`，耗时包含色盲前端张量化、网络前向、合法性头与字段语法 DFA 解码全流程：

| 推理场景与批次尺寸 | `bg_dist v2.2` ORT | `bg_dist v2.2` cv2.dnn | `pca_fast v2.2` ORT | `pca_fast v2.2` cv2.dnn |
|---|---:|---:|---:|---:|
| 局内单格变化或指南针 `1×96` | **0.57 ms** | **0.68 ms** | 0.66 ms | 0.83 ms |
| 局内右上角 HUD 整组 7 格 `7×96` | **3.27 ms** | **4.26 ms** | 3.83 ms | 5.45 ms |
| 排位经验值页 12 格 `12×128` | **7.46 ms** | **9.89 ms** | 9.34 ms | 11.50 ms |
| 赛后总结页 17 格 `17×128` | **9.95 ms** | **13.65 ms** | 12.60 ms | 16.37 ms |

---

## 目录结构与单元测试

```text
preprocess/          # HUD 6 锚点匹配、四边不对称黑边检测、总结页门控 summary_gate、局内复盘裁剪与指南针相位桥接
preprocess/assets/   # hud_layout.json、minimap_layout.json、12 张 HUD 梯度模板与 2 张总结页前缀模板
model/               # ConvCTCv2 / ConvCTC / CRNN、物理底噪色盲前端、七类字段语法 DFA 解码与双后端推理器
stream/              # 零 PyTorch 流式引擎：InkMaskDiff 门控、双水位单调棘轮、FightSegmenter 交火分段
data_pipeline/       # 离线双模型造标、五域连通分量零泄漏划分、真实负样本挖掘、难例回炉与全维评测套件
tests/               # 覆盖预处理、色盲前端、总结页门控、局内缩圈与指南针复盘、双后端一致性及流式防抖的 41 项单元测试
docs/images/         # 四阶段工程架构、基线实测总览、色盲前端、网络演进与流式管线配图
docs/reports/        # v1 / v1.1 / v2.0 / v2.1 / v2.2 机器可读评测 JSON 与 P2 小地图连续轨迹调研报告
CHANGELOG.md         # 完整版本演进脉络、实测指标对比与贡献者分工记录
```

运行全量 41 项单元测试：

```bash
python3 -m unittest discover -s tests -v
```

---

## 版本演进与致谢

完整版本记录与历代指标对比见 **[CHANGELOG.md](CHANGELOG.md)**。

- **@Jas0nG**：发起 EVO-CRNN 项目并构建 `v1` 固定图标梯度锚点预处理、双通道 CRNN 与离线双模型造标基准；在 `v2.1` 定位冠军金条暗水印归一化显影根因，提出顶栏 `#` 模板动态锚定方案与前置门控保持微模型数字专精的架构原则；在 `v2.2` 建议对比光流加 RANSAC 小地图帧间追踪，并提醒控制局内小文件落盘开销。
- **@AugustHuangMX**：Evo 主仓 Owner，构建 Evo 整体识别架构与合规脱敏素材池体系。
- **@Relogys**：打通脱敏素材池同步通道并参与素材池建设，负责 `v1.1`、`v2.0`、`v2.1`、`v2.2` 五域 78,383 标签与真实负样本数据工程、物理底噪抗色盲前端、纯 4D `ConvCTCv2` 零依赖推理、总结页门控、局内缩圈与指南针赛后复盘管线、P2 小地图几何里程计预研及 `stream/` 实时流式引擎落地。
- **@jackliu1111**：指出总结页千位逗号与斜杠跨界面字符集边界，以 300 份全分辨率真实端到端总结页测试集定位冠军暗水印、滑入半路纯文字标签与不对称黑边三类边角问题；在 `v2.2` 指出局内 Ping 标点对小地图光流的局部遮挡边界，推动补充遮挡与毒圈叠加压测。
- **@weeplies**：提供 Apex 游戏字形参考资源，协助字形结构分析与多界面扩展评估。
- **Evo Tracker 社区贡献者**：感谢所有匿名向脱敏素材池贡献多比例、多语言与色盲配色游戏截图的玩家。
