# EVO-CRNN

面向 **Apex Legends** 的超轻量本地多界面数字识别与实时流式 HUD 引擎。

- **单模型统一三界面**：`v2.1` 以 **77,441 参数**、**0.300 MiB** 的纯 4D `ConvCTCv2` 网络与 **15 字符集 `0123456789+-?:/`**，单权重同时覆盖局内 HUD 7 格、赛后总结页自己与两名队友 17 格、排位经验值页 12 格。在 7,171 条零泄漏测试集上总体准确率达 **99.85%–99.86%**，360 条双位数色盲压测双权重均达 **100.00%**。
- **确定性预处理拦脏框与微模型高纯度专精**：前置几何与物理门控直接拦截不对称黑边、冠军金条暗水印、未滑稳纯文字标签、滑入右缘截断与空队友卡；前端叠加 `norm_min_span=40.0` 物理色差底噪地板与 `pca_fast` 物理均方根尺度，在 1,414 条真实非数字测试集上纯模型拒识率最高达 **99.43%**。
- **纯 OpenCV 零额外推理依赖**：全图重构为纯 4D 卷积与池化算子，部署无需 PyTorch，亦可完全脱离 `onnxruntime` 直接在 `cv2.dnn` 单线程运行。单核 CPU 处理局内单格变化仅 **0.64 ms**、整页总结页 17 格仅 **13.21 ms**；`onnxruntime` 单线程下分别为 **0.53 ms** 与 **9.63 ms**。

快速导航：[系统架构](#端到端系统架构) · [v2.1 实测总览](#v21-实测总览) · [权重下载](#预训练权重下载) · [三界面预处理与确定性门控](#三界面预处理与总结页确定性门控) · [抗色盲前端](#物理底噪抗色盲单通道前端) · [网络演进与语法拒识](#网络结构演进与双头语法拒识) · [实时流式引擎](#零-pytorch-实时流式-hud-引擎) · [训练与评测](#数据工程与训练评测流水线) · [部署推理](#零-pytorch-单核部署推理) · [版本记录与致谢](CHANGELOG.md)

---

## 端到端系统架构

![EVO-CRNN v2.1 端到端工程架构](docs/images/v21_full_architecture_pipeline.png)

77K 参数微模型的表示容量有限。若将大量非数字文本与复杂背景强行塞入训练集让网络硬扛，汉字与拉丁字母笔画会挤压数字分类边界。`v2.1` 采用分层协同设计，将非数字干扰消解在模型之前：

1. **阶段一 · 三界面裁剪与确定性门控**：局内 HUD 通过 6 个固定图标梯度锚点精确定位；总结页通过四边独立不对称黑边裁剪、`#` 与 `第` 高通轮廓双模板动态锚定、右缘两位数安全边距、内带物理色差短路与空队友三带检测，前置挡掉 95% 以上空栏与滑入半路脏框；经验值页按 12 个独立纯数字区拆分裁剪。
2. **阶段二 · 物理底噪抗色盲单通道前端**：通过边框背景色距 `1ch_bg_dist_zpad` 或主轴物理均方根投影 `1ch_pca_fast` 将任意色盲配色统一转换为亮字暗底单通道张量，并以 `min_span=40.0` 物理色差地板锁死微弱暗水印显影。
3. **阶段三 · 纯 4D `ConvCTCv2` 双头网络**：部署期将多分支重参数化卷积代数折叠为单层标准卷积，在保持 `0.300 MiB` 体积与单核毫秒级延迟的同时，并行输出 16 类 CTC 字符序列与 `GlobalMaxPool` 宽度不变的 `valid_logit` 合法性评分。
4. **阶段四 · 字段语法 DFA 与实时流式引擎**：按字段施加强制字符白名单、最弱字符跨度置信度与正规语法校验，不确定输入一律输出空值；配合 `stream/` 模块实现静默帧 `0.05 ms` 像素跳帧、双水位单调防抖与交火 DPS 自动分段。

---

## v2.1 实测总览

![EVO-CRNN v2.1 统一 15 字符全界面实测总览](docs/images/v2_unified_benchmark_overview.png)

测试基准包含三界面零泄漏正样本测试集 **648 张原图 / 7,171 条标签**、独立双位数色盲压测集 **360 条**、真实非数字负样本审计集 **1,414 条**，所有延迟均在 Intel i7-13650HX 单核单线程条件下实测。

### 1. 双权重与历代模型核心指标对比

| 模型版本 | ONNX 体积 | 7,171 总精度 | 总结页 5,862 原始 / 门控 | 经验页 222 | HUD 1,087 | 双位数色盲 360 | 真实非数字 1,414 拒识 | 总结页 17 格 ORT / cv2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`ConvCTCv2 bg_dist v2.1`** 默认 | **0.300 MiB** | **99.85%** | **99.90% / 99.97%** | **100.00%** | 99.54% | **100.00%** | **96.04%** | **9.63 / 13.21 ms** |
| **`ConvCTCv2 pca_fast v2.1`** 色盲抗噪 | **0.300 MiB** | **99.86%** | **99.90% / 99.98%** | **100.00%** | **99.63%** | **100.00%** | **99.43%** | 12.61 / 15.38 ms |
| `ConvCTCv2 bg_dist v2.0` 历史 | 0.300 MiB | 99.89% | 99.93% / 99.98% | 100.00% | 99.63% | 99.72% | — | 9.87 / 12.80 ms |
| `ConvCTC-1ch bg_dist v1.1` 仅 HUD | 0.292 MiB | — | — | — | 99.72% | 100.00% | — | — |
| `CRNN-2ch v1` 仅 HUD | 0.942 MiB | — | — | — | 99.62% | 98.33% | — | — |

### 2. 真实非数字 1,414 条与合成异常集纯模型拒识明细

下表为未启用 `preprocess/summary_gate.py` 前置几何拦截时，直接将脏框喂入单模型测得的纯模型拒识表现：

| 非数字与异常测试分项 | 样本数 | `bg_dist v2.1` 纯模型拒识 | `pca_fast v2.1` 纯模型拒识 | 前置门控协同机制 |
|---|---:|---:|---:|---|
| 卡片纯文字标签 `pure_label_card` | 357 | **357 / 357 · 100.00%** | **357 / 357 · 100.00%** | 固定紧缩数字框与语法 DFA 双重隔离 |
| 随机非数字背景 `random_non_digit_bg` | 312 | **312 / 312 · 100.00%** | **312 / 312 · 100.00%** | `has_foreground_signal` 低色差短路 |
| 冠军纯金暗水印 `champ_gold_empty` | 193 | **192 / 193 · 99.48%** | **193 / 193 · 100.00%** | `SummaryTopAnchor` 色差门槛与 `min_span=40` 双杀 |
| 顶栏纯文字标签 `pure_label_banner` | 305 | **301 / 305 · 98.69%** | **305 / 305 · 100.00%** | 未命中 `#` 或 `第` 前缀直接跳过顶栏推理 |
| 滑入边缘截断 `slide_in_clipped` | 247 | 196 / 247 · 79.35% | **239 / 247 · 96.76%** | `SummaryTopAnchor` 右缘禁区与静帧门控前置拦截 |
| **真实非数字测试集总计** | **1,414** | **1,358 / 1,414 · 96.04%** | **1,406 / 1,414 · 99.43%** | **端到端叠加 `summary_gate` 后实拍翻车原图 100% 拦截** |
| 合成空白与强反光 `empty_glare` | 200 | **199 / 200 · 99.50%** | **198 / 200 · 99.00%** | CTC 全空输出与 `valid_logit` 联合拦截 |
| 合成重度裁切渐隐 `clipped_fade` | 200 | **199 / 200 · 99.50%** | **199 / 200 · 99.50%** | `GlobalMaxPool` 合法性头与跨度置信度拦截 |

> [!NOTE]
> `bg_dist v2.1` 采用 1,851 条瘦身边界负样本训练，在单格 **0.53 ms** 极速下保住 **99.85%** 正样本总精度；`pca_fast v2.1` 采用物理均方根尺度重构，在四类真实非数字场景全部实现 **100.00%** 零误放。双权重在 `cv2.dnn` 与 `onnxruntime` 动态宽度 `W=96` 及 `W=128` 下的输出最大绝对误差均不超过 `3.24e-5`。完整指标见 [docs/reports/model_v21_hardened_15ch_metrics.json](docs/reports/model_v21_hardened_15ch_metrics.json)。

---

## 预训练权重下载

模型权重由 `.gitignore` 排除，统一通过 **[GitHub Releases](https://github.com/Evo-Apex/EVO-CRNN/releases)** 随同名 `.onnx.meta.json` 发布。推理器启动时自动读取 `.meta.json` 中的 `input_mode`、`preprocess_version`、`norm_min_span`、`charset`、`dynamic_width` 与 `calibrated_thresholds`，无需手动指定前处理参数。

| Release 权重文件 | 体积与单核单格耗时 | 定位与适用场景 |
|---|---|---|
| [`conv_ctc_v2_15ch_bg_dist_zpad.onnx`](https://github.com/Evo-Apex/EVO-CRNN/releases/tag/v2.1-hardened-15ch) | `0.300 MiB` · **0.53 ms ORT / 0.64 ms cv2** | **v2.1 默认首选**：三界面统一、极低延迟、双位数色盲 100% |
| [`conv_ctc_v2_15ch_pca_fast.onnx`](https://github.com/Evo-Apex/EVO-CRNN/releases/tag/v2.1-hardened-15ch) | `0.300 MiB` · **0.64 ms ORT / 0.95 ms cv2** | **v2.1 色盲与强抗噪首选**：物理 RMS 尺度、7,171 总精度 99.86%、真负样本 99.43% 拒识 |
| [`v2.0-unified-15ch` 双权重](https://github.com/Evo-Apex/EVO-CRNN/releases/tag/v2.0-unified-15ch) | `0.300 MiB` · 0.51 ms ORT / 0.61 ms cv2 | 历史兼容：`preprocess_version=1` 初代三界面 15 字符权重 |
| [`v1.1-conv-1ch` 双权重](https://github.com/Evo-Apex/EVO-CRNN/releases/tag/v1.1-conv-1ch) | `0.292 MiB` · 3.72 ms / 整组 HUD | 历史兼容：局内 HUD 专用 13 字符权重 |

<details>
<summary>查看 v2.1 / v2.0 / v1.1 发布权重 SHA-256 校验码</summary>

```text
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

## 三界面预处理与总结页确定性门控

![HUD 预处理与锚点裁剪流程](docs/images/hud_preprocess_pipeline.png)

### 1. 全比例映射与通用不对称黑边检测

- **9 种以上画幅原生映射**：[preprocess/assets/hud_layout.json](preprocess/assets/hud_layout.json) 将输入长宽比范围扩展至 `4.0` 至 `6.8`；[preprocess/screen_cropper.py](preprocess/screen_cropper.py) 中的 `ScreenMapping` 按顶、中、底、左、右锚点还原 `16:9`、`16:10`、`4:3` 拉伸、`4:3` 黑边、`5:4`、`21:9`、`16:11`、`29:20`、`9:8` 等画幅基准坐标。
- **四边独立不对称黑边检测**：`detect_bars_universal` 独立扫描上下左右四条边缘的 98% 分位亮度与相邻差分平坦度，并校验交界处 16 个水平或垂直分段的直线亮度阶跃。既能精确裁除窗口化截去标题栏或录制画布偏移产生的不对称非标黑边，又能避免将游戏内夜景暗角误判为黑边，实测 80 张正常无黑边总结页达成 `0/80` 零误裁。

### 2. 总结页确定性门控 `preprocess/summary_gate.py`

赛后总结页右上角名次与小队总击杀存在从右向左的滑入动画，且冠军页顶栏为带极暗水印的纯金横条。`crop_summary_gated` 在毫秒内执行四级确定性过滤：

- **`SummaryTopAnchor` 双模板动态锚定**：使用 [preprocess/assets/summary_templates/](preprocess/assets/summary_templates/) 中的 `#` 与 `第` 高通轮廓模板在顶栏宽带 `1350..1910` 内匹配名次前缀，天然免疫色盲模式与红金底色变化。峰值框内原始 3D BGR 色差跨度低于 `48.0` 时直接判为无名次空栏，从源头拦截冠军金条暗水印与未滑入的纯文字标签。
- **右缘截断禁区与半路安全救援**：当前缀横坐标 `x > 1765` 时判定处于屏幕右缘截断禁区并直接拒识，彻底杜绝两位数名次 `#10` 刚露出一半被误读成 `#1`；当 `1555 < x <= 1765` 处于半路滑入区时，校验前缀右侧留足两位数安全宽度与尾列色差回落后动态裁出名次，同时强制抑制尚未滑入的 `summary_squad_kills` 防止串框误读。
- **`has_foreground_signal` 入批前物理短路**：计算裁片内带背景色距 `2%–98%` 跨度，低于 `26.0` 的空白栏在组批前直接短路跳过，不占用 `cv2.dnn` 前向算力。
- **`teammate_slot_present` 与 `TopBannerStillnessGate`**：前者检查左右队友卡核心三行色差跨度，单排或双排空槽整卡跳过；后者以 `135×30` 顶栏缩略图帧差供实机连帧分离即时中卡读取与停稳顶栏读取。

### 3. 三界面 36 个纯数值字段清单

| 界面模块 | 推理宽度 | 字段数 | 覆盖字段与 CTC 原生去噪特性 |
|---|---:|---:|---|
| 局内右上角 HUD | `W=96` | 7 格 | `remaining_squads`、`players`、`kills`、`assists`、`participation`、`damage`、`rp_delta`；6 图标双模板定位 |
| 赛后总结页 | `W=128` | 17 格 | `summary_placement`、`summary_squad_kills`，以及自己与左右两队友各自的 `kda`、`damage`、`survival_time`、`revives`、`respawns`；CTC 原生忽略千位逗号 `,` 与 `#`、`第` |
| 排位经验值页 | `W=128` | 12 格 | `xp_rp_shown`、`xp_progress`、`xp_combat_total`、`xp_bonus_total`、`xp_placement_total`、`xp_kills_count`、`xp_kills_pts`、`xp_assists_count`、`xp_assists_pts`、`xp_placement_rank`、`xp_placement_pts`、`xp_entry_fee`；CTC 原生忽略 `RP` 与 `排位点数` |

> [!IMPORTANT]
> **职责边界说明**：
> - 段位罗马数字 `I / II / III / IV`、模式地图名称与任意 Unicode 玩家昵称不进入 15 字符数字模型，由宿主程序按独立图标或文本通道处理。
> - 繁体中文局内 HUD 顶栏 `剩餘小隊數` 相比简体少一字，数字相对 `player` 锚点右移约 19–25 基准像素，宿主接入繁体局内 HUD 时需按语言配置补齐偏移；经验值页新旧赛季布局切换亦由宿主配置路由。

---

## 物理底噪抗色盲单通道前端

![单通道色盲鲁棒前端对比](docs/images/single_channel_colorblind_compare.png)

训练数据集与线上推理统一调用 [model/preprocess_crop.py](model/preprocess_crop.py) 中的 `crop_bgr_to_tensor`，严格保持高度 `H=32` 等比缩放、仅对有效字宽做 `uint8` 直方图 `2%–98%` 分位数归一化后再做右侧零填充，避免斜向分割线被复制拉伸成伪横笔画。

- **`1ch_bg_dist_zpad` 极速默认前端**：采样裁片上下边框与左缘像素取中位 BGR 背景色，逐像素计算 RGB 欧氏均方根色距。该距离对三维色彩空间任意正交旋转天然不变，可将色盲模式下的等亮度彩字与普通亮字暗字统一转化为高亮前景。`v2.1` 引入物理色差底噪地板 `BG_DIST_MIN_SPAN=40.0`，当 `hi - lo < 40` 时固定按 `40.0` 缩放，彻底阻止极暗底纹被拉伸成伪白字。
- **`1ch_pca_fast` 强抗噪色盲前端**：隔点降采样求 `3×3` 色彩协方差矩阵第一特征向量，结合边框中位与中心带偏离度自动对齐极性，专门解决三色场景下等欧氏球面距离的互补色碰撞。`v2.1` 废除旧版 `1e-6` 无下限极差归一化，改为乘 `PCA_RMS_SCALE` 保留主轴物理欧氏均方根跨度后接入同一 `40.0` 底噪地板，实测 360 条双位数色盲 **100.00%**、1,414 条真负样本纯模型拒识 **99.43%**。
- **`2ch_orig` 与 `2ch_aligned`**：完整保留 `v1` 双通道灰度加最大通道兼容路径。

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
| **`ConvCTCv2`** | [model/conv_ctc_v2.py](model/conv_ctc_v2.py) | **77,441** | **0.300 MiB** | 16 类 | 纯 4D 张量 + 非对称 `RepConv2d` 融合 + `GlobalMaxPool` 合法性头 |
| `ConvCTC` | [model/conv_ctc.py](model/conv_ctc.py) | 76,102 | 0.292 MiB | 14 类 | 零 GRU 纯卷积 + `2×1` 垂直压缩 + 残差空洞 1D 序列卷积 |
| `CRNN` | [model/crnn.py](model/crnn.py) | 246,174 | 0.942 MiB | 14 类 | 5 层 `Conv2d` + 双向 `BiGRU` 隐藏层 64 |

### `ConvCTCv2` 与 `decode_v2.py` 关键工程设计

1. **训练期多分支重参数化、部署期单分支零开销**：四个卷积阶段采用 `RepConv2d` 并行训练 `3×3 + 1×3 + 3×1 + 1×1 + Identity` 分支，序列层采用 `RepDW1x5` 并行训练 `1×5 + 1×3 + 1×1` 空洞分支，强化 `4:3` 拉伸画面下斜杠 `/` 与 `1`、`7` 的方向区分度；导出 ONNX 前通过 `switch_to_deploy` 代数合并为单层标准 `Conv2d` 与偏置，部署体积与延迟零增长。
2. **全图纯 4D 算子消除 OpenCV 动态尺寸障碍**：移除全部 3D `Conv1d`、`Squeeze` 与 `Transpose` 算子，从输入 `[B, 1, 32, W]` 到双头输出 `logits [B, 16, 1, T]`、`valid_logit [B, 1, 1, 1]` 全程维持 4D 张量，使单份权重在 OpenCV `cv2.dnn` 与 `onnxruntime` 上原生支持 `W=96` 与 `W=128` 动态宽度切换。
3. **右零填充严格不变的 `GlobalMaxPool` 合法性头**：对窄幅一位或两位数字右侧零填充至 `W=128` 时，常规全局均值池化会被大量填充列稀释；`ConvCTCv2` 采用 `GlobalMaxPool` 配合 `97%` 梯度隔离与两层 `1×1` 瓶颈头，保证同一数字在 `W=96` 与 `W=128` 下的合法性得分完全一致，同时不干扰主干 CTC 字形原型。
4. **字段字符掩码与正规语法 DFA 拒识**：[model/decode_v2.py](model/decode_v2.py) 按字段类别对非法字符施加前置负无穷掩码，计算最弱字符跨度置信度 `weakest_span_conf`、自由路径与受限路径对数概率差 `grammar_delta`，并用正规表达式拦截 `00`、`05`、`+0` 及秒数大于 `59` 的非法时间；任一条件不满足即标记 `rejected=True`，由调用方安全映射为空值。

---

## 零 PyTorch 实时流式 HUD 引擎

![零 PyTorch 实时流式 HUD 引擎与交火分段管线](docs/images/v2_stream_dps_pipeline.png)

[stream/hud_stream.py](stream/hud_stream.py) 面向 `3.33–5 Hz` 实机被动截屏流与离线 4K60 录像快速扫描提供同源确定性流式核心，内部完全由显式媒体时间戳 `t_sec` 驱动，不耦合系统墙钟：

1. **`InkMaskDiff` 抗半透明背景滑动门控**：对 2 倍降采样灰度裁片做 `5×5` 均值高通滤波并施加 `22.0` 死区阈值，过滤镜头大幅旋转时半透明 HUD 背后的地形云层亮度变化，再经 `2×2` 局部池化取峰值检测单数字跳变。静默帧耗时约 **0.05 ms** 直接跳过神经网络推理，在巡航态 `3.33 Hz` 与交火态 `5.0 Hz` 之间自动换挡。
2. **`StreamingHudPipeline` 按需脏格组批**：仅将当前帧发生像素变化的字段与处于待确认状态的字段送入 `ConvCTCv2`，局内仅伤害跳变时单格推理耗时低至 **0.53–0.64 ms**，每 `3.0s` 执行一次全字段心跳同步。
3. **`DamageStreamTracker` 双水位单调棘轮**：针对局内累计伤害、击杀、助攻、参与分单调不减的物理规律，区分已确认水位 `damage_committed` 与待确认候选，既直接丢弃名牌遮挡造成的向下跌落毛刺，又防止单帧向上误读永久锁死单调下界，并支持断线重连大幅追平双帧确认。
4. **`FightSegmenter` 交火分段与离线 4K 滤镜构建**：实时维护 3 秒与 5 秒滑动窗口峰值 DPS，默认间隔 `6.0s` 无新增伤害自动闭合交火波次并结算有效 DPS；同时提供 `build_ffmpeg_roi_atlas_filter` 生成兼容 Evo 精简版静态 FFmpeg 白名单的 `fps + hwdownload + crop + scale + showinfo` 硬件解码裁剪滤镜串。

---

## 数据工程与训练评测流水线

### 1. 三界面零泄漏数据集与真实负样本审计集

[data_pipeline/v2_build_dataset.py](data_pipeline/v2_build_dataset.py) 与 [data_pipeline/v2_merge_split.py](data_pipeline/v2_merge_split.py) 按原图 SHA-256 与对局 `match_key` 连通分量联合聚类后按 `8:1:1` 切分；[data_pipeline/v2_mine_real_negatives.py](data_pipeline/v2_mine_real_negatives.py) 严格绑定同一连通分量划分挖掘五类真实非数字切片，19 项跨集文件与对局重叠断言全部为 `0`：

| 数据划分 | 源图数 | 正样本验证标签总计 | 局内 HUD | 总结页 17 格 | 经验值页 12 格 | 真实非数字负样本池 |
|---|---:|---:|---:|---:|---:|---:|
| `train` | 5,127 | 57,387 | 8,569 | 46,850 | 1,968 | 10,414 |
| `val` | 634 | 6,992 | 1,079 | 5,661 | 252 | 1,441 |
| `test` | 648 | 7,171 | 1,087 | 5,862 | 222 | 1,414 |
| **合计** | **6,409** | **71,550** | **10,735** | **58,373** | **2,442** | **13,269** |

### 2. 完整训练、难例回炉、导出与评测命令

```bash
# 1. 构建总结页与经验值页双核验数据集，并与局内 HUD 合并执行零泄漏连通分量切分
.venv/bin/python -m data_pipeline.v2_build_dataset \
  --pool-root /path/to/desensitized_pool --out-dir out/v2_raw
.venv/bin/python -m data_pipeline.v2_merge_split \
  --hud-data-dir out/hud_ocr_crops --hud-splits-dir out/hud_ocr_crops/splits \
  --v2-dir out/v2_raw --out-dir out/v2_unified

# 2. 挖掘与正样本切分严格对齐的真实非数字负样本集
.venv/bin/python -m data_pipeline.v2_mine_real_negatives \
  --pool-root /path/to/desensitized_pool \
  --unified-splits-dir out/v2_unified/splits --out-dir out/v21_real_neg

# 3. 训练 v2.1 ConvCTCv2 模型
# 若希望 bg_dist 兼顾 0.53 ms 极速与最高正样本精度，可按边界类别抽样约 1,850 条瘦身负样本传入
.venv/bin/python -m model.train \
  --arch conv_ctc_v2 --charset v2 --input-mode 1ch_bg_dist_zpad --input-width 128 \
  --data-dir out/v2_unified --splits-dir out/v2_unified/splits \
  --real-neg-manifest out/v21_real_neg/train_real_neg.jsonl \
  --output-dir runs/v21_bgz \
  --epochs 50 --batch-size 128 --lr 0.0022 --warmup-epochs 5 --patience 16 \
  --balance-domains --neg-ratio 0.03 --valid-loss-weight 0.30 \
  --color-augment --glare-augment --ema-decay 0.997 --cache-images --device cuda

# 4. 可选：仅在训练集挖掘错题、低置信与色盲难例并隔离高置信疑似标噪，用于二阶段 Focal-CTC 精炼
.venv/bin/python -m data_pipeline.v2_mine_hard \
  --onnx runs/v21_bgz/model.onnx \
  --train-manifest out/v2_unified/splits/train.jsonl \
  --colorblind-mine --output runs/v21_bgz/hard_train.jsonl

# 5. 代数融合 RepConv 并导出纯 4D 动态宽度 ONNX，自动校验 cv2.dnn 与 ORT 数值一致性
.venv/bin/python -m model.export_onnx \
  --checkpoint runs/v21_bgz/best.pt --output runs/v21_bgz/model.onnx --dynamic-width

# 6. 运行全维评测套件：三界面精度、色盲压测、1,414 真负样本分项拒识与双后端单核延迟
.venv/bin/python -m data_pipeline.v2_eval_suite \
  --checkpoint runs/v21_bgz/best.pt --onnx runs/v21_bgz/model.onnx \
  --splits-dir out/v2_unified/splits \
  --val-real-neg out/v21_real_neg/val_real_neg.jsonl \
  --test-real-neg out/v21_real_neg/test_real_neg.jsonl \
  --output docs/reports/model_v21_hardened_15ch_metrics.json
```

---

## 零 PyTorch 单核部署推理

> [!TIP]
> 生产环境仅需 `pip install opencv-python numpy` 即可使用 `--backend cv2` 完成全部预处理、推理与流式追踪；若环境中已安装 `onnxruntime>=1.22`，设为 `--backend auto` 或 `--backend ort` 可获得更低单格耗时。

### 1. 命令行单图推理与基准测速

```bash
# 纯 OpenCV cv2.dnn 单线程推理与 300 轮端到端测速
OMP_NUM_THREADS=1 python3 -m model.infer_onnx \
  --image path/to/hud.png \
  --model path/to/conv_ctc_v2_15ch_bg_dist_zpad.onnx \
  --backend cv2 --threads 1 --fast-match --benchmark 300
```

### 2. Python 集成总结页门控与多界面批量推理

```python
import cv2
from model.infer_onnx import OnnxHudInferencer
from preprocess.summary_gate import crop_summary_gated

engine = OnnxHudInferencer("conv_ctc_v2_15ch_bg_dist_zpad.onnx", threads=1, backend="cv2")
frame = cv2.imread("summary.png", cv2.IMREAD_COLOR)

# 前置执行不对称黑边裁剪、# 与 第 动态锚定、暗水印短路与空队友槽跳过
crops_map, skipped_reasons = crop_summary_gated(frame, aspect="auto", bars="auto")
field_names = list(crops_map.keys())
decoded = engine.infer_crops_v2(
    [crops_map[k] for k in field_names],
    fields=field_names,
    width=128,
)
results = {
    name: (None if item.rejected else item.text)
    for name, item in zip(field_names, decoded)
}
```

### 3. 单核单线程端到端延迟明细

测试平台为 Intel i7-13650HX，限制 `threads=1`，耗时包含色盲前端张量化、网络前向、合法性头与字段语法 DFA 解码全流程：

| 推理场景与批次尺寸 | `bg_dist v2.1` ORT | `bg_dist v2.1` cv2.dnn | `pca_fast v2.1` ORT | `pca_fast v2.1` cv2.dnn |
|---|---:|---:|---:|---:|
| 局内 HUD 单格变化 `1×96` | **0.53 ms** | **0.64 ms** | 0.64 ms | 0.95 ms |
| 局内 HUD 整组 7 格 `7×96` | **3.08 ms** | **4.37 ms** | 3.94 ms | 5.86 ms |
| 排位经验值页 12 格 `12×128` | **7.34 ms** | **9.46 ms** | 9.31 ms | 11.13 ms |
| 赛后总结页 17 格 `17×128` | **9.63 ms** | **13.21 ms** | 12.61 ms | 15.38 ms |

---

## 目录结构与单元测试

```text
preprocess/          # HUD 6 锚点匹配、通用四边不对称黑边检测 screen_cropper 与总结页门控 summary_gate
preprocess/assets/   # hud_layout.json、12 张 HUD 梯度模板与 2 张总结页前缀模板 prefix_hash / prefix_di
model/               # ConvCTCv2 / ConvCTC / CRNN、物理底噪色盲前端、字段语法 DFA 解码与双后端推理器
stream/              # 零 PyTorch 流式引擎：InkMaskDiff 门控、双水位单调棘轮、FightSegmenter 交火分段
data_pipeline/       # 离线双模型造标、连通分量零泄漏划分、真实负样本挖掘、难例回炉与全维评测套件
tests/               # 覆盖预处理、色盲前端、总结页门控、双后端一致性与流式防抖的 35 项单元测试
docs/images/         # 端到端架构、v2.1 实测总览、色盲前端、网络演进与流式管线高清配图
docs/reports/        # v1 / v1.1 / v2.0 / v2.1 机器可读评测报告 JSON
CHANGELOG.md         # 完整版本演进脉络、实测对比与贡献者分工记录
```

运行全量 35 项单元测试：

```bash
python3 -m unittest discover -s tests -v
```

---

## 版本演进与致谢

完整版本记录与性能对比见 **[CHANGELOG.md](CHANGELOG.md)**。

- **@Jas0nG**：发起 EVO-CRNN 项目并构建 `v1` 固定图标梯度锚点预处理、双通道 CRNN 与离线双模型造标基准；在 `v2.1` 中精准诊断冠军金条暗水印归一化显影根因，提出顶栏 `#` 模板动态锚定思路，以及前置确定性门控拦脏框、保持微模型高纯度数字专精的核心架构原则。
- **@AugustHuangMX**：Evo 主仓 Owner，构建 Evo 整体识别架构与合规脱敏素材池体系。
- **@Relogys**：打通脱敏素材池同步通道并参与素材池建设，负责 `v1.1`、`v2.0`、`v2.1` 三界面 71,550 标签与真实负样本数据工程、物理底噪抗色盲前端、纯 4D `ConvCTCv2` 零依赖推理、总结页确定性门控及 `stream/` 实时流式 DPS 引擎落地。
- **@jackliu1111**：指出总结页千位逗号与斜杠跨界面字符集边界，并以 300 份全分辨率真实端到端总结页测试集暴露冠军暗水印、滑入半路纯文字标签与不对称黑边三类边角问题，直接推动 `v2.1` 专项加固。
- **@weeplies**：提供 Apex 游戏字形参考资源，协助字形结构分析与多界面扩展评估。
- **Evo Tracker 社区贡献者**：感谢所有匿名向脱敏素材池贡献多比例、多语言与色盲配色游戏截图的玩家。
