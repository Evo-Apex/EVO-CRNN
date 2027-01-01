# Changelog 与版本演进记录

本文件记录本仓库（沿用 `v1` 历史仓名 **EVO-CRNN**，自 `v1.1` 起已移除循环层，当前主力架构为纯 4D **ConvCTCv2**）从首版梯度锚点构建、单通道抗色盲轻量化、多界面纯 4D 引擎、总结页确定性门控加固、零 PyTorch 赛后全景复盘引擎落地到 `v2.3-slim` 单一通用瘦身权重与全链路提速提精的迭代记录、实测指标与协作分工。

---

## [v2.4-teammate-dart160-v2] — 2027-01-01

> **演进背景**：自 `v2.3-slim`（`62b46b7`）起，仓库在不修改 OCR 模型权重与既有 13 项 `.onnx.meta.json` 契约的前提下，补充了两套零 PyTorch 队友定位推理模块（有底图 v1 与无底图 v2）、全队 3 人护甲与三态识别、动态伤害右斜边定位以及多模式 HUD 防护，包版本升级至 `2.4.0`。

### 1. 无底图 `160×160` 队友燕尾标检测器 v2（`replay/teammate_dart160.py`、`model/teammate_dart160.py`、`tests/test_replay_teammate_dart160.py`）

- **架构与零 PyTorch 部署规格**：采用双槽置换等变网络 `S2SplitPermNet160`（`anti_saddle_init` 初始化防双槽坍缩，部署态在双精度下将 RepVGG 与共享批归一化解析折叠为纯直筒 `Conv + ReLU + AvgPool + Resize + Add`，无 `BatchNormalization / Slice / Concat`），部署参数 **17,775**；ONNX 体积 **`39,773 B`（38.84 KB）FP16w32** / **`74,125 B`（72.39 KB）FP32**。
- **推理与前端工程**：输入为旋转不变 6 通道 `160×160` 圆锥色相查询张量（`dm=0.50`、`orth_pen=0.75`、`off_scale=5.0`、`alpha_shape=0.25`、`interior_half_px=66.0`），基于纯 OpenCV SIMD 预分配线程本地工作区实现 `0.18 ms` 预处理；Python 3.14 `cv2.dnn` 实测端到端 **单核 1T `1.01 ms` / 多核 20T `0.665 ms`**；内置多画幅 `crop_minimap_160`、`min_valid_bright_frac=0.45` 暗屏拦截、`px96` 兼容坐标与原生 `160×160` 坐标双输出，以及四键默认阈值契约 `t_birth=0.44 / t_birth_2f=0.28 / t_keep=0.15 / ctr_birth_margin=0.12`。
- **4 折留出局 LOMO 实测（`a=0.30` / `0.25`）**：

| 阈值档位（`t_birth_2f / t_birth / t_keep`） | 总体 F1 | 总体精确率 P | 身份交换率 `idSw` | 备注 |
|---|---:|---:|---:|---|
| `0.24 / 0.36 / 0.12` | **69.68%** | 77.77% | 4.93% | 高召回档，`m0 F1=94.34%`、`m1 crn=100%` |
| `0.36 / 0.52 / 0.18` | **69.37%** | **84.48%** | **0.39%** | 平衡档 |
| `0.44 / 0.62 / 0.22` | 66.75% | **90.15%** | **0.00%** | 高精确档 |

- **多画幅冻结考卷与 3 局未见实录验证（零 PyTorch、无底图、无静态图标过滤）**：
  - 992 帧多画幅冻结考卷（`16:9 / 16:10 / 21:9 / 4:3 / 4K / other`，`alpha_shape=0.25`）：**`DeadOffCtr@40 = 0.00%`**、**`DeadFP@50 = 0.00%`**、`DeadFP@40 = 3.57%`、`MP@45 = 0.77%`、`ACtr@40 = 2.89%`、`XColl@45 = 0.93%`、`AliveHit@35 = 55.16%`；2,537 帧全集 **`DeadFP@50 = 0.00%`（0 / 76）**。
  - `064233`（电力区域 4:3 色盲）：`s1` 跟踪覆盖 **`92.53%`**，`t=215..270s` 左侧采集器/双箭头/弹药区零误锁，4 场景队友中位/最大响应 **`0.597 / 0.845`**。
  - `062551`（电力区域 4:3 正常青色 `176°`）：`thr=0.35` 下中心自箭头误锁较早期无约束版本下降 **57%**（`195 → 83`），`t=403s` 干净命中右下真实队友（`0.61 / 0.44`）。
  - `051605`（残月 4:3 色盲含倒地红三角）：跟踪覆盖 **`95.27% / 94.08%`**，倒地 74 帧原始检出 `72 / 71`。
- **权重 SHA-256**：
  - `824c3ce6c4c3a0e656927ab3d6482689d3448e4a772f8bf2c6f6158d55ece737` `teammate_dart160_6ch_40_fp16.onnx`（`39,773 B`）
  - `26aa6bb0100c932f0edcd37939d92acd31d891648eb02317df9f7e86520ab798` `teammate_dart160_6ch_40.onnx`（`74,125 B`）

### 2. 有底图 `96×96` 队友残差热图头 v1（`ae5a6c9`）

- 新增 `replay/teammate_heatmap.py`、`model/teammate_heatmap.py` 与 `tests/test_replay_teammate_heatmap.py`：双槽置换等变网络 `S2BlockCircUNet33`（`8,665` 参数，FP32 **`73.23 KB`** / FP16 **`43.79 KB`**），Py3.14 `cv2.dnn` 单核前向 `0.50 ms` / 端到端 `0.75 ms`。
- 4 折留出局 LOMO：高召回档 **`74.81% F1`**（`<15 m` 召回 **`89.44%`**）；平衡档 **`73.16% F1 / 81.74% P`**。同步修复 `minimap_register` 缩放棘轮与 `vitals` 低饱和色盲色标采样。
- **权重 SHA-256**：
  - `dddbe498503b7a19cf11e88cff330deb79f6d5f41f7c1bccdcbcba42f04b577f` `teammate_heatmap_5ch_48.onnx`（`74,987 B`）
  - `529d1eba37622220089df4ac8bace3d9079e834e3c6bf77689a59c49bc679e87` `teammate_heatmap_5ch_48_fp16.onnx`（`44,837 B`）

### 3. 全队 3 人护甲/三态与 M 图对齐接口（`212d3ce`、`78d531b`）

- `replay/vitals.py` 扩展全队 3 人护甲与三态输出（`mate1/2_shield`、`mate1/2_state`、`self_state`：`alive / knocked / dead`），补齐受击红闪、菜单与空槽遮挡拒识防护。
- `replay/fullmap_anchor.py` 暴露 `FullMapAnchor.teammates_hues_deg`；`replay/atlas.py` 公开 `sample_atlas_patch_96` 与 `align_minimap_and_atlas_96` 并支持中文路径底图加载。

### 4. HUD 多模式锚点与伤害右斜边动态定位（`c5a5635`、`4caa183`、`b20ba86`、`8a3df2e`）

- 新增 `preprocess/damage_locator.py` 动态定位伤害数字右斜边并收紧垂直边框（2,009 条真实伤害条命中率 **`99.90%`**，`0` 错写）。
- 放宽普排/外卡/自定义房间右上角 HUD 锚点搜索范围并补齐零方差与空间校验护栏；`rp_delta` 强制正负号校验并裁除底边干扰，补充 `rp` 小区域色差 Sobel 兜底；支持 `5:4` 宽扁条带；现代化 `pyproject.toml`（补齐 `ruff` 与 `pyright` 配置并清理 lint 告警）。

### 5. 测试验证

- 全仓共 **92 项单元测试**：Python 3.12 全量通过，零 PyTorch Python 3.14 环境全量通过，`ruff check` 0 告警。

---

## [v2.3-slim-universal-15ch] — 2026-12-31

> **演进背景**：在不改动 13 项 `.onnx.meta.json` 热插拔元数据契约的前提下，完成两阶段全链路升级：Stage 1 打通 OCR 向量化解码、动态宽度分桶、流式跨帧对数后验 EMA，以及 `replay/` 纯视觉定位提精与残月/电力区域 R1 首圈标定；Stage 2 以 `ConvCTCv2` 瘦身通道 `[16, 32, 64, 80]` 配合纯净到退化教师帧蒸馏推出 `0.1813 MiB` 单一通用权重，取代旧版双权重并全面反超精度、拒识与单核速度。

### 1. `v2.3-slim` 单一通用瘦身权重对比 `v2.2` 双权重

| 评测维度 | `v2.2 bg_dist` | `v2.2 pca_fast` | **`v2.3-slim` 通用单权重** |
|---|---:|---:|---:|
| 模型通道与参数量 | `[24,48,80,96]` · 77,441 | `[24,48,80,96]` · 77,441 | **`[16,32,64,80]` · 46,225** |
| 部署体积（ONNX） | 0.3001 MiB（双权重共 0.600 MiB） | 0.3001 MiB | **0.1813 MiB（190,094 B，总体积缩 3.3×）** |
| 五域 7,882 正样本总准确率 | 99.873% · 7,872/7,882 | 99.860% · 7,871/7,882 | **99.886% · 7,873/7,882**（`auto` 相同） |
| 五域门控放行精确率（`auto`） | — | — | **99.975% · 7,853/7,855（仅漏 2 错）** |
| 局内 HUD `W=96` 1,087 准确率 / 门控 | 99.63% / 99.82% | 99.63% / 99.82% | 99.54% / **99.91%**（1,077 仅漏 1 错） |
| 总结页 17 格 5,862 准确率 / 门控 | 99.91% / 100.00% | 99.90% / 99.98% | **99.93%** / **99.98%（覆盖 99.86%）** |
| 排位经验值页 222 / 缩圈倒计时 364 | 100.00% / 100.00% | 100.00% / 100.00% | **100.00% / 100.00%** |
| 顶部指南针方位角 347 准确率 | 99.71% | 99.71% | **100.00% · 347/347** |
| 双位数色盲压测 360 准确率 | 100.00% | 100.00% | **100.00% · 360/360** |
| 真实非数字 1,414 拒识率 | 98.02% · 1,386/1,414 | 97.17% · 1,374/1,414 | **98.59%（固定） / 98.73%（`auto` 1,396）** |
| 合成 `empty_glare` 200 拒识 | 99.50% | 98.00% | **100.00% · 200/200** |
| 单核流式单格 `B1 W48` / `W64` ORT / cv2 | — | — | **0.252 / 0.306 ms** · **0.283 / 0.322 ms** |
| 单核单格 `B1 W96` ORT / cv2 | 0.57 / 0.68 ms | 0.66 / 0.83 ms | **0.331 / 0.543 ms** |
| 单核 HUD 7 格 `B7 W96` ORT / cv2 | 3.27 / 4.26 ms | 3.83 / 5.45 ms | **2.461 / 2.810 ms** |
| 单核经验页 12 格 `B12 W128` ORT / cv2 | 7.46 / 9.89 ms | 9.34 / 11.50 ms | **5.110 / 5.997 ms** |
| 单核总结页 17 格 `B17 W128` ORT / cv2 | 9.95 / 13.65 ms | 12.60 / 16.37 ms | **6.221 / 8.067 ms** |

完整机器可读评测见 [docs/reports/model_v23_slim_universal_15ch_metrics.json](docs/reports/model_v23_slim_universal_15ch_metrics.json)。SHA-256：`6ca83c8e78c2b5ebb0fbbb667a30d2572da7b95ed223807c173de91296cddd6a`；双端最大误差 `cv2.dnn vs ORT <= 2.48e-5`（`PT vs ORT = 1.72e-5`）；校准门限 `min_conf=0.80`、`min_valid_prob=0.60`。

### 2. 新增与改进

- **Stage 2 · `v2.3-slim` 瘦身蒸馏与单一通用权重**：实现于 [model/train.py](model/train.py)、[model/dataset.py](model/dataset.py) 与 [model/augment.py](model/augment.py)
  - 采用 AVX2 16 通道对齐瘦身配置 `[16, 32, 64, 80]`（`46,225` 参数、`0.1813 MiB`），100% 兼容现有 13 项 `.onnx.meta.json` 热插拔契约。
  - 引入防过拟合复合训练配方：冻结 `v2.2` 教师在共享亚像素平移对齐的纯净视图上产出帧级软目标（`T=2.0, w=0.30`）蒸馏学生色盲/等亮度/眩光退化视图，叠加温和 EnCTC 熵正则（`0.003`）、按真实字墨跨度定位的横向半截劈字负样本、零泄漏训练集 `slide_in_clipped` 重平衡、EMA（`0.997`）与末 12 轮 SWA 加 BN 重估。
  - 1,414 真实非数字分项中 `champ_gold_empty`（193/193）、`pure_label_card`（357/357）、`random_non_digit_bg`（312/312）均达 `100.00%`，`pure_label_banner` 达 `99.34%`（303/305），`slide_in_clipped` 达 `92.71%`（229/247）；9 种色盲变换总精确率 `97.32%` / 等亮度 `92.82%`（剔除旧合成器擦白的约 7% 红底黑字样本后，真实可读等亮度色盲样本精度超 `99.5%`）。
- **Stage 1A · OCR 向量化解码、动态宽分桶与流式引擎加速**：实现于 [model/decode_v2.py](model/decode_v2.py)、[model/infer_onnx.py](model/infer_onnx.py) 与 [stream/hud_stream.py](stream/hud_stream.py)
  - `model/decode_v2.py` 实现向量化 `decode_batch_v2` 并通过代数消元省去无约束 LSE 计算，`B17 W128` 解码由 `0.928 ms` 压至 **0.198 ms（提速 4.70×）**，与原实现最大差 `0.0000`。
  - `model/infer_onnx.py` 新增 `select_width_bucket` 与 `width="auto"` 动态宽度分桶（`48 / 64 / 96 / 128`）以及 `infer_crops_v2_raw` 原始对数输出接口。
  - `stream/hud_stream.py` 升级为脏字段按宽分桶推理、轮询错峰心跳（每次最多刷新 2 个静默字段）与置信门控跨帧 CTC 对数后验 EMA（`alpha=0.60`，字墨突变瞬间清零零拖影）。
- **Stage 1B · `replay/` 定位提精提速与 5/6 图精确 R1 首圈标定**：实现于 [replay/minimap_register.py](replay/minimap_register.py)、[replay/minimap_vo.py](replay/minimap_vo.py)、[replay/track_fusion.py](replay/track_fusion.py)、[replay/fullmap_anchor.py](replay/fullmap_anchor.py)、[replay/map_identifier.py](replay/map_identifier.py) 与 [config/map_calibration.json](config/map_calibration.json)
  - `replay/minimap_register.py` 修复局部锚点漏搜 `tiers_4k[0]`（`664` 档）缺陷并加入单调缩放护栏；新增终筛高置信/BGR/固定北锚点单通道 `gray_1024`（`pad_1k=4`）亚像素微精修；新增旋转模式全局指南针常偏角估计将局部角度搜索由 3 档减为 1 档。
  - `replay/minimap_vo.py` 引入参考帧锚定 `O(N)` 静止门控（消除慢蠕动漂移与每帧排序开销）及轻量 LK/刚体光流参数。
  - `replay/track_fusion.py` 将首尾无锚开环外推上限收紧至 `35s`，并在高地速空中跨度提高 `lost` 步权重防止飞塔位移错摊。
  - `replay/fullmap_anchor.py` 新增捍卫者小队展示页顶部黑条拦截门控；`replay/map_identifier.py` 盲图识别扩展至前 3 视野档 `tiers[:3]`。
  - **4 局真实配对实录（全程零 M 键）实测跃升**：
    - 8 秒 BGR 混合热路径流：固定北 Match 1 **`med 3.53 m / locked 3.53 m / p90 7.42 m`**；固定北 Match 2 **`med 4.15 m / locked 4.14 m / p90 11.95 m`**（较旧 `162.8 m` P90 下降 **13.6×**）；旋转 Match 1 **`locked 8.01 m / p90 48.40 m`**；旋转 Match 2 **`p90 40.86 m`**。
    - 全量 BGR 离线流：固定北 Match 1 **`med 3.57 m / p90 9.21 m`**；固定北 Match 2 **`med 4.44 m / p90 14.88 m`**；旋转 Match 1 **`med 7.17 m / locked 5.66 m / p90 33.43 m`**；旋转 Match 2 **`med 7.05 m / locked 5.86 m / p90 45.91 m`**。
  - **官方 R1 首圈半径标定**：`config/map_calibration.json` 经 4K 底图配准外缘亚像素验证（对照组风暴点实测 `30,997.4 u` vs 官方 `31,000 u`，误差 `-2.6 u`），补齐残月 `28,500 u`（`r_norm=0.331334`）与电力区域 `26,500 u`（`r_norm=0.308082`），现已覆盖 **5 / 6** 主图精确 R1（诸王峡谷待改图后补标，诚实保持 `null`）。
  - 全仓单元测试扩充至 **70 项**，在 Python 3.12 与零 PyTorch Python 3.14 均 **70 / 70 PASS**。

---

## [赛后全景复盘引擎落地与 `replay/` 模块化重构] — 2026-12-30

> **演进背景**：在保持 `v2.2-replay-15ch` 的 `0.3001 MiB` 纯 4D `ConvCTCv2` 权重（五域 38 格、15 字符集、7,882 测试集 `99.86%–99.87%`）与 `.onnx.meta.json` 全部 13 项热插拔元数据契约完全不变的前提下，完成零 PyTorch 纯视觉赛后全景复盘引擎端到端落地与顶层 `replay/` 模块化拆分。

### 核心实测基准汇总

| 评测维度 | 评测口径与样本规模 | 实测指标 |
|---|---|---|
| 固定北零 M 键轨迹定位（首版基线） | 2 局 1080p 配对实录（Steady-BGR） | Match 1 `med 4.90 m / p90 24.64 m / locked 4.63 m`；Match 2 `med 5.99 m / p90 14.92 m / locked 5.73 m`（含飞塔重连与 R5/R6 自动缩放恢复） |
| 旋转小地图零 M 键轨迹定位（首版基线） | 2 局 720p 4:3 配对实录（Steady-BGR） | Match 1 `locked 8.16 m / p90 41.08 m`；Match 2 `med 10.20 m / locked 6.99 m` |
| 全程零 M 键安全区重建 | 14 轮实录安全区 | **14 / 14 轮全中**，圆心中位误差 **5.62 m**（最大 `19.10 m`，半径误差 `0.00 m`，`0` 假圈） |
| 有 M 键缩放帧 2-DoF 安全区精修 | 全屏大地图固定半径圆心精修 | 圆心误差 **2.93 m** |
| 圈号 1–6 纯内核 6 模板 | `1,140 B` 模板 · 144 帧留出/旋转/目检 | 固定北 **56 / 56**、旋转 720p **64 / 64**、多分辨率目检 **24 / 24** 均 **100.00%**，单帧 **0.091 ms** |
| 跨图与变体盲认 | 世界尽头 4 局 + 24 局非世界尽头 | 世界尽头 6 图/12 图 **4 / 4 = 100%**；非目标 24 局（残月/电力区域/风暴点/奥林匹斯）**0 / 24 零误判**，准确择优暗夜电力区域与冬季奥林匹斯变体 |
| 血甲 1D 提取对账真值 | 16:9 两局 + 720p 4:3 色盲两局 | 16:9 HP/护甲中位误差 **0.0 / 0.0**；720p 色盲 **0.0–1.0 / 0.0–1.0**，单核 **~0.14 ms** |
| 队友阵型距离追踪 | 4 局实录 · `96×96` 即采即弃 | 相对中位误差 **9.1–21.6 m**（`<=30m` 精度 **55.3%–76.5%**），内存 **<60 KB / 局** |
| 多画幅实拍全量压测 | 12+ 真实分辨率（16:9 / 16:10 / 21:9 / 4:3 / 4K） | **9,151 / 9,151 帧 0 崩溃、0 NaN/Inf** · 血甲有效率 **97.36%** · 队友色标命中率 **94.60%** |
| 全仓单元测试 | Python 3.12 与零 PyTorch Python 3.14 | **65 / 65 PASS** |

### 新增与重构

- **顶层零 PyTorch 复盘包 `replay/` 模块化拆分（消除单体上帝模块）**：新建 [`replay/`](replay/__init__.py) 共 **13 个单职责模块**，并迁入资产 [replay/assets/minimap_layout.json](replay/assets/minimap_layout.json) 与 `1,140 B` [replay/assets/ring_phase_templates.npz](replay/assets/ring_phase_templates.npz)：
  - [replay/inmatch_hud.py](replay/inmatch_hud.py)：局内反拉伸裁片、小地图在场检测、缩圈进度条双态路由及圈号 1–6 纯内核 6 模板识别器。
  - [replay/ring_clock.py](replay/ring_clock.py)：`-1 s/s` 缩圈倒计时一维 RANSAC 锁相与最后 10 秒 `S.CC` 小数别名三层防漂移护栏。
  - [replay/compass.py](replay/compass.py)：顶部指南针读数、256 点 1D 相位桥接与刚体光流小地图旋转模式判别。
  - [replay/minimap_vo.py](replay/minimap_vo.py)：固定北稀疏 LK 加 RANSAC、旋转刚体 2D LK 与 `96×96` 环形掩码梯度 2D FFT 双路里程计。
  - [replay/atlas.py](replay/atlas.py)：官方 6 图坐标标定读取、`MapAtlasPyramid` 进程级 LRU 缓存与惰性 Sobel 梯度金字塔、缓存局部能量 256 NCC 原语。
  - [replay/minimap_register.py](replay/minimap_register.py)：`0.008 ms` 平稳帧差 `is_minimap_steady_96`、全局 256 / 局部 512 配准、飞塔与重力炮高惩罚维特比链、冬季雪地与暗夜 Sobel 梯度退避。
  - [replay/map_identifier.py](replay/map_identifier.py)：未知地图跨 6 图盲认与已知主图季节/昼夜变体择优，采用分档独立超底噪维特比链。
  - [replay/fullmap_anchor.py](replay/fullmap_anchor.py)：`<0.15 ms` 全屏 M 键检测、512 裁片、紧邻小地图自定位防色盲/队友箭头误认、固定半径 2-DoF 安全区圆心精修与缩放视口低置信门控。
  - [replay/track_fusion.py](replay/track_fusion.py)：不确定度加权双向融合 + 有界 2D 相似锚点闭合 + 显式四态 `skydive / locked / estimated / lost`。
  - [replay/safe_zone_solver.py](replay/safe_zone_solver.py)：抗闪烁轮次切分与全程零 M 键安全区弧线 + 极坐标引导线重建。
  - [replay/vitals.py](replay/vitals.py)：左下角 5 槽固定宽度护甲与血条 1D 提取、全色盲与一级白甲免疫、受击红闪拒识、队友边框色标采样与每波双向换血比。
  - [replay/teammate_spread.py](replay/teammate_spread.py)：热路径 `96×96` 队友点即采即弃（`<60 KB/局`）、旋转圆形外框贴边诚实越界标记、双坐标系运动学 Ping 与水印剥离。
  - [replay/diagnosis.py](replay/diagnosis.py)：基于实证数据的 3 秒顶栏客观死因速诊标签（`final_trade`、`low_entry_shield`、`squad_spread`、`squad_spread_oor`、`outside_safe_zone`）。
- **浓毒圈重度遮挡与宽视野复活档加固**（[replay/atlas.py](replay/atlas.py)、[replay/minimap_register.py](replay/minimap_register.py)）：`256` 全局粗搜在有效掩码不足 `70%` 时自动切换精确掩码 NCC（不足 `24%` 或极小模板不足 `160 px` 主动弃权交由梯度回退接管，消除缓存缩放系数虚高海面与边缘假峰）；补齐第 3 常规视野档及 `~1.25×` 宽视野外扩档位（覆盖电力区域、残月 `1216 px4k` 实拍复活视野），并拦截链条精化后仅剩单枚 `<0.62` 非 M 键弱锚点；实机 55% 浓毒圈短复活段由误配海边单峰转为全段 `16` 枚锚点稳定锁回真实房区。
- **跳伞屏障与越界外推截断**（[replay/track_fusion.py](replay/track_fusion.py)）：`skydive` 态统一输出 `minimap_xy=None`、`minimap_conf=0.0`，向回与向前无锚端外推遇跳伞帧或超出 `[0.01, 0.99]` 画布安全边界即刻截断置 `lost`，防止开局跳伞段被硬夹至地图零边界拉出假直线。
- **官方 6 张大逃杀主图坐标标定**：[config/map_calibration.json](config/map_calibration.json) 完整覆盖世界尽头、奥林匹斯、风暴点、残月、电力区域与诸王峡谷 6 张主图的精确世界坐标、标准安全区半径、多档小地图视野与季节/昼夜变体元数据。
- **`preprocess/` 回归纯 OCR 与零破坏向后兼容**：`preprocess/` 专注多界面 OCR 裁剪与确定性门控，5 个旧复盘路径（`preprocess/inmatch_cropper.py`、`preprocess/compass_reader.py`、`preprocess/minimap_vo.py`、`preprocess/map_register.py`、`preprocess/inmatch_micro_hud.py`）保留薄转发层，[`preprocess/__init__.py`](preprocess/__init__.py) 采用按需延迟导入消除循环依赖，100% 向下兼容。
- **模块化单元测试拆分与扩展**：单测拆分为 [tests/test_replay_fullmap.py](tests/test_replay_fullmap.py)、[tests/test_replay_register.py](tests/test_replay_register.py)、[tests/test_replay_safe_zone.py](tests/test_replay_safe_zone.py)、[tests/test_replay_micro_hud.py](tests/test_replay_micro_hud.py)、[tests/test_inmatch_replay.py](tests/test_inmatch_replay.py) 等，全仓单元测试由 41 项扩充至 **65 项**，在 Python 3.12 与零 PyTorch Python 3.14 均 `65 / 65 PASS`。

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

- **局内缩圈倒计时与顶部指南针采集及物理时序解算**：首版实现于 [preprocess/inmatch_cropper.py](preprocess/inmatch_cropper.py)、[preprocess/compass_reader.py](preprocess/compass_reader.py)（后续已模块化迁入 `replay/`，原路径保留兼容转发）与 [model/decode_v2.py](model/decode_v2.py)
  - `model/decode_v2.py` 新增 `ring_clock` 与 `compass_heading` 两类字段字符掩码及正规语法规则：`ring_clock` 兼容等待态前导零 `00:46` 与缩圈态 `1:28` 并保持既有 `duration` 对前导零的拒识不变；`compass_heading` 校验 `0` 至 `359` 度合法整数范围并保持既有 `integer` 规则不变。
  - 新增 `has_minimap_frame` `0.1 ms` 小地图白边与右缘中段刻度在场检测、`detect_ring_closing_bar` 缩圈进度条全宽亮框加左端暖色填充双特征状态检测、`unsqueeze_crop_to_base_aspect` 拉伸画幅反归一化以及 `solve_ring_clock_timeline` `-1 s/s` 斜率一维 RANSAC 锁相器，支持跨短时天空过曝空档回填秒数并在共识不足时安全输出空值。
  - 新增 `read_compass_heading_frame`、`estimate_compass_strip_shift_px` 与 `bridge_compass_sequence` 256 点一维水平梯度相位互相关桥接器，单步耗时约 `0.15 ms`，由相邻有效读数在线自标定 `px_per_deg` 适配不同 FOV，并新增 `detect_minimap_rotation_mode` 环形掩码梯度比值法判别小地图固定北向或随视角旋转模式。
- **五域 78,383 标签零泄漏数据集与双子权重重训验收**：实现于 [data_pipeline/v22_build_inmatch_dataset.py](data_pipeline/v22_build_inmatch_dataset.py) 与 [data_pipeline/v2_eval_suite.py](data_pipeline/v2_eval_suite.py)
  - 锁定既有 `v2.1` 正负样本的 `file_key` 与 `match_key` 连通分量归属，构建并双模型交叉核验 `ring_clock` 3,541 条与 `compass` 3,292 条多画幅样本，合并为五域零泄漏数据集 `train 62,819 / val 7,682 / test 7,882`，与 `1,414` 真实非数字测试集跨 `id / file_key / match_key` 的 15 项重叠断言全部为 `0`。
  - 默认权重 `conv_ctc_v2_15ch_bg_dist_zpad.onnx` 校准门限为 `min_conf=0.85`、`min_valid_prob=0.60`，历史三域 7,171 格升至 `99.874%`、总结页门控精确率达 `100.00%`、真实负样本拒识率升至 `98.02%`；色盲切换权重 `conv_ctc_v2_15ch_pca_fast.onnx` 校准门限为 `min_conf=0.70`、`min_valid_prob=0.30`，新增两域准确率与门控覆盖率均达 `99.71%–100.00%`，金冠空栏、纯字卡与非数字背景三类拒识率均为 `100.00%`。完整指标见 [docs/reports/model_v22_replay_15ch_metrics.json](docs/reports/model_v22_replay_15ch_metrics.json)。
- **P2 赛后连续轨迹几何里程计实测与锚点表**：归档于 [docs/reports/p2_minimap_trajectory_rfc.md](docs/reports/p2_minimap_trajectory_rfc.md) 与 [replay/assets/minimap_layout.json](replay/assets/minimap_layout.json)（原路径 `preprocess/assets/minimap_layout.json`）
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
- **@Relogys**：打通素材池同步通道并参与脱敏素材池建设，负责 `v1.1`、`v2.0`、`v2.1`、`v2.2` 与 `v2.3-slim` 数据工程、物理底噪抗色盲前端、纯 4D `ConvCTCv2` 瘦身蒸馏与向量化解码、`stream/` 实时流式引擎以及 `replay/` 13 模块零 PyTorch 赛后全景复盘引擎落地。
- **@jackliu1111**：指出总结页千位逗号与斜杠跨界面字符边界，以 300 份全分辨率端到端总结页测试集推动 `v2.1` 与 `v2.2` 冠军暗水印、滑入纯标签与不对称黑边专项加固；在 `v2.2` 指出局内 Ping 标点对小地图光流的局部遮挡边界，推动补充遮挡与毒圈叠加压测。
- **@weeplies**：提供 Apex 游戏字形参考资源，支持字形结构分析与多界面扩展评估。
- **Evo Tracker 社区贡献者**：感谢所有匿名向脱敏素材池贡献多比例、多语言与色盲配色游戏截图的玩家。
