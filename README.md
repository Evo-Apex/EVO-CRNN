# EVO-CRNN

轻量级 CRNN 模型训练与评估。  
当前仓库版本为初版 **CRNN-2ch-v1**：先用固定图标做快速 Template Match，再按锚点相对坐标裁剪数字区域，最后用两通道小 CRNN + CTC 识别为结构化字段。

项目不使用通用场景文本检测器，也不依赖联网推理服务。部署推理只需要 OpenCV、NumPy 和 ONNX Runtime。

## v1 结果概览

| 项目 | 数值 |
|---|---:|
| 字符集 | `0123456789+-?` |
| CTC blank | `0` |
| 输出类别 | 14 |
| 输入 | `2 × 32 × 96` |
| 参数量 | **246,174** |
| ONNX 模型 | **0.942 MiB** |
| 验证集 Exact Match | 267 / 268 = 99.63% |
| 测试集 Exact Match | 263 / 264 = 99.62% |
| 测试集 CER | 0.38% |
| 单核 7 字段完整 HUD（内存图） | 约 6.68 ms |
| 单核测试 HUD 平均耗时 | 5.67 ms |

模型文件和训练日志属于本地生成产物，默认被 `.gitignore` 忽略；重新训练后可得到相同的目录结构。

## 预处理流程

![HUD 预处理与裁剪流程](docs/images/hud_preprocess_pipeline.png)

完整流程：

1. HUD 裁剪图归一化到 `585 × 120` 画布。
2. 灰度化并做 `7×7` 高斯平滑，再计算 Sobel 梯度幅值。使用梯度幅值而不是原始灰度模板，可以同时兼容深色、浅色、红色、蓝色面板。
3. 用固定图标模板做锚点定位：
   - `player`
   - `skull`
   - `handshake`
   - `participation`
   - `damage`
   - `rp`
4. 每个锚点保留红/浅两套模板，共 12 张小模板。只在小范围搜索框内执行 `cv2.matchTemplate(..., TM_CCOEFF_NORMED)`，低于阈值的锚点视为面板不存在。
5. 根据已确认锚点的相对偏移裁剪相邻数字区域。`rank_division` 使用罗马数字，不属于数字/符号字符集，当前不进入 OCR 训练和输出。

字段与锚点关系：

| 输出字段 | 锚点 | 相对 bbox `[dx1,dy1,dx2,dy2]` | 输出 Crop 尺寸 |
|---|---|---|---:|
| `remaining_squads` | `player` | `[-220,-3,-174,28]` | 46×31 |
| `players` | `player` | `[27,-2,65,29]` | 38×31 |
| `kills` | `skull` | `[28,-4,68,30]` | 40×34 |
| `assists` | `handshake` | `[40,-5,73,30]` | 33×35 |
| `participation` | `participation` | `[38,-4,80,34]` | 42×38 |
| `damage` | `damage` | `[39,-6,132,31]` | 93×37 |
| `rp_delta` | `rp` | `[-52,0,-3,29]` | 49×29 |

`players` 允许识别 `?`；`rp_delta` 只输出带符号数字或单独的 `0`。缺少面板时输出 `present=false`，与数值 `0` 严格区分。

可重新运行人工模板框选工具：

```bash
EVO_POOL=/path/to/evo-pool python3 -m preprocess.template_picker
```

也可以直接指定单张参考图：

```bash
python3 -m preprocess.template_picker \
  --image path/to/reference.png \
  --variant custom \
  --anchors player,skull,handshake,participation,damage,rp
```

## 两通道 OCR 输入

![两通道输入示例](docs/images/two_channel_input.png)

输入模型前，每个 Crop 转换为两通道 `[2, 32, 96]`：

1. 通道 0：灰度图 `gray`
2. 通道 1：每个像素的 `max(R, G, B)`

颜色通道不是简单附加的装饰：在色盲模式或红/紫 HUD 配色中，文字亮度接近灰底时，单灰度图容易丢失字形；`max(R,G,B)` 会保留亮色文字的高亮信息。

两通道预处理流程：

- 按高度缩放到 32；宽度超过 96 时压到 96，不足时右侧复制边缘颜色填充
- 每个通道分别用 2% 和 98% 分位数做对比度归一化
- 训练时可选 HSV/色盲模拟颜色增强；坐标扰动、亮度、模糊、噪声等只在训练集启用

## 模型结构

模型定义在 [`model/crnn.py`](model/crnn.py)，字符映射在 [`model/charset.py`](model/charset.py)。

```text
输入 B × 2 × 32 × 96
  ↓ Conv3×3(2→24) + BN + ReLU + MaxPool2      B×24×16×48
  ↓ Conv3×3(24→56) + BN + ReLU + MaxPool2     B×56×8×24
  ↓ Conv3×3(56→96) + BN + ReLU + MaxPool(2,1) B×96×4×24
  ↓ Conv3×3(96→80) + BN + ReLU + MaxPool(2,1) B×80×2×24
  ↓ Conv3×3(80→80) + BN + ReLU                B×80×2×24
  ↓ mean(height)                               B×80×1×24
  ↓ 重排为 24 个时间步 × B × 80
  ↓ BiGRU(input=80, hidden=64, bidirectional)  24×B×128
  ↓ Dropout(0.1) + Linear(128→14)
  ↓ CTC logits                                 24×B×14
```

- 参数量：**246,174**
- ONNX FP32：**987,959 bytes = 0.942 MiB**
- 纯 FP32 state dict：**1,000,393 bytes = 0.954 MiB**
- 完整训练 checkpoint（含 AdamW、scheduler）：约 2.85 MiB
- 输出类别：`blank(0) + 0123456789+-?`，共 14 类
- 输入宽度 96 对应最大约 81 px 的等比缩放宽度（当前 7 字段的最大值），不再像旧版 `128` 宽度那样浪费 padding

## 训练流程

### 数据划分

最终标签按源 `match_key` 分组，保证同一局图像不跨集合：

| 集合 | 图片数 | Crop 标签数 |
|---|---:|---:|
| `train` | 388 | 2110 |
| `val` | 49 | 268 |
| `test` | 49 | 264 |
| 合计 | 486 | 2642 |

- 三个集合图片重叠数：0
- 所有字段和字符集 `0123456789+-?` 在验证/测试集中均有覆盖
- 划分文件：`out/hud_ocr_crops/splits/{train,val,test}.jsonl`

重新生成划分：

```bash
python3 -m data_pipeline.split \
  --labels out/hud_ocr_crops/ocr_labels.jsonl \
  --source-root "$EVO_POOL"
```

### 训练命令

先在项目目录创建环境（示例使用 CUDA 13.0 wheel，按本机驱动选择对应版本）：

```bash
python3 -m venv --system-site-packages .venv
.venv/bin/pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu130
.venv/bin/pip install onnx onnxruntime
```

运行训练：

```bash
.venv/bin/python -m model.train \
  --data-dir out/hud_ocr_crops \
  --splits-dir out/hud_ocr_crops/splits \
  --output-dir runs/crnn_2ch \
  --channels 2 \
  --input-height 32 \
  --input-width 96 \
  --epochs 100 \
  --batch-size 64 \
  --lr 0.001 \
  --warmup-epochs 5 \
  --patience 25 \
  --color-augment \
  --num-workers 4 \
  --device cuda
```

训练器使用 AdamW、warmup + cosine、CUDA bf16 autocast 和 CTC Loss。模型选择先比较验证集 Exact Match，再比较验证 loss。训练结束后自动在测试集评估并写出 `test_predictions.jsonl`。

导出 ONNX：

```bash
.venv/bin/python -m model.export_onnx \
  --checkpoint runs/crnn_2ch/best.pt \
  --output runs/crnn_2ch/model.onnx
```

## 部署推理

```bash
OMP_NUM_THREADS=1 .venv/bin/python -m model.infer_onnx \
  --image path/to/hud.png \
  --model runs/crnn_2ch/model.onnx \
  --threads 1 \
  --benchmark 300
```

推理流程：

1. `HudPreprocessor` 做模板匹配和 7 字段 Crop
2. Crop 转换成两通道 `[2, 32, 96]`
3. 同一张 HUD 的所有 Crop 合并成一个 batch
4. ONNX Runtime 单次 CRNN 前向
5. CTC greedy decode，输出字段字典

当前机器单核测试（Intel i7-14650HX，ONNX Runtime 1 线程，FP32）：

- Batch 1 模型前向：约 **0.448 ms/Crop**
- Batch 7 模型前向：约 **2.87 ms**
- 7 字段完整 HUD（模板匹配 + 两通道预处理 + CRNN + CTC 解码）：约 **6.68 ms**
- 49 张测试 HUD 平均：**5.67 ms/图**，P95 7.31 ms

### 端到端耗时拆分

下表是 7 字段、`585 × 120` HUD 内存图的单核实测拆分（Intel i7-14650HX，OpenCV 和 ONNX Runtime 均为 1 线程，FP32，batch=7；预热后 1000 次平均，单次测量会有约 ±0.1 ms 波动）：

| 阶段 | 平均耗时 | 占比 |
|---|---:|---:|
| HUD 画布归一化 | 0.004 ms | 0.1% |
| 灰度/模糊/Sobel 梯度特征图 | 0.125 ms | 1.9% |
| 12 次固定模板匹配（6 锚点 × 红/浅两套模板） | 1.764 ms | 26.4% |
| 7 个字段裁剪与灰度统计 | 0.123 ms | 1.8% |
| 7 个 Crop 转两通道 `[2, 32, 96]` 张量 | 1.653 ms | 24.8% |
| CRNN ONNX Runtime batch=7 前向 | 2.977 ms | 44.6% |
| CTC greedy decode | 0.025 ms | 0.4% |
| **合计（内存图 → 结构化字段）** | **6.671 ms** | **100.0%** |

按大阶段汇总：

- HUD 预处理（归一化 + 梯度特征 + 模板匹配 + 字段裁剪）：**2.016 ms，30.2%**
- 两通道张量化：**1.653 ms，24.8%**
- CRNN 前向 + CTC 解码：**3.002 ms，45.0%**

主要耗时集中在前三项：CRNN 前向（44.6%）、模板匹配（26.4%）和两通道张量预处理（24.8%），合计约 95.8%。以上口径从内存 BGR 图开始，不包含磁盘图片解码；热页缓存下读取并解码同一张 PNG 约额外耗时 **1.0 ms**，因此文件输入约为 **7.7 ms/图**。测试集平均字段数为 5.39，所以 49 张测试 HUD 的端到端均值为 **5.67 ms/图**。

## 与 Evo 生产 Paddle OCR 的对比

对比口径：

- 使用我们同一份 264 条测试 Crop（49 张 HUD，平均 5.39 字段/图）
- Evo 生产引擎使用其 `code/ocr.py` 里的 RapidOCR + `PP-OCRv6_det_small` + `PP-OCRv6_rec_small`，1 个 CPU 线程，关闭方向分类
- Evo 输出经过字段字符集清洗后再计分；其耗时按 Evo 实际逐 Crop 调用方式累加到 HUD

| 模型 | 字符集 | 参数量 | 模型文件 | 测试 Exact Match | CER | 单核单 Crop | 单核整张测试 HUD 平均 |
|---|---|---|---:|---:|---:|---:|---:|
| **本仓库 CRNN-2ch-v1** | `0-9+-?` | 246,174 | **0.942 MiB** | **263/264 = 99.62%** | **0.38%** | **0.45 ms**（batch=1 模型） | **5.67 ms** |
| Evo 生产 RapidOCR Det+Rec | 通用中英/符号 | 未裁剪通用模型 | **29.72 MiB** | 226/264 = 85.61% | 8.06% | 18.49 ms | 99.63 ms |
| Evo RapidOCR Rec-only | 通用中英/符号 | 未裁剪通用模型 | 20.25 MiB | 259/264 = 98.11% | 1.34% | 18.19 ms | 97.99 ms |


结论：

- 相对 Evo 当前生产 RapidOCR，本模型在同一测试 HUD 上约 **17.6 倍** 快，模型文件约 **15 倍** 小，Exact Match 从 85.61% 提升到 99.62%。
- 本模型在保持 24.6 万参数、约 0.94 MiB 的同时，明显降低了体积和单核延迟；后续可直接用更大数据集继续训练。

完整机器可读对比见 [`docs/reports/evo_comparison.json`](docs/reports/evo_comparison.json)，模型指标见 [`docs/reports/model_v1_metrics.json`](docs/reports/model_v1_metrics.json)。

## PaddleOCR 候选标签与人工复核

原始 `meta.answers` 是比赛级汇总数据，不是当前 HUD Crop 的逐帧 OCR 真值。当前训练标签来自 PaddleOCR 双模型 + 人工复核：

1. `PP-OCRv6_medium_rec`：主识别
2. `PP-OCRv5_server_rec`：第二模型交叉检查
3. `kills` / `participation` 的斜边干扰样本再用紧裁剪区域做双模型复核
4. 人工复核修正记录：`preprocess/assets/manual_label_corrections.json`
5. 问题样本排除列表：`preprocess/assets/excluded_ids.txt`

PaddleOCR 只用于离线造标和复核，不是模型训练或部署推理的依赖，但项目保留其依赖清单 `requirements-paddle.txt`。在独立环境中安装后，用 `data_pipeline` 包运行：

```bash
python3 -m venv .venv-paddle
.venv-paddle/bin/pip install -r requirements-paddle.txt

.venv-paddle/bin/python -m data_pipeline.paddle_ocr \
  --output out/hud_ocr_crops/paddle_raw.jsonl \
  --model PP-OCRv6_medium_rec

.venv-paddle/bin/python -m data_pipeline.paddle_ocr \
  --output out/hud_ocr_crops/paddle_raw_v5_server.jsonl \
  --model PP-OCRv5_server_rec

.venv-paddle/bin/python -m data_pipeline.tight_recheck
python3 -m data_pipeline.review
python3 -m data_pipeline.finalize
```

复核输出在 `out/hud_ocr_crops/review/`，包含每类总览图、分页图、`flagged_items.csv` 和候选标签 JSONL。

## 仓库结构

```text
preprocess/                         # 模板匹配、字段裁剪、可视化、CLI
preprocess/assets/                  # layout JSON、手工框选记录、12 张锚点模板
model/                               # CRNN、训练、ONNX 导出和推理
data_pipeline/                       # 离线数据流水线：PaddleOCR 打标、复核、修正、划分、Evo 对比
tests/                               # 预处理与模型单元测试
docs/images/                         # 预处理和两通道输入示意图
docs/reports/                        # 模型指标和 Evo 对比 JSON
```

## 预处理 CLI

```bash
# 单图
python3 -m preprocess --image path/to/hud.png --out out/one --save-crops --save-overlays

# 批处理
EVO_POOL=/path/to/evo-pool
python3 -m preprocess \
  --labels "$EVO_POOL/labels.jsonl" \
  --root "$EVO_POOL" \
  --out out/hud_preprocess \
  --save-crops \
  --save-overlays \
  --exclude-ids preprocess/assets/excluded_ids.txt
```

## 测试

```bash
python3 -m unittest discover -s tests -v
```

依赖 PyTorch 的模型测试请用带 PyTorch 的 `.venv/bin/python` 运行。
