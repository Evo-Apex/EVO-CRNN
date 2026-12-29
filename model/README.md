# CRNN-2ch-v1

当前版本的 OCR 识别骨干。

## 输入输出

- 输入：`[B, 2, 32, 96]`
  - channel 0：灰度图
  - channel 1：每个像素的 `max(R,G,B)`
  - 宽度不足 96 时右侧复制边缘填充，宽度超过 96 时等比压到 96
  - 每个通道分别做 2%–98% 分位数归一化
- 输出：`[T, B, 14]`，`T=24`，类别为 CTC blank + `0123456789+-?`

## 网络结构

```text
Conv3×3(2→24)   + BN + ReLU + MaxPool2
Conv3×3(24→56)  + BN + ReLU + MaxPool2
Conv3×3(56→96)  + BN + ReLU + MaxPool(2,1)
Conv3×3(96→80)  + BN + ReLU + MaxPool(2,1)
Conv3×3(80→80)  + BN + ReLU
mean(height)
BiGRU(input=80, hidden=64, bidirectional)
Dropout(0.1) → Linear(128→14)
```

- 参数量：246,174
- ONNX FP32 大小：987,959 bytes ≈ 0.942 MiB
- 纯 state dict：1,000,393 bytes ≈ 0.954 MiB
- 训练 checkpoint：约 2.85 MiB

## 训练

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

导出部署 ONNX：

```bash
.venv/bin/python -m model.export_onnx \
  --checkpoint runs/crnn_2ch/best.pt \
  --output runs/crnn_2ch/model.onnx
```

单核 CPU 推理：

```bash
OMP_NUM_THREADS=1 .venv/bin/python -m model.infer_onnx \
  --image path/to/hud.png \
  --model runs/crnn_2ch/model.onnx
```

## 当前指标

- 验证集：267/268 = 99.63%
- 测试集：263/264 = 99.62%
- 测试 CER：0.38%
- 单核 ONNX Runtime：batch=1 约 0.45 ms/Crop，batch=7 约 2.87 ms
- 7 字段完整 HUD：约 6.68 ms（模板匹配 + 两通道预处理 + CRNN + CTC 解码）
- 49 张测试 HUD 平均：5.67 ms/图，P95 7.31 ms

当前唯一测试错误是 `0mxbnebzj3abcf60b` 的 `participation: 11 → 0`；两通道版本已修正之前色盲模式下 `-48` 的识别错误。
