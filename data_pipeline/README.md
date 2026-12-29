# data_pipeline

离线数据生产流水线，不属于运行时预处理、CRNN 训练或部署推理的依赖。

主要模块：

| 模块 | 用途 |
|---|---|
| `paddle_ocr.py` | 用 PaddleOCR 识别模型为全部 Crop 生成原始候选标签 |
| `tight_recheck.py` | 对 `kills` / `participation` 斜边干扰样本做紧裁剪二次复核 |
| `review.py` | 融合双模型结果、生成逐类总览图和分页复核图 |
| `finalize.py` | 应用人工修正、输出 `verified=true` 的最终标签 |
| `split.py` | 按源 `match_key` 生成无泄漏 train/val/test |

PaddleOCR 只在离线造标时需要，依赖在仓库根目录的 `requirements-paddle.txt` 中单独维护：

```bash
python3 -m venv .venv-paddle
.venv-paddle/bin/pip install -r requirements-paddle.txt
```

典型流程（在仓库根目录运行）：

```bash
.venv-paddle/bin/python -m data_pipeline.paddle_ocr \
  --output out/hud_ocr_crops/paddle_raw.jsonl \
  --model PP-OCRv6_medium_rec

.venv-paddle/bin/python -m data_pipeline.paddle_ocr \
  --output out/hud_ocr_crops/paddle_raw_v5_server.jsonl \
  --model PP-OCRv5_server_rec

.venv-paddle/bin/python -m data_pipeline.tight_recheck
python3 -m data_pipeline.review
python3 -m data_pipeline.finalize
python3 -m data_pipeline.split \
  --labels out/hud_ocr_crops/ocr_labels.jsonl \
  --source-root "$EVO_POOL"
```

`EVO_POOL` 指向 evo-pool 数据目录；未设置时默认使用当前目录下的 `evo-pool`。
