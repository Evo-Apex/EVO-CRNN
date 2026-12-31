# tools/evo_eval

端到端双版本识别与同机交替延迟评测核心（Schema `2.0`），面向 `EVO-CRNN` 源码目录评测与离线差异分析。本目录只包含无个人路径、无外网传输、无整帧隐私输出的精简核心层，不依赖 `cv2` 或 `PIL` 即可运行离线评分与单元测试。

## 目录结构

- `models.py` / `win_worker/constants.py`：领域模型、统一字段与 ROI 常量、按 `dataset_version` 绑定的总结页豁免表。
- `win_worker/loader.py`：单目标隔离加载、运行环境指纹采集、显式 `crnn_mode` 校验与 `EVO_DATA_DIR` 写保护。
- `win_worker/adapter.py`：非总结页 HUD/XP 与总结页统一的 Evo/CRNN 适配器，确保准确率评测与延迟基准执行同一套生产调用链。
- `win_worker/run_nonsummary.py`：非总结页冻结集（`main`/`other`/`xp`）原始观测采集。
- `win_worker/run_summary.py`：总结页 V3 原始观测采集（输出 24 列 `fields.csv` 与轻量元数据 `summary.json`）。
- `win_worker/latency_worker.py` / `win_worker/run_latency.py`：双子进程预热、同机交替多轮计时与超时进程回收。
- `scoring.py`：纯函数评分、严格覆盖率校验、单侧真实红线差分、同机延迟可比性判定与 `diff_report.json`/`diff_report.md`/明细 CSV 导出。
- `cli.py`：离线对比入口 `PYTHONPATH=tools python -m evo_eval.cli analyze --skip-visuals ...`。

## 离线数据集目录约定

冻结测试集包含真实游戏截图（含玩家信息，体积约 874 MiB），严禁提交到 Git，按协作者离线传输并解压到任意本地目录 `<STAGE_DIR>` 使用：

```text
<STAGE_DIR>/
├── .stage_ready.json                          # 可选：清单校验（含标注与图片 SHA-256）
├── latency_main_ids.json                      # 延迟基准固定抽样 ID
├── non-summary-v2-20261230-2146/
│   ├── frozen/{main,other,xp}.jsonl           # 非总结页 993 帧冻结标注
│   └── ...                                    # 标注中 `file` 指向的原始截图
├── v3-finegrained/
│   └── gt_v3_finegrained.json                 # 总结页 V3 300 帧细粒度标注
└── summary-20261228-2058/
    └── ...                                    # 总结页 V3 原始截图
```

注意：`analyze` 命令需要 `--archive-root <STAGE_DIR>` 读取同一套冻结标注文件；若只跑非总结页或只跑总结页，只需提供对应子目录。

## 常用命令

1. 运行双版本非总结页、总结页与同机交替延迟采集（Windows 源码目录）：

```bash
python tools/evo_eval/win_worker/run_nonsummary.py \
  --label base --load-mode source_dir --target-root <BASE_EVO_DIR> \
  --stage <FROZEN_STAGE_DIR> --out <OUT_DIR>/raw/nonsummary/base

python tools/evo_eval/win_worker/run_summary.py \
  --label base --load-mode source_dir --target-root <BASE_EVO_DIR> \
  --stage <FROZEN_STAGE_DIR> --out <OUT_DIR>/raw/summary/base

python tools/evo_eval/win_worker/run_latency.py \
  --base-spec-json <BASE_SPEC_JSON> --cand-spec-json <CAND_SPEC_JSON> \
  --stage <FROZEN_STAGE_DIR> --out <OUT_DIR>/raw/latency --rounds 6
```

2. 离线计算差异报告、回归清单与环境一致性质检：

```bash
PYTHONPATH=tools python -m evo_eval.cli analyze \
  --base-label base --cand-label cand \
  --base-nonsummary <OUT_DIR>/raw/nonsummary/base \
  --cand-nonsummary <OUT_DIR>/raw/nonsummary/cand \
  --base-summary <OUT_DIR>/raw/summary/base \
  --cand-summary <OUT_DIR>/raw/summary/cand \
  --latency <OUT_DIR>/raw/latency/latency_results.json \
  --archive-root <FROZEN_ARCHIVE_ROOT> \
  --out <OUT_DIR>/report \
  --skip-visuals
```

3. 运行单元测试（仅需标准库与 `numpy`）：

```bash
python tests/test_evo_eval_scoring.py
python tests/test_evo_eval_workers.py
```
