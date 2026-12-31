# tools/evo_eval

面向 `Evo-Apex/EVO-CRNN` 的本地双版本识别准确率与同机交替延迟评测核心（Schema `2.0`）。本目录仅包含无个人路径、零外网依赖、零整帧隐私泄露的 Layer 1 核心代码，离线评分与单元测试仅依赖 Python 标准库与 `numpy`。

## 1. 环境准备（Windows PowerShell）

运行完整识别与延迟评测需要 **Python 3.13**（与主仓一致）。可以直接使用主仓 `.venv\Scripts\python.exe`，或在新建虚拟环境中仅安装最小评测依赖（无需安装 GUI / 截屏相关包）：

```powershell
# 方式 A：使用主仓虚拟环境
$PY = ".\.venv\Scripts\python.exe"

# 方式 B：新建精简评测环境（仅识别依赖）
py -3.13 -m venv .venv-eval
.\.venv-eval\Scripts\python.exe -m pip install numpy==2.5.4 opencv-python-headless==5.0.0.93 rapidocr==3.10.0 onnxruntime==1.31.0
$PY = ".\.venv-eval\Scripts\python.exe"
```

## 2. 解压并校验离线数据集

冻结测试集包含真实游戏截图（含玩家 ID，体积约 `874 MiB`），严禁放入 Git 仓库。请解压到仓库外的独立目录（例如 `D:\evo-eval-datasets`），目录结构如下：

```text
<STAGE_DIR>/
├── .stage_ready.json                          # 标注与全部图片 SHA-256 校验清单
├── DATASET_NOTICE.txt                         # 隐私与使用说明
├── latency_main_ids.json                      # 延迟基准固定抽样 ID
├── non-summary-v2-20261230-2146/
│   ├── frozen/{main,other,xp}.jsonl           # 非总结页 993 帧冻结标注
│   └── ...                                    # 原始截图
├── v3-finegrained/
│   └── gt_v3_finegrained.json                 # 总结页 V3 300 帧细粒度标注
└── summary-20261228-2058/
    └── ...                                    # 总结页 V3 原始截图
```

解压后立刻跑一遍完整性校验（确认目录没双层嵌套、图片无缺失、SHA-256 全对）：

```powershell
$env:PYTHONPATH = "tools"
& $PY -m evo_eval.cli verify-dataset --stage "D:\evo-eval-datasets"
```

## 3. 准备 CRNN 小模型权重（`v2.3-slim-universal-15ch`）

`090B3` 默认实时主链路尚未直接接入小模型，评测融合模式时**必须显式传入 `--model-dir`**（否则自动按 `live` 纯 RapidOCR 运行）。可从离线包附带的 `models\v2.3-slim-universal-15ch` 目录直接引用，或通过 PowerShell 从公开 GitHub Release 下载并校验 SHA-256：

```powershell
$ModelDir = "D:\evo-eval-models\v2.3-slim-universal-15ch"
New-Item -ItemType Directory -Force -Path $ModelDir | Out-Null
Invoke-WebRequest `
  -Uri "https://github.com/Evo-Apex/EVO-CRNN/releases/download/v2.3-slim-universal-15ch/conv_ctc_v2_slim_15ch_bg_dist_zpad.onnx" `
  -OutFile "$ModelDir\conv_ctc_v2_slim_15ch_bg_dist_zpad.onnx"
Invoke-WebRequest `
  -Uri "https://github.com/Evo-Apex/EVO-CRNN/releases/download/v2.3-slim-universal-15ch/conv_ctc_v2_slim_15ch_bg_dist_zpad.onnx.meta.json" `
  -OutFile "$ModelDir\conv_ctc_v2_slim_15ch_bg_dist_zpad.onnx.meta.json"
(Get-FileHash "$ModelDir\conv_ctc_v2_slim_15ch_bg_dist_zpad.onnx" -Algorithm SHA256).Hash
# 预期：6CA83C8E78C2B5EBB0FBBB667A30D2572DA7B95ED223807C173DE91296CDDD6A
```

## 4. 一条命令跑通双版本端到端对比（推荐）

先用 `git worktree` 把旧基线提交检出到仓库外的独立目录（不要在当前目录 `git checkout` 覆盖 `tools/evo_eval`），再直接运行 `local-compare`：

```powershell
# 1) 检出待对比的基线提交到独立工作树
git worktree add "D:\evo-worktrees\base-09e53ccc" 09e53ccc

# 2) 运行全量对比（993 帧非总结页 + 300 帧总结页 V3 + 6 轮同机交替延迟）
$env:PYTHONPATH = "tools"
& $PY -m evo_eval.cli local-compare `
  --base "D:\evo-worktrees\base-09e53ccc" `
  --base-label "090B3-09e53ccc" `
  --base-model-dir $ModelDir `
  --cand "." `
  --cand-label "090B3-head" `
  --cand-model-dir $ModelDir `
  --stage "D:\evo-eval-datasets" `
  --out "D:\evo-eval-out\run-01" `
  --rounds 6 `
  --with-crnn-only
```

常用参数说明：
- `--with-crnn-only`：额外跑一轮纯小模型非总结页消融（结果写入 `<out>\ablation_crnn_only`），暴露被 RapidOCR 兜底掩盖的拒识退化。
- `--max-nonsummary-frames 20 --max-summary-frames 20 --rounds 2`：快速冒烟验证链路。
- `--suites nonsummary,summary`：按需跳过延迟或单项套件。
- `--dry-run`：仅校验路径与计划，不执行识别。

产物位于 `<out>\diff_report.md`、`<out>\diff_report.json` 及 9 份回归/修复/错写明细 CSV。对外分享结果时仅发送报告与 CSV，**不要分享 `<out>\raw\`**（包含本机绝对路径）。

## 5. 单独重算离线差异或单步运行 Worker

```powershell
# 仅基于已有 raw 目录重算报告与 CSV
$env:PYTHONPATH = "tools"
& $PY -m evo_eval.cli analyze `
  --base-label base --cand-label cand `
  --base-nonsummary "D:\evo-eval-out\run-01\raw\nonsummary\base" `
  --cand-nonsummary "D:\evo-eval-out\run-01\raw\nonsummary\cand" `
  --base-summary "D:\evo-eval-out\run-01\raw\summary\base" `
  --cand-summary "D:\evo-eval-out\run-01\raw\summary\cand" `
  --latency "D:\evo-eval-out\run-01\raw\latency\latency_results.json" `
  --archive-root "D:\evo-eval-datasets" `
  --out "D:\evo-eval-out\reanalyzed"
```

如需单独调 `run_latency.py`，建议将目标配置写成 JSON 文件并通过 `@base.json` 传入（避免 PowerShell / cmd 引号转义问题），文件字段为 `{"label": "base", "load_mode": "source_dir", "target_root": "D:\\...", "crnn_mode": "auto", "model_dir": "D:\\..."}`。

## 6. 运行单元测试（仅需标准库与 `numpy`）

```powershell
& $PY tests/test_evo_eval_scoring.py
& $PY tests/test_evo_eval_workers.py
# 或通过主仓统一测试入口
& $PY tests/run_all.py --one test_evo_eval_scoring
& $PY tests/run_all.py --one test_evo_eval_workers
```
