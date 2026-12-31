"""打包 Evo 0.9.0b3 独立视频复盘实测工具 输出到隔离目录 绝不触碰用户真实数据库"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parent.parent

_EXCLUDE_DIRS = frozenset({"__pycache__", ".pytest_cache", ".mypy_cache"})
_PANEL_STATIC_KEEP = (
    "replay_spatial_model.js",
    "replay_map_renderer.js",
    "replay_tactical_map.js",
    "replay_combat_chart.js",
    "replay_layout_customizer.js",
)


def _copy_tree(src: Path, dst: Path) -> None:
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo", ".DS_Store"))


def _resolve_ffmpeg(explicit: str | None = None) -> Path | None:
    cands: list[Path] = []
    if explicit:
        cands.append(Path(explicit))
    cands.extend([
        ROOT / "ffmpeg.exe",
        ROOT.parent.parent / "release-test" / "0.9.0b2" / "Evo录像实测工具" / "runtime" / "ffmpeg.exe",
        ROOT.parent.parent / "Evo" / "ffmpeg.exe",
    ])
    for p in cands:
        if p.is_file():
            return p
    found = shutil.which("ffmpeg")
    return Path(found) if found else None


def _resolve_model_dir(explicit: str | None = None) -> Path | None:
    cands: list[Path] = []
    if explicit:
        cands.append(Path(explicit))
    env_dir = (os.environ.get("EVO_CRNN_MODEL_DIR") or "").strip().strip('"')
    if env_dir:
        cands.append(Path(env_dir))
    cands.extend([
        ROOT / "config" / "crnn_models",
        ROOT / "models",
    ])
    for d in cands:
        if d.is_dir() and any(d.glob("*.onnx")):
            return d
    return None


def _resolve_maps_dir(explicit: str | None = None) -> Path | None:
    cands: list[Path] = []
    if explicit:
        cands.append(Path(explicit))
    env_data = (os.environ.get("EVO_DATA_DIR") or "").strip().strip('"')
    if env_data:
        cands.append(Path(env_data) / "maps")
    for d in cands:
        if d.is_dir() and any(d.glob("*.webp")):
            return d
    return None


def build_bundle(
    out_dir: Path,
    *,
    model_dir: Path | None = None,
    maps_dir: Path | None = None,
    ffmpeg_path: Path | None = None,
    include_maps: bool = True,
) -> Path:
    """构建完整零污染便携实测目录"""
    out_dir = out_dir.resolve()
    runtime = out_dir / "runtime"
    reports = out_dir / "reports"
    iso_data = out_dir / ".isolated_data"

    if runtime.exists():
        shutil.rmtree(runtime)
    out_dir.mkdir(parents=True, exist_ok=True)
    runtime.mkdir(parents=True, exist_ok=True)
    reports.mkdir(parents=True, exist_ok=True)
    iso_data.mkdir(parents=True, exist_ok=True)

    # 1 复制源码与配置文件
    _copy_tree(ROOT / "code", runtime / "code")
    _copy_tree(ROOT / "config", runtime / "config")

    # 2 复制前端复盘所需静态样式与脚本
    static_dst = runtime / "panel" / "static"
    static_dst.mkdir(parents=True, exist_ok=True)
    static_src = ROOT / "panel" / "static"
    for fp in static_src.glob("style*.css"):
        if fp.is_file():
            shutil.copy2(fp, static_dst / fp.name)
    for name in _PANEL_STATIC_KEEP:
        fp = static_src / name
        if fp.is_file():
            shutil.copy2(fp, static_dst / name)
    for sub in ("legends", "fonts"):
        sd = static_src / sub
        if sd.is_dir():
            _copy_tree(sd, static_dst / sub)

    # 3 复制瘦身单权重模型
    if model_dir and model_dir.is_dir():
        mdst = runtime / "models"
        mdst.mkdir(parents=True, exist_ok=True)
        for fp in model_dir.iterdir():
            if fp.is_file() and (fp.name.endswith(".onnx") or fp.name.endswith(".onnx.meta.json")):
                shutil.copy2(fp, mdst / fp.name)

    # 4 可选复制本机实测地图底图 外发脱敏包可加 --without-maps 跳过
    if include_maps and maps_dir and maps_dir.is_dir():
        map_dst = runtime / "maps"
        map_dst.mkdir(parents=True, exist_ok=True)
        for fp in maps_dir.iterdir():
            if fp.is_file() and fp.suffix.lower() in (".webp", ".png", ".jpg", ".json"):
                shutil.copy2(fp, map_dst / fp.name)

    # 5 复制离线 ffmpeg
    if ffmpeg_path and ffmpeg_path.is_file():
        shutil.copy2(ffmpeg_path, runtime / "ffmpeg.exe")

    # 6 写入独立入口脚本 启动批处理与使用说明
    shutil.copy2(ROOT / "tools" / "replay_tester_app.py", out_dir / "evo_replay_tester.py")

    bat_text = "\r\n".join([
        "@echo off",
        "chcp 65001 >nul",
        "setlocal",
        'set "PYTHONIOENCODING=utf-8"',
        'set "OPENBLAS_NUM_THREADS=1"',
        'set "OMP_NUM_THREADS=1"',
        "",
        'set "PY=python"',
        'where py >nul 2>nul && set "PY=py -3"',
        'if exist "%LOCALAPPDATA%\\Programs\\Python\\Python314\\python.exe" set "PY=%LOCALAPPDATA%\\Programs\\Python\\Python314\\python.exe"',
        "",
        'set "SCRIPT=%~dp0evo_replay_tester.py"',
        'if "%~1"=="" (',
        '    "%PY%" "%SCRIPT%"',
        ") else (",
        '    "%PY%" "%SCRIPT%" %*',
        ")",
        "pause",
        "endlocal",
        "",
    ])
    (out_dir / "双击启动_Evo复盘实测.bat").write_text(bat_text, encoding="utf-8")

    readme_text = "\n".join([
        "Evo 0.9.0b3 独立视频复盘实测工具",
        "",
        "一、直接使用",
        "1. 双击「双击启动_Evo复盘实测.bat」自动打开本地实测台网页；",
        "   - 也可以直接把 1 个或多个本机 Apex 录屏 MP4 拖到该 .bat 图标上自动开测；",
        "2. 在网页里点「选择视频文件…」挑选任意 MP4，默认自动盲认地图与画面比例，点击「开始分析」；",
        "3. 分析完成后可直接查看：",
        "   - 交互复盘：2D 战术地图、R1–R6 安全区与平滑缩圈动画、3 人完整攻防压力、交火波次、进圈节奏；",
        "   - 视频同步：原视频播放与地图轨迹、时间轴双向同步；",
        "   - 诊断报告：单局或多局汇总报告，支持一键导出独立 HTML 与 Markdown（同时自动保存到 reports/ 目录）。",
        "",
        "二、命令行单视频快测",
        '  python evo_replay_tester.py --video "你的录像.mp4"',
        "",
        "三、隔离安全说明",
        "- 全程运行在工具目录 .isolated_data/ 内，使用独立 5050–5099 端口，绝不触碰本机真实 Evo 数据库。",
        "",
    ])
    (out_dir / "使用说明.txt").write_text(readme_text, encoding="utf-8")
    return out_dir


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="构建 Evo 0.9.0b3 独立视频复盘实测工具")
    parser.add_argument("--out", required=True, help="输出目录路径")
    parser.add_argument("--model-dir", default=None, help="可选 ONNX 模型目录")
    parser.add_argument("--maps-dir", default=None, help="可选本地地图底图目录")
    parser.add_argument("--ffmpeg", default=None, help="可选 ffmpeg.exe 路径")
    parser.add_argument("--without-maps", action="store_true", help="不打包地图底图 用于纯脱敏包")
    args = parser.parse_args(argv)

    out_path = build_bundle(
        Path(args.out),
        model_dir=_resolve_model_dir(args.model_dir),
        maps_dir=None if args.without_maps else _resolve_maps_dir(args.maps_dir),
        ffmpeg_path=_resolve_ffmpeg(args.ffmpeg),
        include_maps=not args.without_maps,
    )
    print(f"已构建 Evo 0.9.0b3 独立复盘实测工具：{out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
