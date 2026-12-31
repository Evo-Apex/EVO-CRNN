"""Core domain types and dataset layout descriptors (zero personal defaults)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import os
from pathlib import Path
from typing import Any, Literal

from evo_eval.win_worker.constants import (
    DEFAULT_SUMMARY_DATASET_VERSION,
    HUD_KEYS,
    RAW_SCHEMA_VERSION,
    SUMMARY_DATASET_EXCLUSIONS,
    SUMMARY_FIELD_KEYS,
    SUMMARY_V2_ROIS,
    VERIFIED_SUMMARY_FADEIN_EXCLUSIONS,
    XP_FIELDS,
    XP_RP_KEYS_4,
    XP_V2_ROIS,
    SummaryDatasetExclusions,
    get_summary_exclusions,
)

__all__ = [
    "ALL_SUITES",
    "CrnnMode",
    "DEFAULT_SUMMARY_DATASET_VERSION",
    "DatasetPaths",
    "HUD_KEYS",
    "PreparedTarget",
    "RAW_SCHEMA_VERSION",
    "SUMMARY_DATASET_EXCLUSIONS",
    "SUMMARY_FIELD_KEYS",
    "SUMMARY_V2_ROIS",
    "SuiteName",
    "SummaryDatasetExclusions",
    "TargetInput",
    "TargetKind",
    "TargetSpec",
    "VERIFIED_SUMMARY_FADEIN_EXCLUSIONS",
    "XP_FIELDS",
    "XP_RP_KEYS_4",
    "XP_V2_ROIS",
    "get_summary_exclusions",
    "require_external_mount",
]

TargetKind = Literal["git", "source_dir", "packaged_dir", "installer_exe"]
CrnnMode = Literal["auto", "live", "crnn_fusion", "crnn_only"]
SuiteName = Literal["nonsummary", "summary", "latency"]

ALL_SUITES: tuple[SuiteName, ...] = ("nonsummary", "summary", "latency")


def require_external_mount(path: Path, mount_root: Path | None = None) -> Path:
    """Ensure macOS /Volumes/<vol> paths point to a mounted external drive, never a local stub."""
    resolved = path.expanduser()
    if os.name != "posix" or os.uname().sysname != "Darwin":
        return resolved

    check_mount = mount_root
    if check_mount is None:
        parts = resolved.parts
        if len(parts) >= 3 and parts[0] == "/" and parts[1] == "Volumes":
            check_mount = Path("/", parts[1], parts[2])
    if check_mount is None:
        return resolved

    try:
        resolved.relative_to(check_mount)
        under_mount = True
    except ValueError:
        under_mount = False
    if under_mount and not os.path.ismount(str(check_mount)):
        raise RuntimeError(
            f"External volume is not mounted: {check_mount}. "
            "Mount the volume or specify a different local output path."
        )
    return resolved


@dataclass(frozen=True)
class DatasetPaths:
    """Explicit locations of frozen evaluation datasets."""

    archive_root: Path
    nonsummary_root: Path
    summary_gt: Path
    summary_images: Path
    latency_main_ids: Path

    @classmethod
    def from_archive_root(cls, archive_root: Path) -> "DatasetPaths":
        root = archive_root.expanduser()
        latency_candidates = (
            root / "latency_main_ids.json",
            root / "non-summary-090b2-eval" / "bench-090b2" / "scripts" / "latency_main_ids.json",
        )
        latency_main_ids = next((p for p in latency_candidates if p.is_file()), latency_candidates[0])
        return cls(
            archive_root=root,
            nonsummary_root=root / "non-summary-v2-20261230-2146",
            summary_gt=root / "v3-finegrained" / "gt_v3_finegrained.json",
            summary_images=root / "summary-20261228-2058",
            latency_main_ids=latency_main_ids,
        )

    @property
    def nonsummary_frozen_dir(self) -> Path:
        return self.nonsummary_root / "frozen"

    @property
    def main_jsonl(self) -> Path:
        return self.nonsummary_frozen_dir / "main.jsonl"

    @property
    def other_jsonl(self) -> Path:
        return self.nonsummary_frozen_dir / "other.jsonl"

    @property
    def xp_jsonl(self) -> Path:
        return self.nonsummary_frozen_dir / "xp.jsonl"

    def validate(self, suites: tuple[SuiteName, ...]) -> None:
        require_external_mount(self.archive_root)
        needed: list[Path] = []
        if "nonsummary" in suites or "latency" in suites:
            needed.extend([self.main_jsonl, self.other_jsonl, self.xp_jsonl])
        if "summary" in suites or "latency" in suites:
            needed.extend([self.summary_gt, self.summary_images])
        if "latency" in suites:
            needed.append(self.latency_main_ids)
        missing = [str(p) for p in needed if not p.exists()]
        if missing:
            raise FileNotFoundError(f"Missing frozen dataset files: {', '.join(missing)}")


@dataclass(frozen=True)
class TargetInput:
    """Raw CLI specification for one Evo version under evaluation."""

    spec: str
    label: str = ""
    ref: str = ""
    model_dir: str = ""
    model_release: str = ""
    crnn_variant: str = ""
    crnn_mode: CrnnMode = "auto"
    extra_env: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class TargetSpec:
    """Parsed, normalized specification before target preparation."""

    kind: TargetKind
    label: str
    raw_spec: str
    repo_url: str = ""
    git_ref: str = ""
    path: str = ""
    path_location: Literal["windows", "mac", "remote"] = "windows"
    model_dir: str = ""
    model_release: str = ""
    crnn_variant: str = ""
    crnn_mode: CrnnMode = "auto"
    extra_env: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PreparedTarget:
    """Immutable Windows-ready Evo target with resolved commit/binary/model fingerprints."""

    label: str
    kind: TargetKind
    load_mode: Literal["source_dir", "pyz"]
    win_root: str
    fingerprint: str
    git_url: str = ""
    git_ref: str = ""
    git_sha: str = ""
    exe_sha256: str = ""
    internal_sha256: str = ""
    win_model_dir: str = ""
    model_sha256: str = ""
    crnn_variant: str = ""
    crnn_mode: CrnnMode = "auto"
    extra_env: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PreparedTarget":
        known = {f.name for f in cls.__dataclass_fields__.values()}
        return cls(**{k: v for k, v in data.items() if k in known})
