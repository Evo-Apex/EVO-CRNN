#!/usr/bin/env python3
"""Mine zero-leakage real non-digit negative crops from de-identified evo-pool.

Builds six production failure-mode negative categories aligned strictly to the
locked v2_full_unified train/val/test split boundaries (zero file/match overlap):
  1. pure_label_banner: pure CJK/TC/EN top banner labels (e.g. 小隊排名 / SQUAD PLACED)
  2. pure_label_card:   summary card & XP pure text label rows above numeric fields
  3. slide_in_clipped:  horizontally shifted transition crops (ctc_mask=0, valid=0)
  4. champ_gold_empty:  real champion gold empty/watermark placement bars & blank gold strips
  5. empty_slot_bar:    real missing teammate slots & low-contrast blank field bars
  6. random_non_digit_bg: random summary/XP/in-match background crops avoiding digits & PII
"""

from __future__ import annotations

import argparse
import json
import random
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

from model.preprocess_crop import _bg_color_dist_plane
from preprocess.screen_cropper import (
    SUMMARY_SELF_ROIS,
    TEAMMATE_BASE_FIELDS,
    TEAMMATE_OFFSETS,
    XP_NUMERIC_ROIS,
    ScreenMapping,
    detect_letterbox_bars,
    parse_aspect,
)


def read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_bgr(path: Path) -> np.ndarray | None:
    if not path.is_file():
        return None
    return cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)


def write_png(path: Path, bgr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imencode(".png", bgr)[1].tofile(path)


def _inner_bg_span(bgr: np.ndarray) -> float:
    d = _bg_color_dist_plane(bgr)
    h = d.shape[0]
    inner = d[max(1, h // 5) : max(2, h - h // 5), :]
    return float(np.percentile(inner, 98) - np.percentile(inner, 2))


def _box_overlaps(a: tuple[int, int, int, int], b: tuple[int, int, int, int], pad: int = 12) -> bool:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    return not (
        ax + aw + pad <= bx
        or bx + bw + pad <= ax
        or ay + ah + pad <= by
        or by + bh + pad <= ay
    )


# 避开所有数值框与顶部玩家名卡片标题区域 确保随机背景切片既不含数字又零隐私信息
SUMMARY_FORBIDDEN_BOXES: list[tuple[int, int, int, int]] = [
    (1240, 130, 660, 110),  # 顶部名次与小队总击杀数值区
    (180, 290, 460, 100),   # 左队友玩家名
    (710, 290, 460, 100),   # 自己玩家名
    (1240, 290, 460, 100),  # 右队友玩家名
    (190, 390, 220, 355),   # 左队友全部数值栏
    (720, 390, 220, 355),   # 自己全部数值栏
    (1250, 390, 220, 355),  # 右队友全部数值栏
    (170, 760, 1600, 120),  # 底部 ID 与语音栏
    (1400, 20, 500, 110),   # 右上角队内匹配文字区
]

XP_FORBIDDEN_BOXES: list[tuple[int, int, int, int]] = [
    (760, 180, 360, 200),   # 顶部 RP 变动与段位进度数值
    (360, 540, 320, 220),   # 战斗分数值
    (1020, 540, 280, 220),  # 奖励分数值
    (1600, 540, 300, 220),  # 定级分与参赛费数值
]

# 总结页顶部与卡片纯文字标签固定基准坐标 不含任何数字与玩家名
SUMMARY_PURE_BANNER_LABELS: list[tuple[tuple[int, int, int, int], str, str]] = [
    ((1280, 152, 152, 66), "top", "summary_placement"),
    ((1572, 152, 146, 66), "top", "summary_squad_kills"),
    ((820, 150, 280, 68), "top", "summary_placement"),
]

SUMMARY_PURE_CARD_LABELS: list[tuple[tuple[int, int, int, int], str, str]] = [
    ((746, 382, 156, 26), "center", "summary_kda"),
    ((746, 452, 148, 26), "center", "summary_damage"),
    ((746, 522, 148, 26), "center", "summary_survival_time"),
    ((746, 592, 148, 26), "center", "summary_revives"),
    ((746, 662, 148, 26), "center", "summary_respawns"),
    ((216, 452, 148, 26), "center", "summary_left_damage"),
    ((1276, 452, 148, 26), "center", "summary_right_damage"),
]

XP_PURE_TEXT_LABELS: list[tuple[tuple[int, int, int, int], str, str]] = [
    ((240, 570, 180, 40), "bottom", "xp_combat_total"),
    ((240, 624, 150, 38), "bottom", "xp_kills_count"),
    ((240, 667, 150, 36), "bottom", "xp_assists_count"),
    ((860, 570, 210, 40), "bottom", "xp_bonus_total"),
    ((1440, 570, 200, 40), "bottom", "xp_placement_total"),
    ((1440, 667, 210, 36), "bottom", "xp_entry_fee"),
]


def mine_from_summary(
    img: np.ndarray,
    rec: dict,
    rng: random.Random,
) -> list[tuple[str, str, float, np.ndarray]]:
    """Return list of (neg_category, target_field, ctc_mask, crop_bgr)."""
    asp = parse_aspect(rec["aspect"])
    bars = detect_letterbox_bars(img, game_aspect=asp)
    m_top = ScreenMapping.create(img.shape, "top", asp, bars)
    m_center = ScreenMapping.create(img.shape, "center", asp, bars)
    ans = rec["answers"] or {}
    is_champ = ans.get("placement") == 1
    out: list[tuple[str, str, float, np.ndarray]] = []

    # 1. 冠军纯金空栏或暗水印名次栏 直接实拍收录
    if is_champ or (rec["confirmed"] and ans.get("placement") is None):
        px, py, pw, ph = SUMMARY_SELF_ROIS["summary_placement"][0]
        piece = m_top.cut(img, (px, py, pw, ph))
        if piece.size > 0 and _inner_bg_span(piece) < 34.0 and float(piece.std()) >= 1.5:
            out.append(("champ_gold_empty", "summary_placement", 1.0, piece))
        if is_champ:
            # 额外裁取冠军顶部纯金空白渐变带 加不同微偏移覆盖亮金边线组合
            for gx in (320, 520, 1110):
                strip = m_top.cut(img, (gx + rng.randint(-15, 15), 152 + rng.randint(-4, 4), 160, 66))
                if strip.size > 0 and float(strip.std()) >= 1.5:
                    out.append(("champ_gold_empty", "summary_placement", 1.0, strip))

    # 2. 顶部纯中繁英标签框 狙击滑入前纯文字误报
    lbl_roi, _, fld = rng.choice(SUMMARY_PURE_BANNER_LABELS)
    lx, ly, lw, lh = lbl_roi
    lx_j = lx + rng.randint(-16, 8)
    ly_j = ly + rng.randint(-4, 4)
    banner_lbl = m_top.cut(img, (lx_j, ly_j, lw, lh))
    if banner_lbl.size > 0 and float(banner_lbl.std()) >= 3.0:
        out.append(("pure_label_banner", fld, 1.0, banner_lbl))

    # 3. 卡片纯文字标签行
    c_roi, _, c_fld = rng.choice(SUMMARY_PURE_CARD_LABELS)
    cx, cy, cw, ch = c_roi
    card_lbl = m_center.cut(img, (cx + rng.randint(-6, 6), cy + rng.randint(-2, 2), cw, ch))
    if card_lbl.size > 0 and float(card_lbl.std()) >= 4.0:
        out.append(("pure_label_card", c_fld, 1.0, card_lbl))

    # 4. 横向滑入半截标签加边缘截断数字 仅监督 valid=0 屏蔽 CTC 保护数字原型
    if not is_champ:
        base_fld = rng.choice(("summary_placement", "summary_squad_kills"))
        bx, by, bw, bh = SUMMARY_SELF_ROIS[base_fld][0]
        shift_left = rng.randint(58, 112)
        slid = m_top.cut(img, (bx - shift_left, by + rng.randint(-3, 3), bw, bh))
        if slid.size > 0 and float(slid.std()) >= 3.0:
            out.append(("slide_in_clipped", base_fld, 0.0, slid))

    # 5. 真实缺失队友空槽或极低对比空栏
    if rec["confirmed"]:
        present_slots = {tm.get("slot") for tm in (ans.get("teammates") or ()) if isinstance(tm, dict)}
        for slot in ("left", "right"):
            if slot not in present_slots:
                dx = TEAMMATE_OFFSETS[slot]
                bf = rng.choice(TEAMMATE_BASE_FIELDS)
                rx, ry, rw, rh = SUMMARY_SELF_ROIS[bf][0]
                empty_slot = m_center.cut(img, (rx + dx, ry, rw, rh))
                if empty_slot.size > 0 and _inner_bg_span(empty_slot) < 35.0 and float(empty_slot.std()) >= 1.2:
                    short = bf.removeprefix("summary_")
                    out.append(("empty_slot_bar", f"summary_{slot}_{short}", 1.0, empty_slot))
                    break

    # 6. 随机避开数字与隐私区的总结页背景切片
    for _ in range(8):
        rw = rng.randint(100, 175)
        rh = rng.randint(32, 66)
        rx = rng.randint(60, 1840 - rw)
        ry = rng.randint(140, 740 - rh)
        cand = (rx, ry, rw, rh)
        if any(_box_overlaps(cand, fb) for fb in SUMMARY_FORBIDDEN_BOXES):
            continue
        bg_crop = m_center.cut(img, cand)
        if bg_crop.size > 0 and float(bg_crop.std()) >= 2.5:
            out.append(("random_non_digit_bg", rng.choice(list(SUMMARY_SELF_ROIS.keys())), 1.0, bg_crop))
            break

    return out


def mine_from_xp(
    img: np.ndarray,
    rec: dict,
    rng: random.Random,
) -> list[tuple[str, str, float, np.ndarray]]:
    asp = parse_aspect(rec["aspect"])
    bars = detect_letterbox_bars(img, game_aspect=asp)
    m_bot = ScreenMapping.create(img.shape, "bottom", asp, bars)
    out: list[tuple[str, str, float, np.ndarray]] = []
    for _ in range(2):
        roi, _, fld = rng.choice(XP_PURE_TEXT_LABELS)
        rx, ry, rw, rh = roi
        piece = m_bot.cut(img, (rx + rng.randint(-8, 8), ry + rng.randint(-3, 3), rw, rh))
        if piece.size > 0 and float(piece.std()) >= 3.0:
            out.append(("pure_label_card", fld, 1.0, piece))
    for _ in range(6):
        rw = rng.randint(100, 170)
        rh = rng.randint(30, 52)
        rx = rng.randint(120, 1780 - rw)
        ry = rng.randint(120, 920 - rh)
        cand = (rx, ry, rw, rh)
        if any(_box_overlaps(cand, fb) for fb in XP_FORBIDDEN_BOXES):
            continue
        bg_crop = m_bot.cut(img, cand)
        if bg_crop.size > 0 and float(bg_crop.std()) >= 2.5:
            out.append(("random_non_digit_bg", rng.choice(list(XP_NUMERIC_ROIS.keys())), 1.0, bg_crop))
            break
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Mine zero-leakage real non-digit negatives for V2.1")
    parser.add_argument("--pool-root", type=Path, required=True)
    parser.add_argument("--unified-splits-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--max-summary", type=int, default=2800)
    parser.add_argument("--max-xp", type=int, default=395)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    pool_root = args.pool_root.expanduser().resolve()
    splits_dir = args.unified_splits_dir.expanduser().resolve()
    out_dir = args.out_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. 读取已锁定正样本切分边界 构建 file_key 与 match_key 的强制归属映射
    pinned_file: dict[str, str] = {}
    pinned_match: dict[str, str] = {}
    pos_split_ids: dict[str, set[str]] = {s: set() for s in ("train", "val", "test")}
    pos_split_files: dict[str, set[str]] = {s: set() for s in ("train", "val", "test")}
    pos_split_matches: dict[str, set[str]] = {s: set() for s in ("train", "val", "test")}

    for sp in ("train", "val", "test"):
        for r in read_jsonl(splits_dir / f"{sp}.jsonl"):
            fk = str(r.get("file_key") or "").strip()
            mk = str(r.get("match_key") or "").strip()
            pos_split_ids[sp].add(str(r["id"]))
            if fk:
                pinned_file[fk] = sp
                pos_split_files[sp].add(fk)
            if mk and mk != fk:
                pinned_match[mk] = sp
                pos_split_matches[sp].add(mk)

    # 2. 从 evo-pool 扫描全部 summary 与 xp 图片 按 sha256 去重并汇总全部 match_key
    db_path = pool_root / "index.sqlite"
    conn = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True)
    by_sha: dict[str, dict] = {}
    sha_mks: dict[str, set[str]] = defaultdict(set)

    for item_id, sha, row_s, fp in conn.execute("SELECT id, sha256, row, file FROM items WHERE kind='image'"):
        if not fp:
            continue
        full_p = pool_root / fp
        if not full_p.is_file():
            continue
        d = json.loads(row_s) if row_s else {}
        ev = str(d.get("event") or "")
        if ev not in ("summary", "xp"):
            continue
        asp = str(d.get("aspect") or "")
        if parse_aspect(asp) is None:
            continue
        fk = str(sha or fp or item_id)
        mk = str(d.get("match_key") or "").strip()
        if mk:
            sha_mks[fk].add(mk)
        ans = (d.get("meta") or {}).get("answers") or {}
        confirmed = bool(ans.get("confirmed")) if ans else False
        prev = by_sha.get(fk)
        if prev is not None and (prev["confirmed"] or not confirmed):
            continue
        by_sha[fk] = {
            "id": str(item_id),
            "file_key": fk,
            "file": fp,
            "event": ev,
            "aspect": asp,
            "lang": str(d.get("lang") or "unknown"),
            "match_key": mk,
            "confirmed": confirmed,
            "answers": ans,
        }
    conn.close()

    # 3. 并查集按 (file_key, match_key) 连通分量对齐已锁定 split 未锁定分量按 8:1:1 切分
    parent: dict[tuple[str, str], tuple[str, str]] = {}

    def find(node: tuple[str, str]) -> tuple[str, str]:
        while parent.get(node, node) != node:
            parent[node] = parent.get(parent[node], parent[node])
            node = parent[node]
        return node

    def union(a: tuple[str, str], b: tuple[str, str]) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    for fk, rec in by_sha.items():
        fn = ("file", fk)
        parent.setdefault(fn, fn)
        for mk in sha_mks.get(fk, ()):
            mn = ("match", mk)
            parent.setdefault(mn, mn)
            union(fn, mn)

    comp_recs: dict[tuple[str, str], list[dict]] = defaultdict(list)
    comp_pins: dict[tuple[str, str], set[str]] = defaultdict(set)
    for fk, rec in by_sha.items():
        root = find(("file", fk))
        comp_recs[root].append(rec)
        if fk in pinned_file:
            comp_pins[root].add(pinned_file[fk])
        for mk in sha_mks.get(fk, ()):
            if mk in pinned_match:
                comp_pins[root].add(pinned_match[mk])

    rng = random.Random(args.seed)
    unpinned_roots: list[tuple[str, str]] = []
    comp_split: dict[tuple[str, str], str] = {}
    for root in sorted(comp_recs):
        pins = comp_pins.get(root)
        if pins:
            if "test" in pins:
                comp_split[root] = "test"
            elif "val" in pins:
                comp_split[root] = "val"
            else:
                comp_split[root] = "train"
        else:
            unpinned_roots.append(root)

    rng.shuffle(unpinned_roots)
    n_u = len(unpinned_roots)
    n_val = round(0.1 * n_u)
    n_test = round(0.1 * n_u)
    for i, root in enumerate(unpinned_roots):
        if i < n_val:
            comp_split[root] = "val"
        elif i < n_val + n_test:
            comp_split[root] = "test"
        else:
            comp_split[root] = "train"

    # 4. 优先级分层抽样 100% 保留冠军页 多语言繁英页 稀有比例页 与全部 XP 页
    sum_by_split: dict[str, list[dict]] = defaultdict(list)
    xp_by_split: dict[str, list[dict]] = defaultdict(list)
    for root, recs in comp_recs.items():
        sp = comp_split[root]
        for r in recs:
            r_copy = {**r, "split": sp}
            if r["event"] == "xp":
                xp_by_split[sp].append(r_copy)
            else:
                sum_by_split[sp].append(r_copy)

    def _prio_select(items: list[dict], limit: int) -> list[dict]:
        if limit <= 0 or len(items) <= limit:
            return items
        champ_or_rare = []
        multi_lang = []
        rest = []
        for r in items:
            ans = r["answers"] or {}
            if ans.get("placement") == 1 or r["aspect"] in ("4:3-bars", "21:9", "16:11", "5:4") or (r["confirmed"] and ans.get("placement") is None):
                champ_or_rare.append(r)
            elif r["lang"] in ("zh-TW", "en"):
                multi_lang.append(r)
            else:
                rest.append(r)
        rng.shuffle(champ_or_rare)
        rng.shuffle(multi_lang)
        rng.shuffle(rest)
        picked = champ_or_rare + multi_lang + rest
        return picked[:limit]

    selected_summary = (
        _prio_select(sum_by_split["train"], int(args.max_summary * 0.78))
        + _prio_select(sum_by_split["val"], int(args.max_summary * 0.11))
        + _prio_select(sum_by_split["test"], int(args.max_summary * 0.11))
    )
    selected_xp = (
        _prio_select(xp_by_split["train"], int(args.max_xp * 0.80))
        + _prio_select(xp_by_split["val"], int(args.max_xp * 0.10))
        + _prio_select(xp_by_split["test"], int(args.max_xp * 0.10))
    )

    # 5. 实际裁切并落盘
    rows_by_split: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
    cat_counts: dict[str, Counter] = {s: Counter() for s in ("train", "val", "test")}

    for rec in selected_summary:
        img = read_bgr(pool_root / rec["file"])
        if img is None:
            continue
        sp = rec["split"]
        mined = mine_from_summary(img, rec, rng)
        for idx, (cat, fld, ctc_m, crop_bgr) in enumerate(mined):
            rel = f"crops/{sp}/{cat}/{rec['id']}_{idx}.png"
            abs_p = out_dir / rel
            write_png(abs_p, crop_bgr)
            rows_by_split[sp].append(
                {
                    "id": f"rneg_{rec['id']}_{idx}",
                    "source_id": rec["id"],
                    "file_key": rec["file_key"],
                    "match_key": rec["match_key"],
                    "field": fld,
                    "text": "",
                    "crop": str(abs_p.resolve()),
                    "domain": "real_neg",
                    "neg_category": cat,
                    "aspect": rec["aspect"],
                    "lang": rec["lang"],
                    "valid_label": 0.0,
                    "ctc_mask": float(ctc_m),
                    "split": sp,
                }
            )
            cat_counts[sp][cat] += 1

    for rec in selected_xp:
        img = read_bgr(pool_root / rec["file"])
        if img is None:
            continue
        sp = rec["split"]
        mined = mine_from_xp(img, rec, rng)
        for idx, (cat, fld, ctc_m, crop_bgr) in enumerate(mined):
            rel = f"crops/{sp}/{cat}/xp_{rec['id']}_{idx}.png"
            abs_p = out_dir / rel
            write_png(abs_p, crop_bgr)
            rows_by_split[sp].append(
                {
                    "id": f"rneg_xp_{rec['id']}_{idx}",
                    "source_id": rec["id"],
                    "file_key": rec["file_key"],
                    "match_key": rec["match_key"],
                    "field": fld,
                    "text": "",
                    "crop": str(abs_p.resolve()),
                    "domain": "real_neg",
                    "neg_category": cat,
                    "aspect": rec["aspect"],
                    "lang": rec["lang"],
                    "valid_label": 0.0,
                    "ctc_mask": float(ctc_m),
                    "split": sp,
                }
            )
            cat_counts[sp][cat] += 1

    # 6. 严格三向零泄漏硬断言 既查负样本内部交叉 又查与正样本 val test 的交叉
    neg_files: dict[str, set[str]] = {s: set() for s in ("train", "val", "test")}
    neg_matches: dict[str, set[str]] = {s: set() for s in ("train", "val", "test")}
    for sp, rlist in rows_by_split.items():
        for r in rlist:
            neg_files[sp].add(r["file_key"])
            if r["match_key"] and r["match_key"] != r["file_key"]:
                neg_matches[sp].add(r["match_key"])
        write_jsonl(out_dir / f"{sp}_real_neg.jsonl", rlist)

    overlaps = {
        "neg_train_val_files": len(neg_files["train"] & neg_files["val"]),
        "neg_train_test_files": len(neg_files["train"] & neg_files["test"]),
        "neg_val_test_files": len(neg_files["val"] & neg_files["test"]),
        "neg_train_val_matches": len(neg_matches["train"] & neg_matches["val"]),
        "neg_train_test_matches": len(neg_matches["train"] & neg_matches["test"]),
        "neg_val_test_matches": len(neg_matches["val"] & neg_matches["test"]),
        "neg_train_vs_pos_val_files": len(neg_files["train"] & pos_split_files["val"]),
        "neg_train_vs_pos_test_files": len(neg_files["train"] & pos_split_files["test"]),
        "neg_train_vs_pos_val_matches": len(neg_matches["train"] & pos_split_matches["val"]),
        "neg_train_vs_pos_test_matches": len(neg_matches["train"] & pos_split_matches["test"]),
    }
    if any(overlaps.values()):
        raise RuntimeError(f"Real negative split leakage detected: {overlaps}")

    summary = {
        "overlaps": overlaps,
        "counts": {
            sp: {"total": len(rows_by_split[sp]), "by_category": dict(cat_counts[sp])}
            for sp in ("train", "val", "test")
        },
    }
    (out_dir / "real_neg_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
