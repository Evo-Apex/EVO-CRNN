#!/usr/bin/env python3
"""Zero-leakage real-glyph cut-and-paste synthetic HUD crop generator.

Extracts anti-aliased real Apex HUD digit/symbol alpha glyphs strictly from the
designated source split (train.jsonl for training synthesis; a disjoint split for
stress_2digit evaluation) and composites realistic 2-digit kills/assists/participation,
colorblind equiluminant palettes, red-panel dark-text, and long-tail numeric crops.
"""

from __future__ import annotations

import argparse
import collections
import json
import random
from pathlib import Path

import cv2
import numpy as np

from model.preprocess_crop import _bg_color_dist_plane

FIELD_SIZES: dict[str, tuple[int, int]] = {
    "remaining_squads": (46, 31),
    "players": (38, 31),
    "kills": (40, 34),
    "assists": (33, 35),
    "participation": (42, 38),
    "damage": (93, 37),
    "rp_delta": (49, 29),
}

# Realistic Apex HUD (bg_bgr, fg_bgr, name) palettes including normal, red-alert,
# light-panel, and equiluminant colorblind modes.
HUD_PALETTES: list[tuple[tuple[int, int, int], tuple[int, int, int], str]] = [
    ((58, 56, 62), (242, 242, 244), "dark_gray_white"),
    ((82, 80, 86), (246, 246, 248), "mid_gray_white"),
    ((228, 226, 228), (24, 24, 26), "light_panel_black"),
    ((34, 34, 212), (246, 246, 248), "red_panel_white"),
    ((32, 32, 220), (18, 18, 20), "red_panel_black"),
    ((142, 132, 242), (22, 20, 24), "coral_panel_black"),
    ((74, 72, 78), (52, 54, 208), "eq_gray_red"),
    ((92, 90, 96), (146, 62, 216), "eq_gray_magenta"),
    ((78, 76, 82), (218, 108, 48), "eq_gray_blue_cb"),
    ((84, 82, 86), (52, 198, 212), "eq_gray_yellow_cb"),
    ((64, 74, 62), (46, 178, 86), "eq_gray_green_cb"),
    ((188, 128, 46), (245, 246, 248), "blue_panel_white"),
    ((48, 148, 56), (246, 248, 246), "green_panel_white"),
    ((205, 86, 156), (24, 22, 26), "purple_panel_black"),
]


def read_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _extract_glyphs_from_crop(bgr: np.ndarray, text: str) -> list[tuple[str, np.ndarray]]:
    """Segment per-character soft alpha masks when CC count matches len(text) cleanly."""
    if not text:
        return []
    h, w = bgr.shape[:2]
    if h < 16 or w < 16:
        return []

    dist = _bg_color_dist_plane(bgr)
    p99 = float(np.percentile(dist, 99))
    if p99 < 42.0:
        return []
    # Normalize distance to [0, 1] soft alpha
    lo = float(np.percentile(dist, 15))
    alpha = np.clip((dist - lo) / max(p99 - lo, 25.0), 0.0, 1.0)
    binary = (alpha >= 0.42).astype(np.uint8)

    # Ignore extreme right-edge diagonal stripe on stats crops when finding 1-char glyphs
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    comps: list[tuple[int, int, int, int, int, int]] = []
    for cid in range(1, n_labels):
        x, y, cw, ch, area = [int(v) for v in stats[cid]]
        min_area = 4 if text == "?" else 12
        if area < min_area:
            continue
        # Reject components touching the far right panel edge (slashes/adjacent icons)
        if x + cw >= w - 1 and len(text) == 1 and x > w * 0.45:
            continue
        # Reject tall thin borders or tiny specks
        if ch < max(5, int(h * 0.16)):
            # '+' and '-' and '?' bottom dot can be shorter
            if not any(ch_sym in text for ch_sym in ("+", "-", "?")):
                continue
        if cw > int(w * 0.85) and len(text) > 1:
            continue
        if y <= 0 and y + ch >= h - 1 and cw < 4:
            continue
        comps.append((x, y, cw, ch, area, cid))

    # For '?' which has 2 vertically stacked components (top curve + bottom dot), merge overlapping x
    if text == "?":
        if len(comps) < 2:
            return []
        comps.sort(key=lambda c: c[0])
        merged = [comps[0]]
        for c in comps[1:]:
            px, py, pcw, pch, pa, pcid = merged[-1]
            if c[0] <= px + pcw + 2 and abs((c[0] + c[2] / 2) - (px + pcw / 2)) <= 6:
                nx = min(px, c[0])
                ny = min(py, c[1])
                nx2 = max(px + pcw, c[0] + c[2])
                ny2 = max(py + pch, c[1] + c[3])
                merged[-1] = (nx, ny, nx2 - nx, ny2 - ny, pa + c[4], -1)
            else:
                merged.append(c)
        # Ensure merged '?' actually combined top curve + bottom dot (cid == -1)
        comps = [c for c in merged if c[5] == -1]

    if len(comps) != len(text):
        return []
    comps.sort(key=lambda c: c[0])

    # Validate geometry per character
    out: list[tuple[str, np.ndarray]] = []
    for ch_sym, (x, y, cw, ch, area, cid) in zip(text, comps):
        if ch_sym == "-":
            if ch > int(h * 0.45) or cw < 4 or cw > 18:
                return []
        elif ch_sym == "+":
            if ch < 7 or ch > int(h * 0.75) or cw < 7 or cw > 18:
                return []
        elif ch_sym == "1":
            if ch < int(h * 0.45) or ch > int(h * 0.92) or cw < 3 or cw > 16:
                return []
        else:
            if ch < int(h * 0.45) or ch > int(h * 0.92) or cw < 7 or cw > 22:
                return []
        x1 = max(0, x - 1)
        y1 = max(0, y - 1)
        x2 = min(w, x + cw + 1)
        y2 = min(h, y + ch + 1)
        patch = alpha[y1:y2, x1:x2].copy()
        if cid > 0:
            # Softly mask out pixels belonging to other components while keeping 1px anti-aliasing halo
            other = ((labels[y1:y2, x1:x2] > 0) & (labels[y1:y2, x1:x2] != cid)).astype(np.uint8)
            other = cv2.dilate(other, np.ones((2, 2), np.uint8), iterations=1)
            patch *= (1.0 - other.astype(np.float32))
        if float(patch.max()) < 0.75:
            return []
        # Tightly trim blank margin around active ink so adjacent glyphs align on a clean shared baseline
        ys, xs = np.where(patch >= 0.35)
        if len(ys) == 0 or len(xs) == 0:
            return []
        py1 = max(0, int(ys.min()) - 1)
        py2 = min(patch.shape[0], int(ys.max()) + 2)
        px1 = max(0, int(xs.min()) - 1)
        px2 = min(patch.shape[1], int(xs.max()) + 2)
        patch = patch[py1:py2, px1:px2]
        out.append((ch_sym, (np.clip(patch, 0.0, 1.0) * 255.0).astype(np.uint8)))
    return out


def build_glyph_bank(
    manifest_path: Path,
    data_root: Path,
    max_per_char: int = 80,
    seed: int = 42,
) -> dict[str, list[np.ndarray]]:
    rng = random.Random(seed)
    rows = read_jsonl(manifest_path)
    rng.shuffle(rows)
    bank: dict[str, list[np.ndarray]] = collections.defaultdict(list)
    for row in rows:
        if all(len(bank[c]) >= max_per_char for c in "0123456789+-?"):
            break
        text = row["text"]
        # Skip rows whose characters are already full
        if all(len(bank[c]) >= max_per_char for c in text):
            continue
        bgr = cv2.imread(str(data_root / row["crop"]), cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        extracted = _extract_glyphs_from_crop(bgr, text)
        for ch_sym, patch in extracted:
            if len(bank[ch_sym]) < max_per_char:
                bank[ch_sym].append(patch)
    return dict(bank)


def _render_panel_bg(
    w: int,
    h: int,
    bg_bgr: tuple[int, int, int],
    rng: random.Random,
    field: str,
) -> np.ndarray:
    canvas = np.empty((h, w, 3), dtype=np.float32)
    base = np.array(bg_bgr, dtype=np.float32) + np.array(
        [rng.uniform(-16, 16), rng.uniform(-16, 16), rng.uniform(-16, 16)], dtype=np.float32
    )
    base = np.clip(base, 8.0, 245.0)
    canvas[:, :] = base

    # Subtle diagonal HUD dot-matrix / halftone pattern
    if rng.random() < 0.55:
        yy, xx = np.mgrid[0:h, 0:w]
        dot_mask = (((xx + yy) % 4 == 0) & ((xx - yy) % 4 == 0)).astype(np.float32)
        strength = rng.uniform(4.0, 18.0) * (1.0 if base.mean() < 150 else -1.0)
        canvas += dot_mask[:, :, None] * strength

    # Subtle horizontal or vertical translucency gradient
    if rng.random() < 0.65:
        gx = np.linspace(rng.uniform(-14, 14), rng.uniform(-14, 14), w, dtype=np.float32)[None, :, None]
        gy = np.linspace(rng.uniform(-10, 10), rng.uniform(-10, 10), h, dtype=np.float32)[:, None, None]
        canvas += gx + gy

    # Right-side slanted panel separator & exterior scene tint (common in kills/assists/participation/damage)
    if field in ("kills", "assists", "participation", "damage") and rng.random() < 0.72:
        # Slanted edge roughly x = x_bot + slope * (h - y)
        if field == "damage":
            x_bot = rng.randint(int(w * 0.58), int(w * 0.88))
        elif field == "assists":
            x_bot = rng.randint(int(w * 0.76), int(w * 0.96))
        else:
            x_bot = rng.randint(int(w * 0.68), int(w * 0.92))
        slope = rng.uniform(0.32, 0.50)
        yy, xx = np.mgrid[0:h, 0:w]
        edge_x = x_bot + slope * (h - 1 - yy)
        outside = xx > edge_x
        ext_color = np.array(
            [rng.uniform(25, 225), rng.uniform(25, 225), rng.uniform(25, 225)], dtype=np.float32
        )
        canvas[outside] = ext_color
        # Bright or dark 1.5px diagonal border line (the exact artifact PaddleOCR misreads as '7' or '/')
        border_band = np.abs(xx - edge_x) <= rng.uniform(0.9, 1.7)
        line_val = rng.uniform(140, 235) if rng.random() < 0.7 else rng.uniform(20, 70)
        canvas[border_band] = 0.5 * canvas[border_band] + 0.5 * line_val

    # Occasional faint translucent background bleed (mimicking '148' style faint scene artifact)
    if rng.random() < 0.18:
        rx = rng.randint(0, max(0, w - 8))
        ry = rng.randint(0, max(0, h - 8))
        rw = rng.randint(4, max(5, w // 3))
        rh = rng.randint(4, max(5, h // 2))
        delta = rng.uniform(-22.0, 22.0)
        canvas[ry : ry + rh, rx : rx + rw] += delta

    return np.clip(canvas, 0.0, 255.0)


def composite_crop(
    field: str,
    text: str,
    glyph_bank: dict[str, list[np.ndarray]],
    rng: random.Random,
    force_colorblind: bool = False,
) -> np.ndarray:
    w, h = FIELD_SIZES[field]
    if force_colorblind:
        cb_palettes = [p for p in HUD_PALETTES if "eq_" in p[2] or "red_panel" in p[2] or "purple_" in p[2]]
        bg_bgr, fg_bgr, _ = rng.choice(cb_palettes)
    else:
        bg_bgr, fg_bgr, _ = rng.choice(HUD_PALETTES)

    canvas = _render_panel_bg(w, h, bg_bgr, rng, field)
    fg = np.array(fg_bgr, dtype=np.float32) + np.array(
        [rng.uniform(-14, 14), rng.uniform(-14, 14), rng.uniform(-14, 14)], dtype=np.float32
    )
    fg = np.clip(fg, 5.0, 255.0)

    # Pick real glyphs for each character
    raw_glyphs = [rng.choice(glyph_bank[ch]) for ch in text]

    # Target glyph height matching real Apex HUD proportions
    base_h = int(round(h * rng.uniform(0.56, 0.68)))
    if field == "rp_delta":
        base_h = int(round(h * rng.uniform(0.58, 0.72)))
    elif field == "participation":
        base_h = int(round(h * rng.uniform(0.50, 0.62)))

    # Scale each glyph cleanly to a shared cap-height so adjacent digits never wobble
    scaled: list[tuple[str, np.ndarray]] = []
    for ch, g in zip(text, raw_glyphs):
        gh, gw = g.shape[:2]
        if ch == "-":
            th = max(3, int(round(base_h * rng.uniform(0.18, 0.23))))
            tw = max(5, int(round(gw * (base_h / max(gh * 4.2, 1.0)))))
            tw = min(max(tw, 6), 11)
        elif ch == "+":
            th = max(7, int(round(base_h * rng.uniform(0.52, 0.62))))
            tw = th
        else:
            th = max(10, base_h)
            tw = max(4, int(round(gw * th / max(gh, 1))))
        patch = cv2.resize(g, (tw, th), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
        scaled.append((ch, patch))

    spacing = rng.randint(1, 2)
    total_w = sum(p.shape[1] for _, p in scaled) + spacing * max(0, len(scaled) - 1)

    # Fit inside crop width safely (for tight 2-digit assists=33px, compress slightly if needed)
    max_text_w = w - 4
    if total_w > max_text_w:
        shrink = max_text_w / float(total_w)
        shrunk: list[tuple[str, np.ndarray]] = []
        for ch, p in scaled:
            nw = max(3, int(round(p.shape[1] * shrink)))
            shrunk.append((ch, cv2.resize(p, (nw, p.shape[0]), interpolation=cv2.INTER_AREA)))
        scaled = shrunk
        spacing = 1
        total_w = sum(p.shape[1] for _, p in scaled) + spacing * max(0, len(scaled) - 1)

    # Field-realistic horizontal alignment
    if field in ("kills", "assists", "participation", "damage"):
        x_cursor = rng.randint(1, max(1, min(6, w - total_w - 1)))
    elif field == "rp_delta":
        x_cursor = max(1, w - total_w - rng.randint(2, 6))
    else:
        x_cursor = max(1, (w - total_w) // 2 + rng.randint(-3, 3))

    # Shared horizontal baseline for all digits; '+' and '-' vertically centered on digit midline
    cy = h // 2 + rng.randint(-2, 2)
    baseline_y = min(h - 1, cy + base_h // 2)
    midline_y = baseline_y - base_h // 2
    for ch, patch in scaled:
        ph, pw = patch.shape[:2]
        if ch in ("+", "-"):
            y1 = max(0, min(h - ph, midline_y - ph // 2))
        else:
            y1 = max(0, min(h - ph, baseline_y - ph))
        x1 = max(0, min(w - pw, x_cursor))
        x2 = min(w, x1 + pw)
        y2 = min(h, y1 + ph)
        a = patch[: y2 - y1, : x2 - x1, None]
        canvas[y1:y2, x1:x2] = canvas[y1:y2, x1:x2] * (1.0 - a) + fg * a
        x_cursor += pw + spacing

    out = np.clip(canvas, 0.0, 255.0).astype(np.uint8)

    # Simulate low-res 4:3-stretch (439x68 -> 585x120) downsample-upsample softness & compression
    if rng.random() < 0.35:
        scale_down = rng.uniform(0.62, 0.85)
        small = cv2.resize(
            out,
            (max(8, int(round(w * scale_down))), max(8, int(round(h * scale_down)))),
            interpolation=cv2.INTER_AREA,
        )
        out = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    if rng.random() < 0.30:
        q = rng.randint(58, 92)
        ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, q])
        if ok:
            dec = cv2.imdecode(buf, cv2.IMREAD_COLOR)
            if dec is not None:
                out = dec
    return out


def sample_label_spec(rng: random.Random, mode: str) -> tuple[str, str, bool]:
    """Return (field, text, force_colorblind)."""
    if mode == "stress_2digit":
        field = rng.choice(("kills", "assists", "participation"))
        # Cover all 2-digit numbers 10..35 with extra weight on tricky repeated digits
        if rng.random() < 0.35:
            text = rng.choice(("10", "11", "12", "13", "14", "15", "16", "17", "18", "19", "20", "21", "22", "25", "30"))
        else:
            text = str(rng.randint(10, 35 if field != "assists" else 25))
        return field, text, (rng.random() < 0.45)

    r = rng.random()
    if r < 0.55:
        # Targeted 2-digit kills / assists / participation
        field = rng.choice(("kills", "assists", "participation"))
        if rng.random() < 0.30:
            text = rng.choice(("10", "11", "12", "15", "17", "18", "20", "21", "22", "24", "28"))
        else:
            text = str(rng.randint(10, 35 if field != "assists" else 25))
        return field, text, (rng.random() < 0.40)
    if r < 0.78:
        # Colorblind / equiluminant rp_delta & players '?'
        if rng.random() < 0.70:
            field = "rp_delta"
            k = rng.random()
            if k < 0.08:
                text = "0"
            elif k < 0.55:
                text = f"-{rng.randint(1, 145)}"
            else:
                text = f"+{rng.randint(1, 650)}"
            return field, text, True
        field = "players"
        text = "?" if rng.random() < 0.30 else str(rng.randint(1, 60))
        return field, text, True
    if r < 0.90:
        # High damage (1000..5999 + rare 5-digit)
        field = "damage"
        if rng.random() < 0.12:
            text = str(rng.randint(10000, 55000))
        elif rng.random() < 0.70:
            text = str(rng.randint(1000, 5999))
        else:
            text = str(rng.randint(10, 999))
        return field, text, (rng.random() < 0.35)
    # Remaining squads + 1-digit K/A/P in hard colorblind palettes
    field = rng.choice(("remaining_squads", "kills", "assists", "participation"))
    if field == "remaining_squads":
        text = str(rng.randint(1, 20))
    else:
        text = str(rng.randint(0, 9))
    return field, text, True


def render_preview(rows: list[dict], out_dir: Path, preview_path: Path, max_items: int = 48) -> None:
    items = rows[:max_items]
    cols, cw, ch, gap, hh = 6, 220, 78, 4, 28
    nrows = max(1, (len(items) + cols - 1) // cols)
    canvas = np.full((hh + nrows * (ch + gap) + gap, cols * (cw + gap) + gap, 3), 246, dtype=np.uint8)
    cv2.putText(canvas, f"Synthetic HUD preview ({len(items)} of {len(rows)})", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (20, 20, 20), 1, cv2.LINE_AA)
    for idx, row in enumerate(items):
        cell = np.full((ch, cw, 3), 238, dtype=np.uint8)
        cv2.rectangle(cell, (0, 0), (cw - 1, ch - 1), (180, 180, 180), 1)
        im = cv2.imread(str(out_dir / row["crop"]), cv2.IMREAD_COLOR)
        if im is not None:
            ih, iw = im.shape[:2]
            sc = min(115 / iw, 56 / ih, 2.2)
            sh = cv2.resize(im, (max(1, int(iw * sc)), max(1, int(ih * sc))), interpolation=cv2.INTER_NEAREST)
            ox = 6 + (115 - sh.shape[1]) // 2
            oy = 10 + (56 - sh.shape[0]) // 2
            cell[oy : oy + sh.shape[0], ox : ox + sh.shape[1]] = sh
        cv2.putText(cell, row["field"][:10], (126, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (60, 60, 60), 1, cv2.LINE_AA)
        cv2.putText(cell, row["text"], (126, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (20, 90, 200), 2, cv2.LINE_AA)
        x = gap + (idx % cols) * (cw + gap)
        y = hh + (idx // cols) * (ch + gap)
        canvas[y : y + ch, x : x + cw] = cell
    cv2.imwrite(str(preview_path), canvas, [cv2.IMWRITE_JPEG_QUALITY, 93])


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-manifest", type=Path, required=True, help="Source split JSONL to extract real glyphs from")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--manifest-name", default="synth_train.jsonl")
    parser.add_argument("--count", type=int, default=3000)
    parser.add_argument("--mode", choices=("train_longtail", "stress_2digit"), default="train_longtail")
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()

    out_dir = args.output_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    bank = build_glyph_bank(args.source_manifest.expanduser().resolve(), args.data_root.expanduser().resolve(), seed=args.seed)
    required_chars = "0123456789" if args.mode == "stress_2digit" else "0123456789+-?"
    missing = [ch for ch in required_chars if not bank.get(ch)]
    if missing:
        raise RuntimeError(f"Failed to extract glyphs for characters: {missing}")

    rng = random.Random(args.seed)
    rows: list[dict] = []
    field_counts = collections.Counter()
    for i in range(args.count):
        field, text, force_cb = sample_label_spec(rng, args.mode)
        img = composite_crop(field, text, bank, rng, force_colorblind=force_cb)
        rel = f"crops/{field}/synth_{args.mode}_{i:05d}.png"
        dst = out_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(dst), img)
        field_counts[field] += 1
        rows.append(
            {
                "id": f"synth_{args.mode}_{i:05d}",
                "field": field,
                "crop": rel,
                "text": text,
                "verified": True,
                "annotation_source": f"real_glyph_synth:{args.mode}",
                "width": int(img.shape[1]),
                "height": int(img.shape[0]),
            }
        )

    manifest_out = out_dir / args.manifest_name
    with manifest_out.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    preview_path = out_dir / f"preview_{args.mode}.jpg"
    render_preview(rows, out_dir, preview_path)
    summary = {
        "mode": args.mode,
        "source_manifest": str(args.source_manifest),
        "count": len(rows),
        "glyph_bank_counts": {k: len(v) for k, v in sorted(bank.items())},
        "fields": dict(sorted(field_counts.items())),
        "manifest": str(manifest_out),
        "preview": str(preview_path),
    }
    (out_dir / f"summary_{args.mode}.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
