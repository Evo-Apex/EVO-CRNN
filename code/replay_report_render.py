"""多局赛后复盘渲染模块 纯标准库生成内联 SVG 走势图 Markdown 与独立 HTML 报告"""

from __future__ import annotations

import html as html_lib
from typing import Any, Sequence

DEFENSE_LABELS: dict[str, str] = {
    "L1": "轻度消耗",
    "L2": "单人碎甲",
    "L3": "多人碎甲",
    "L4": "己方减员",
}


def _fmt_pct(rate: float | None) -> str:
    if rate is None:
        return "—"
    return f"{round(float(rate) * 100)}%"


def _fmt_ratio(val: float | None) -> str:
    if val is None:
        return "—"
    return f"{float(val):.2f}×"


def _fmt_num(val: float | int | None, digits: int = 0) -> str:
    if val is None:
        return "—"
    if digits <= 0:
        return str(int(round(float(val))))
    return f"{float(val):.{digits}f}"


def _short_x_label(row: dict[str, Any], idx: int) -> str:
    when = str(row.get("when") or "").strip()
    if len(when) >= 5 and "-" in when[:5]:
        return when[:5]
    return f"#{idx + 1}"


_TREND_TOOLTIP_JS = """(function () {
  var wraps = document.querySelectorAll('.rrep-svg-wrap');
  for (var i = 0; i < wraps.length; i++) bind(wraps[i]);
  function bind(wrap) {
    var tip = wrap.querySelector('.rrep-tooltip');
    var line = wrap.querySelector('.rrep-crosshair');
    var svg = wrap.querySelector('svg');
    if (!tip || !line || !svg) return;
    var active = null;
    function hide() {
      if (active) { active.classList.remove('is-active'); active = null; }
      line.style.display = 'none';
      tip.hidden = true;
    }
    function show(hit, clientY) {
      if (active && active !== hit) active.classList.remove('is-active');
      active = hit;
      active.classList.add('is-active');
      var xVal = parseFloat(hit.getAttribute('data-x') || '0');
      line.setAttribute('x1', String(xVal));
      line.setAttribute('x2', String(xVal));
      line.style.display = '';
      while (tip.firstChild) tip.removeChild(tip.firstChild);
      var head = document.createElement('div');
      head.className = 'rrep-tooltip-head';
      head.textContent = hit.getAttribute('data-head') || '';
      tip.appendChild(head);
      var rows = (hit.getAttribute('data-lines') || '').split('|');
      for (var j = 0; j < rows.length; j++) {
        if (!rows[j]) continue;
        var row = document.createElement('div');
        row.className = 'rrep-tooltip-row';
        row.textContent = rows[j];
        tip.appendChild(row);
      }
      tip.hidden = false;
      var wr = wrap.getBoundingClientRect();
      var sr = svg.getBoundingClientRect();
      var vb = svg.viewBox && svg.viewBox.baseVal;
      var scaleX = vb && vb.width ? sr.width / vb.width : 1;
      var px = (sr.left - wr.left) + xVal * scaleX;
      var tw = tip.offsetWidth;
      var th = tip.offsetHeight;
      var left = px + 12;
      if (left + tw > wr.width - 4) left = px - tw - 12;
      if (left < 4) left = 4;
      var top = typeof clientY === 'number' ? clientY - wr.top - th - 10 : 8;
      if (top < 4) top = typeof clientY === 'number' ? Math.min(wr.height - th - 4, clientY - wr.top + 14) : 8;
      if (top < 4) top = 4;
      tip.style.left = Math.round(left) + 'px';
      tip.style.top = Math.round(top) + 'px';
    }
    wrap.addEventListener('pointermove', function (e) {
      var hit = e.target && e.target.closest ? e.target.closest('.rrep-hit') : null;
      if (!hit || !wrap.contains(hit)) { hide(); return; }
      show(hit, e.clientY);
    });
    wrap.addEventListener('pointerleave', hide);
    wrap.addEventListener('focusin', function (e) {
      var hit = e.target && e.target.closest ? e.target.closest('.rrep-hit') : null;
      if (hit && wrap.contains(hit)) show(hit, null);
    });
    wrap.addEventListener('blur', hide, true);
    wrap.addEventListener('keydown', function (e) {
      if (e.key === 'Escape') hide();
    });
  }
})();"""


def _svg_hover_head(row: dict[str, Any]) -> str:
    parts = [
        str(row.get("when") or "").strip(),
        str(row.get("map_label") or "").strip(),
        str(row.get("legend") or "").strip(),
    ]
    return " · ".join(p for p in parts if p)


def _polyline_pts(points: Sequence[tuple[float, float]]) -> str:
    return " ".join(f"{x:.1f},{y:.1f}" for x, y in points)


def _render_damage_svg(chrono: Sequence[dict[str, Any]]) -> str:
    """绘制伤害柱状图 5 局滚动均线与换血比副轴折线"""
    esc = html_lib.escape
    w, h = 560, 190
    pad_l, pad_r, pad_t, pad_b = 44, 42, 28, 28
    plot_w = w - pad_l - pad_r
    plot_h = h - pad_t - pad_b
    n = len(chrono)

    dmgs: list[float | None] = [
        float(r["damage"]) if isinstance(r.get("damage"), (int, float)) else None
        for r in chrono
    ]
    trades: list[float | None] = [
        float(r["trade_ratio"]) if isinstance(r.get("trade_ratio"), (int, float)) else None
        for r in chrono
    ]
    max_dmg = max((d for d in dmgs if d is not None), default=0.0)
    dmg_ceil = max(400.0, float(int((max_dmg * 1.18 + 99) // 100) * 100))
    max_tr = max((t for t in trades if t is not None), default=1.5)
    tr_ceil = max(2.0, round(max_tr * 1.2 + 0.25, 1))

    step = plot_w / max(1, n)
    bar_w = max(4.0, min(26.0, step * 0.56))

    parts: list[str] = [
        f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="多局伤害与换血比走势图" class="rrep-svg">',
        '<title>多局伤害 5 局滚动均线与换血比走势</title>',
    ]

    # 水平网格与左右纵轴刻度
    for frac in (0.0, 0.5, 1.0):
        y = pad_t + plot_h * (1.0 - frac)
        parts.append(
            f'<line x1="{pad_l}" y1="{y:.1f}" x2="{w - pad_r}" y2="{y:.1f}" '
            'stroke="currentColor" stroke-opacity="0.12" stroke-width="1"/>'
        )
        d_lbl = int(round(dmg_ceil * frac))
        t_lbl = tr_ceil * frac
        parts.append(
            f'<text x="{pad_l - 6}" y="{y + 3.5:.1f}" text-anchor="end" '
            f'class="rrep-svg-label" fill="currentColor" fill-opacity="0.62" font-size="10">{d_lbl}</text>'
        )
        parts.append(
            f'<text x="{w - pad_r + 6}" y="{y + 3.5:.1f}" text-anchor="start" '
            f'class="rrep-svg-label" fill="#34d399" fill-opacity="0.88" font-size="10">{t_lbl:.1f}×</text>'
        )

    # 顶部图例
    parts.extend([
        f'<rect x="{pad_l}" y="8" width="9" height="9" rx="2" fill="#60a5fa" fill-opacity="0.48"/>',
        f'<text x="{pad_l + 13}" y="16" class="rrep-svg-label" fill="currentColor" fill-opacity="0.72" font-size="10">单局伤害</text>',
        f'<line x1="{pad_l + 72}" y1="12.5" x2="{pad_l + 88}" y2="12.5" stroke="#38bdf8" stroke-width="2.2"/>',
        f'<text x="{pad_l + 92}" y="16" class="rrep-svg-label" fill="currentColor" fill-opacity="0.72" font-size="10">5 局均值</text>',
        f'<line x1="{pad_l + 150}" y1="12.5" x2="{pad_l + 166}" y2="12.5" stroke="#34d399" stroke-width="1.9" stroke-dasharray="4 2"/>',
        f'<text x="{pad_l + 170}" y="16" class="rrep-svg-label" fill="currentColor" fill-opacity="0.72" font-size="10">换血比 右轴</text>',
    ])

    roll_pts: list[tuple[float, float]] = []
    trade_pts: list[tuple[float, float]] = []
    hit_rects: list[str] = []
    label_stride = max(1, (n + 5) // 6)

    for i, row in enumerate(chrono):
        cx = pad_l + step * (i + 0.5)
        hit_x = pad_l + step * i
        d = dmgs[i]
        if d is not None:
            bh = max(1.0, (d / dmg_ceil) * plot_h)
            by = pad_t + plot_h - bh
            parts.append(
                f'<rect x="{cx - bar_w / 2:.1f}" y="{by:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" '
                'rx="2" fill="#60a5fa" fill-opacity="0.38" stroke="#60a5fa" stroke-opacity="0.72" stroke-width="0.8"/>'
            )

        # 5 局滚动平均只统计窗口内有伤害样本的对局
        win_vals = [v for v in dmgs[max(0, i - 4): i + 1] if v is not None]
        avg_v: float | None = None
        if win_vals:
            avg_v = sum(win_vals) / len(win_vals)
            ry = pad_t + plot_h - (avg_v / dmg_ceil) * plot_h
            roll_pts.append((cx, ry))

        tr = trades[i]
        if tr is not None:
            ty = pad_t + plot_h - min(1.0, tr / tr_ceil) * plot_h
            trade_pts.append((cx, ty))

        head = _svg_hover_head(row)
        lines = [
            f"单局伤害 {_fmt_num(d)}",
            f"5 局均值 {_fmt_num(avg_v)}",
            f"换血比 {_fmt_ratio(tr)}",
        ]
        lines_attr = "|".join(lines)
        plain_tip = f"{head} " + " ".join(lines) if head else " ".join(lines)
        hit_rects.append(
            f'<rect class="rrep-hit" x="{hit_x:.1f}" y="{pad_t}" width="{step:.1f}" height="{plot_h}" '
            f'fill="transparent" tabindex="0" aria-label="{esc(plain_tip)}" '
            f'data-x="{cx:.1f}" data-head="{esc(head)}" data-lines="{esc(lines_attr)}">'
            f'<title>{esc(plain_tip)}</title></rect>'
        )

        if i == 0 or i == n - 1 or (i % label_stride == 0 and n - 1 - i >= label_stride):
            xlbl = esc(_short_x_label(row, i))
            parts.append(
                f'<text x="{cx:.1f}" y="{h - 9}" text-anchor="middle" '
                f'class="rrep-svg-label" fill="currentColor" fill-opacity="0.58" font-size="10">{xlbl}</text>'
            )

    if len(roll_pts) >= 2:
        parts.append(
            f'<polyline fill="none" stroke="#38bdf8" stroke-width="2.2" stroke-linecap="round" '
            f'stroke-linejoin="round" points="{_polyline_pts(roll_pts)}"/>'
        )
    if len(trade_pts) >= 2:
        parts.append(
            f'<polyline fill="none" stroke="#34d399" stroke-width="1.8" stroke-dasharray="4 2" '
            f'stroke-linecap="round" stroke-linejoin="round" points="{_polyline_pts(trade_pts)}"/>'
        )
    for tx, ty in trade_pts:
        parts.append(f'<circle cx="{tx:.1f}" cy="{ty:.1f}" r="2.4" fill="#34d399"/>')

    # 十字参考线置于数据层上方 透明热区置顶接收悬停
    parts.append(
        f'<line class="rrep-crosshair" x1="0" x2="0" y1="{pad_t}" y2="{pad_t + plot_h}" style="display:none"/>'
    )
    parts.extend(hit_rects)
    parts.append("</svg>")
    return "".join(parts)


def _render_efficiency_svg(chrono: Sequence[dict[str, Any]]) -> str:
    """绘制有效交火率与 L2 以上减员率百分比折线走势"""
    esc = html_lib.escape
    w, h = 560, 190
    pad_l, pad_r, pad_t, pad_b = 44, 18, 28, 28
    plot_w = w - pad_l - pad_r
    plot_h = h - pad_t - pad_b
    n = len(chrono)
    step = plot_w / max(1, n)

    parts: list[str] = [
        f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="有效交火率与 L2 以上减员率走势图" class="rrep-svg">',
        '<title>多局有效交火率与 L2 以上减员率走势</title>',
    ]

    for frac in (0.0, 0.5, 1.0):
        y = pad_t + plot_h * (1.0 - frac)
        parts.append(
            f'<line x1="{pad_l}" y1="{y:.1f}" x2="{w - pad_r}" y2="{y:.1f}" '
            'stroke="currentColor" stroke-opacity="0.12" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{pad_l - 6}" y="{y + 3.5:.1f}" text-anchor="end" '
            f'class="rrep-svg-label" fill="currentColor" fill-opacity="0.62" font-size="10">{int(frac * 100)}%</text>'
        )

    parts.extend([
        f'<line x1="{pad_l}" y1="12.5" x2="{pad_l + 16}" y2="12.5" stroke="#34d399" stroke-width="2.2"/>',
        f'<text x="{pad_l + 20}" y="16" class="rrep-svg-label" fill="currentColor" fill-opacity="0.72" font-size="10">有效交火率</text>',
        f'<line x1="{pad_l + 94}" y1="12.5" x2="{pad_l + 110}" y2="12.5" stroke="#f87171" stroke-width="2.2"/>',
        f'<text x="{pad_l + 114}" y="16" class="rrep-svg-label" fill="currentColor" fill-opacity="0.72" font-size="10">L2+ 减员率</text>',
    ])

    prod_pts: list[tuple[float, float]] = []
    cas_pts: list[tuple[float, float]] = []
    hit_rects: list[str] = []
    label_stride = max(1, (n + 5) // 6)

    for i, row in enumerate(chrono):
        cx = pad_l + step * (i + 0.5)
        hit_x = pad_l + step * i
        pr = row.get("productive_fight_rate")
        pr_val = float(pr) if isinstance(pr, (int, float)) else None
        if pr_val is not None:
            py = pad_t + plot_h * (1.0 - max(0.0, min(1.0, pr_val)))
            prod_pts.append((cx, py))
        cr = row.get("l2plus_casualty_rate")
        cr_val = float(cr) if isinstance(cr, (int, float)) else None
        if cr_val is not None:
            cy = pad_t + plot_h * (1.0 - max(0.0, min(1.0, cr_val)))
            cas_pts.append((cx, cy))
        fights_n = int(row.get("fights_count") or 0)
        head = _svg_hover_head(row)
        lines = [
            f"有效交火率 {_fmt_pct(pr_val)}",
            f"L2+ 减员率 {_fmt_pct(cr_val)}",
            f"交火 {fights_n} 波",
        ]
        lines_attr = "|".join(lines)
        plain_tip = f"{head} " + " ".join(lines) if head else " ".join(lines)
        hit_rects.append(
            f'<rect class="rrep-hit" x="{hit_x:.1f}" y="{pad_t}" width="{step:.1f}" height="{plot_h}" '
            f'fill="transparent" tabindex="0" aria-label="{esc(plain_tip)}" '
            f'data-x="{cx:.1f}" data-head="{esc(head)}" data-lines="{esc(lines_attr)}">'
            f'<title>{esc(plain_tip)}</title></rect>'
        )
        if i == 0 or i == n - 1 or (i % label_stride == 0 and n - 1 - i >= label_stride):
            xlbl = esc(_short_x_label(row, i))
            parts.append(
                f'<text x="{cx:.1f}" y="{h - 9}" text-anchor="middle" '
                f'class="rrep-svg-label" fill="currentColor" fill-opacity="0.58" font-size="10">{xlbl}</text>'
            )

    if len(prod_pts) >= 2:
        parts.append(
            f'<polyline fill="none" stroke="#34d399" stroke-width="2.2" stroke-linecap="round" '
            f'stroke-linejoin="round" points="{_polyline_pts(prod_pts)}"/>'
        )
    if len(cas_pts) >= 2:
        parts.append(
            f'<polyline fill="none" stroke="#f87171" stroke-width="2.2" stroke-linecap="round" '
            f'stroke-linejoin="round" points="{_polyline_pts(cas_pts)}"/>'
        )
    for px, py in prod_pts:
        parts.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="2.8" fill="#34d399"/>')
    for cx_p, cy_p in cas_pts:
        parts.append(f'<circle cx="{cx_p:.1f}" cy="{cy_p:.1f}" r="2.8" fill="#f87171"/>')

    parts.append(
        f'<line class="rrep-crosshair" x1="0" x2="0" y1="{pad_t}" y2="{pad_t + plot_h}" style="display:none"/>'
    )
    parts.extend(hit_rects)
    parts.append("</svg>")
    return "".join(parts)


def _render_trend_svgs(match_rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """按时间正序生成双轨内联 SVG 走势图 样本不足 3 局时如实返回空图"""
    n = len(match_rows or ())
    if n < 3:
        return {
            "damage_svg": None,
            "efficiency_svg": None,
            "sample_count": n,
        }
    chrono = list(reversed(match_rows))
    return {
        "damage_svg": _render_damage_svg(chrono),
        "efficiency_svg": _render_efficiency_svg(chrono),
        "sample_count": n,
    }


def _md_ring_table(title: str, bucket: dict[str, Any], *, is_macro: bool) -> list[str]:
    st_list = bucket.get("strategies") or []
    if not st_list:
        return []
    spec_cnt = int(bucket.get("spectate_rounds") or 0)
    spec_note = f"（含观战队友圈次 {spec_cnt} 圈，个人交战指标已排除观战）" if spec_cnt > 0 else ""
    out: list[str] = [
        f"## {title}（共观测 {bucket.get('total_rounds', 0)} 圈）{spec_note}",
        "",
    ]
    if is_macro:
        out.extend([
            "| 进圈方式 | 圈次 | 占比 | 圈内占比 | 距边均距 | 圈内/外战 | 波均伤 | 换血比 | L2+减员 | 进R3率 | 复活率 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
    else:
        out.extend([
            "| 进圈方式 | 圈次 | 占比 | 圈内占比 | 距边均距 | 圈内/外战 | 波均伤 | 换血比 | L2+重整 | L2+减员 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
    for st in st_list:
        edge_s = f"{st['avg_edge_m']:.0f}m" if st.get("avg_edge_m") is not None else "—"
        base = (
            f"| {st['label']} | {st['count']} | {_fmt_pct(st.get('share'))}"
            f" | {_fmt_pct(st.get('avg_inside_ratio'))} | {edge_s}"
            f" | {st.get('fights_inside', 0)} / {st.get('fights_outside', 0)}"
            f" | {_fmt_num(st.get('avg_fight_damage'))} | {_fmt_ratio(st.get('trade_ratio'))}"
        )
        if is_macro:
            out.append(
                f"{base} | {_fmt_pct(st.get('l2plus_casualty_rate'))}"
                f" | {_fmt_pct(st.get('reach_r3_rate'))} | {_fmt_pct(st.get('respawn_rate'))} |"
            )
        else:
            out.append(
                f"{base} | {_fmt_pct(st.get('l2plus_reset_rate'))}"
                f" | {_fmt_pct(st.get('l2plus_casualty_rate'))} |"
            )
    out.append("")
    return out


def render_report_markdown(report: dict[str, Any]) -> str:
    """将多局复盘聚合报告导出为纯文本 Markdown 零本机路径与隐私字段"""
    meta = report.get("meta") or {}
    ov = report.get("overview") or {}
    dp = report.get("defense_pressure") or {}
    oc = report.get("offense_and_counter") or {}
    cr = oc.get("counter_relief") or {}
    off_c = oc.get("offense_commit") or {}
    rings = report.get("ring_decisions") or {}
    m2m = rings.get("macro_to_micro") or []
    fdurs = report.get("fight_durations") or []
    forms = report.get("formations") or []
    by_map = report.get("by_map") or []
    by_legend = report.get("by_legend") or []
    by_weapon = report.get("by_weapon") or []
    highlights = report.get("highlights_top5") or []
    casualties = report.get("casualties_top5") or []
    insights = report.get("insights") or []
    matches = report.get("matches") or []

    lines: list[str] = [
        f"# Evo 多局复盘总览报告（共 {meta.get('match_count', 0)} 局）",
        "",
        f"- 生成时间：{report.get('generated_at', '')}",
        f"- 数据口径：{meta.get('observability_note', '')}",
    ]
    dr = meta.get("date_range") or []
    if len(dr) == 2:
        lines.append(f"- 时间跨度：{dr[0]} ～ {dr[1]}")
    lines.append("")

    if insights:
        lines.append("## 客观复盘要点")
        for ins in insights:
            lines.append(f"- **{ins.get('title', '')}**：{ins.get('detail', '')}")
        lines.append("")

    lines.extend([
        "## 核心总览",
        "",
        "| 场均伤害 | 整体换血比 | 场均交火 | 单波均伤 | 有效交火率 | 场均击杀 |",
        "|---:|---:|---:|---:|---:|---:|",
        f"| {_fmt_num(ov.get('avg_damage'))} | {_fmt_ratio(ov.get('overall_trade_ratio'))}"
        f" | {_fmt_num(ov.get('avg_fights'), 1)} | {_fmt_num(ov.get('avg_fight_damage'))}"
        f" | {_fmt_pct(ov.get('productive_fight_rate'))} | {_fmt_num(ov.get('avg_kills'), 1)} |",
        "",
    ])

    lines.extend(_md_ring_table("大圈决策分析（R1–R2 布局期）", rings.get("macro") or {}, is_macro=True))
    lines.extend(_md_ring_table("小圈决策分析（R3–R6 压缩与终局期）", rings.get("micro") or {}, is_macro=False))

    if m2m:
        lines.extend([
            "### 大圈向小圈传导对照",
            "",
            "| 大圈主策略 | 局数 | 进 R3 率 | 小圈提前占位率 | 小圈换血比 | 前 5 率 | 均名次 |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ])
        for row in m2m:
            lines.append(
                f"| {row['label']} | {row['matches']} | {_fmt_pct(row.get('reach_r3_rate'))}"
                f" | {_fmt_pct(row.get('micro_early_hold_rate'))} | {_fmt_ratio(row.get('micro_trade_ratio'))}"
                f" | {_fmt_pct(row.get('top5_rate'))} | {_fmt_num(row.get('avg_placement'), 1)} |"
            )
        lines.append("")

    if fdurs:
        lines.extend([
            "## 3v3 交火时长窗口（20–30 秒法则）",
            "",
            "| 时长区间 | 波次 | 占比 | 单波均伤 | 换血比 | 有效交火率 | L2+ 减员率 | 中位重整 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for fb in fdurs:
            rst_s = f"{fb['median_reset_sec']}s" if fb.get("median_reset_sec") is not None else "—"
            lines.append(
                f"| {fb['label']} | {fb['fights']} | {_fmt_pct(fb.get('share'))}"
                f" | {_fmt_num(fb.get('avg_damage'))} | {_fmt_ratio(fb.get('trade_ratio'))}"
                f" | {_fmt_pct(fb.get('productive_rate'))} | {_fmt_pct(fb.get('l2plus_casualty_rate'))} | {rst_s} |"
            )
        lines.append("")

    by_lvl = dp.get("by_level") or {}
    if by_lvl:
        lines.extend([
            "## 防守抗压分层（L1–L4）",
            "",
            "| 压力等级 | 次数 | 重整率 | 减员率 | 15s 零减员 | 30s 零减员 | 反打率 | 圈外占比 | 中位重整 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for lvl in ("L1", "L2", "L3", "L4"):
            row = by_lvl.get(lvl)
            if not row:
                continue
            lbl = f"{lvl} {DEFENSE_LABELS.get(lvl, '')}"
            if lvl == "L4" and (row.get("unanswered") or row.get("traded")):
                lbl += f"（无互换 {row.get('unanswered', 0)}/{_fmt_pct(row.get('unanswered_rate'))}）"
            rst_s = f"{row['median_reset_sec']}s" if row.get("median_reset_sec") is not None else "—"
            lines.append(
                f"| {lbl} | {row.get('count', 0)} | {_fmt_pct(row.get('reset_rate'))}"
                f" | {_fmt_pct(row.get('casualty_rate'))} | {_fmt_pct(row.get('survive_15s_rate'))}"
                f" | {_fmt_pct(row.get('survive_30s_rate'))} | {_fmt_pct(row.get('counter_rate'))}"
                f" | {_fmt_pct(row.get('outside_ring_rate'))} | {rst_s} |"
            )
        lines.append(f"\n> 瞬换甲合计：{dp.get('total_armor_swaps', 0)} 次")
        lines.append("")

    lines.extend([
        "## 进攻施压与抗压化解",
        "",
        f"- 团战推进 {oc.get('commit_count', 0)} 波 / 远程消耗 {oc.get('poke_count', 0)} 波（团战占比 {_fmt_pct(oc.get('commit_share'))}）",
        f"- 团战破甲转击倒率：{_fmt_pct(off_c.get('crack_to_knock_rate'))} · 击倒转收割率：{_fmt_pct(off_c.get('knock_to_finish_rate'))}"
        + (f" · 中位收割 {off_c['median_knock_to_finish_sec']}s" if off_c.get("median_knock_to_finish_sec") is not None else ""),
        f"- L2+ 承压反打 {cr.get('counter_count', 0)}/{cr.get('l2plus_alive_episodes', 0)} 次 · 化解成功率 {_fmt_pct(cr.get('success_rate'))}"
        f" · 同级反打重整 {_fmt_pct(cr.get('reset_rate_with_counter'))} vs 纯躲拉电 {_fmt_pct(cr.get('reset_rate_without_counter'))}",
        "",
    ])

    if forms:
        lines.extend([
            "## 交火阵型对比",
            "",
            "| 阵型 | 波次 | 占比 | 单波均伤 | 3s 峰值均伤 | 换血比 | 有效交火率 | 己方减员率 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for fm in forms:
            lines.append(
                f"| {fm['label']} | {fm['fights']} | {_fmt_pct(fm.get('share'))}"
                f" | {_fmt_num(fm.get('avg_damage'))} | {_fmt_num(fm.get('avg_peak_3s'))}"
                f" | {_fmt_ratio(fm.get('trade_ratio'))} | {_fmt_pct(fm.get('productive_rate'))}"
                f" | {_fmt_pct(fm.get('casualty_rate'))} |"
            )
        lines.append("")

    for heading, rows_b in (("按地图拆分", by_map), ("按传奇拆分", by_legend)):
        if not rows_b:
            continue
        lines.extend([
            f"## {heading}",
            "",
            "| 维度 | 局数 | 场均伤害 | 场均击杀 | 换血比 | 有效交火率 | L2+ 减员率 | 小圈提前占位 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for rb in rows_b:
            tag = "（小样本）" if rb.get("small_sample") else ""
            lines.append(
                f"| {rb['label']}{tag} | {rb['matches']} | {_fmt_num(rb.get('avg_damage'))}"
                f" | {_fmt_num(rb.get('avg_kills'), 1)} | {_fmt_ratio(rb.get('trade_ratio'))}"
                f" | {_fmt_pct(rb.get('productive_rate'))} | {_fmt_pct(rb.get('l2plus_casualty_rate'))}"
                f" | {_fmt_pct(rb.get('micro_early_hold_rate'))} |"
            )
        lines.append("")

    if by_weapon:
        lines.extend([
            "## 按主战武器拆分",
            "",
            "| 武器 | 波次 | 单波均伤 | 换血比 | 有效交火率 |",
            "|---|---:|---:|---:|---:|",
        ])
        for wb in by_weapon:
            lines.append(
                f"| {wb['weapon']} | {wb['fights']} | {_fmt_num(wb.get('avg_damage'))}"
                f" | {_fmt_ratio(wb.get('trade_ratio'))} | {_fmt_pct(wb.get('productive_rate'))} |"
            )
        lines.append("")

    if highlights:
        lines.extend([
            "## 高光交火 Top 5",
            "",
            "| 时间 | 地图 | 传奇 | 时刻 | 伤害 | 击杀 | 换血比 | 时长 |",
            "|---|---|---|---|---:|---:|---:|---:|",
        ])
        for hl in highlights:
            lines.append(
                f"| {hl['when']} | {hl['map_label']} | {hl['legend']} | {hl['clock']}"
                f" | {hl['damage']} | {hl['kills']} | {_fmt_ratio(hl.get('trade_ratio'))}"
                f" | {_fmt_num(hl.get('duration_s'), 1)}s |"
            )
        lines.append("")

    if casualties:
        lines.extend([
            "## 关键减员倒推 Top 5",
            "",
            "| 时间 | 地图 | 传奇 | 时刻 | 压力 | 时长 | 最近间距 | 前置安全区 |",
            "|---|---|---|---|---|---:|---:|---|",
        ])
        for cs in casualties:
            sp_s = f"{cs['spread_m']:.0f}m" if cs.get("spread_m") is not None else "—"
            lines.append(
                f"| {cs['when']} | {cs['map_label']} | {cs['legend']} | {cs['clock']}"
                f" | {cs['pressure_level']} | {_fmt_num(cs.get('duration_s'), 1)}s"
                f" | {sp_s} | {cs['prior_ring_context']} |"
            )
        lines.append("")

    if matches:
        lines.extend([
            "## 纳入对局明细",
            "",
            "| 时间 | 地图 | 传奇 | 时长 | 伤害 | 击杀 | 交火 | 换血比 | L2+ 承压 |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|",
        ])
        for m in matches:
            l2_s = f"{m['l2plus_count']}（减员 {m['l2plus_casualties']}）" if m.get("l2plus_count") else "0"
            lines.append(
                f"| {m['when']} | {m['map_label']} | {m['legend']} | {m['clock']}"
                f" | {_fmt_num(m.get('damage'))} | {_fmt_num(m.get('kills'))}"
                f" | {m['fights_count']} | {_fmt_ratio(m.get('trade_ratio'))} | {l2_s} |"
            )
        lines.append("")

    p4 = str(meta.get("principle4_note") or "").strip()
    if p4:
        lines.extend(["---", "", f"> {p4}", ""])

    return "\n".join(lines)


def _html_ring_table(bucket: dict[str, Any], *, is_macro: bool) -> str:
    esc = html_lib.escape
    st_list = bucket.get("strategies") or []
    if not st_list:
        return '<p class="note">暂无该阶段安全区记录。</p>'
    head_extra = "<th>进 R3 率</th><th>复活率</th>" if is_macro else "<th>L2+ 重整率</th>"
    rows = []
    for st in st_list:
        edge_s = f"{st['avg_edge_m']:.0f}m" if st.get("avg_edge_m") is not None else "—"
        extra = (
            f"<td>{_fmt_pct(st.get('reach_r3_rate'))}</td><td>{_fmt_pct(st.get('respawn_rate'))}</td>"
            if is_macro
            else f"<td>{_fmt_pct(st.get('l2plus_reset_rate'))}</td>"
        )
        rows.append(
            f"<tr><th>{esc(st['label'])}</th><td>{st['count']}</td><td>{_fmt_pct(st.get('share'))}</td>"
            f"<td>{_fmt_pct(st.get('avg_inside_ratio'))}</td><td>{esc(edge_s)}</td>"
            f"<td>{st.get('fights_inside', 0)} / {st.get('fights_outside', 0)}</td>"
            f"<td>{_fmt_num(st.get('avg_fight_damage'))}</td><td>{_fmt_ratio(st.get('trade_ratio'))}</td>"
            f"<td>{_fmt_pct(st.get('l2plus_casualty_rate'))}</td>{extra}</tr>"
        )
    spec_cnt = int(bucket.get("spectate_rounds") or 0)
    spec_p = (
        f'<p class="note">已包含观战队友安全区观测 {spec_cnt} 圈；个人交战伤害、换血比与减员率已排除观战圈次。</p>'
        if spec_cnt > 0
        else ""
    )
    return (
        '<div class="tbl-wrap"><table><thead><tr>'
        '<th>进圈方式</th><th>圈次</th><th>占比</th><th>圈内占比</th><th>距边均距</th>'
        f'<th>圈内/外战</th><th>波均伤</th><th>换血比</th><th>L2+ 减员</th>{head_extra}'
        f'</tr></thead><tbody>{"".join(rows)}</tbody></table></div>{spec_p}'
    )


def _html_dim_table(rows_b: Sequence[dict[str, Any]], label_head: str) -> str:
    esc = html_lib.escape
    if not rows_b:
        return '<p class="note">暂无可汇总记录。</p>'
    trs = []
    for rb in rows_b:
        cls = ' class="is-muted"' if rb.get("small_sample") else ""
        tag = ' <span class="badge">小样本</span>' if rb.get("small_sample") else ""
        trs.append(
            f"<tr{cls}><th>{esc(rb['label'])}{tag}</th><td>{rb['matches']}</td>"
            f"<td>{_fmt_num(rb.get('avg_damage'))}</td><td>{_fmt_num(rb.get('avg_kills'), 1)}</td>"
            f"<td>{_fmt_ratio(rb.get('trade_ratio'))}</td><td>{_fmt_pct(rb.get('productive_rate'))}</td>"
            f"<td>{_fmt_pct(rb.get('l2plus_casualty_rate'))}</td><td>{_fmt_pct(rb.get('micro_early_hold_rate'))}</td></tr>"
        )
    return (
        '<div class="tbl-wrap"><table><thead><tr>'
        f'<th>{esc(label_head)}</th><th>局数</th><th>场均伤害</th><th>场均击杀</th>'
        '<th>换血比</th><th>有效交火率</th><th>L2+ 减员率</th><th>小圈提前占位</th>'
        f'</tr></thead><tbody>{"".join(trs)}</tbody></table></div>'
    )


def render_report_html(report: dict[str, Any]) -> str:
    """将多局复盘聚合报告导出为独立自包含 HTML 零外部依赖零本机路径"""
    esc = html_lib.escape
    meta = report.get("meta") or {}
    ov = report.get("overview") or {}
    dp = report.get("defense_pressure") or {}
    oc = report.get("offense_and_counter") or {}
    cr = oc.get("counter_relief") or {}
    off_c = oc.get("offense_commit") or {}
    rings = report.get("ring_decisions") or {}
    m2m = rings.get("macro_to_micro") or []
    fdurs = report.get("fight_durations") or []
    forms = report.get("formations") or []
    by_map = report.get("by_map") or []
    by_legend = report.get("by_legend") or []
    by_weapon = report.get("by_weapon") or []
    highlights = report.get("highlights_top5") or []
    casualties = report.get("casualties_top5") or []
    trends = report.get("trends_svg") or {}
    insights = report.get("insights") or []
    matches = report.get("matches") or []

    insight_html = ""
    if insights:
        items = [
            f'<div class="ins is-{esc(str(ins.get("tone") or "info"))}">'
            f'<strong>{esc(str(ins.get("title") or ""))}</strong>'
            f'<span>{esc(str(ins.get("detail") or ""))}</span></div>'
            for ins in insights
        ]
        insight_html = f'<section class="card"><h2>客观复盘要点</h2><div class="ins-grid">{"".join(items)}</div></section>'

    kpi_cells = [
        ("场均伤害", _fmt_num(ov.get("avg_damage")), f"累计 {ov.get('total_damage', 0):,}"),
        ("整体换血比", _fmt_ratio(ov.get("overall_trade_ratio")),
         f"总承伤 {ov['total_damage_taken']:,}" if ov.get("total_damage_taken") else "暂无承伤数据"),
        ("场均交火", f"{ov['avg_fights']} 波" if ov.get("avg_fights") is not None else "—", f"共 {ov.get('total_fights', 0)} 波"),
        ("单波均伤", _fmt_num(ov.get("avg_fight_damage")), f"有效交火率 {_fmt_pct(ov.get('productive_fight_rate'))}"),
        ("场均击杀", _fmt_num(ov.get("avg_kills"), 1), f"击杀 {ov.get('total_kills', 0)} · 击倒 {ov.get('total_knocks', 0)}"),
        ("破甲 / 碎甲", f"{ov.get('total_enemy_cracks', 0)} / {ov.get('total_self_breaks', 0)}", f"瞬换甲 {dp.get('total_armor_swaps', 0)} 次"),
    ]
    kpi_html = "".join(
        f'<div class="kpi"><span class="k">{esc(k)}</span><strong class="v">{esc(v)}</strong><span class="s">{esc(s)}</span></div>'
        for k, v, s in kpi_cells
    )

    if trends.get("damage_svg") and trends.get("efficiency_svg"):
        trends_html = (
            '<div class="trends-grid">'
            f'<div class="svg-card"><div class="svg-title">伤害与换血比走势</div><div class="svg-wrap rrep-svg-wrap">{trends["damage_svg"]}<div class="rrep-tooltip" hidden></div></div></div>'
            f'<div class="svg-card"><div class="svg-title">有效交火率与 L2+ 减员率</div><div class="svg-wrap rrep-svg-wrap">{trends["efficiency_svg"]}<div class="rrep-tooltip" hidden></div></div></div>'
            '</div>'
        )
    else:
        trends_html = '<p class="note">纳入满 3 局后展示多局走势图。</p>'

    macro_html = _html_ring_table(rings.get("macro") or {}, is_macro=True)
    micro_html = _html_ring_table(rings.get("micro") or {}, is_macro=False)
    m2m_html = ""
    if m2m:
        m2m_rows = "".join(
            f"<tr><th>{esc(r['label'])}</th><td>{r['matches']}</td><td>{_fmt_pct(r.get('reach_r3_rate'))}</td>"
            f"<td>{_fmt_pct(r.get('micro_early_hold_rate'))}</td><td>{_fmt_ratio(r.get('micro_trade_ratio'))}</td>"
            f"<td>{_fmt_pct(r.get('top5_rate'))}</td><td>{_fmt_num(r.get('avg_placement'), 1)}</td></tr>"
            for r in m2m
        )
        m2m_html = (
            '<div class="callout"><h3>大圈向小圈传导对照</h3><div class="tbl-wrap"><table><thead><tr>'
            '<th>大圈主策略</th><th>局数</th><th>进 R3 率</th><th>小圈提前占位率</th><th>小圈换血比</th><th>前 5 率</th><th>均名次</th>'
            f'</tr></thead><tbody>{m2m_rows}</tbody></table></div></div>'
        )

    fdur_html = '<p class="note">暂无交火时长统计。</p>'
    if fdurs:
        f_trs_list = []
        for fb in fdurs:
            rst_txt = f"{fb['median_reset_sec']}s" if fb.get("median_reset_sec") is not None else "—"
            f_trs_list.append(
                f"<tr><th>{esc(fb['label'])}</th><td>{fb['fights']}</td><td>{_fmt_pct(fb.get('share'))}</td>"
                f"<td>{_fmt_num(fb.get('avg_damage'))}</td><td>{_fmt_ratio(fb.get('trade_ratio'))}</td>"
                f"<td>{_fmt_pct(fb.get('productive_rate'))}</td><td>{_fmt_pct(fb.get('l2plus_casualty_rate'))}</td>"
                f"<td>{esc(rst_txt)}</td></tr>"
            )
        f_trs = "".join(f_trs_list)
        fdur_html = (
            '<h3>3v3 交火时长窗口（20–30 秒法则）</h3><div class="tbl-wrap"><table><thead><tr>'
            '<th>时长区间</th><th>波次</th><th>占比</th><th>单波均伤</th><th>换血比</th><th>有效交火率</th><th>L2+ 减员率</th><th>中位重整</th>'
            f'</tr></thead><tbody>{f_trs}</tbody></table></div>'
        )

    def_rows = []
    by_lvl = dp.get("by_level") or {}
    for lvl in ("L1", "L2", "L3", "L4"):
        row = by_lvl.get(lvl)
        if not row:
            continue
        lbl = f"{lvl} {DEFENSE_LABELS.get(lvl, '')}"
        if lvl == "L4" and (row.get("unanswered") or row.get("traded")):
            lbl += f"（无互换 {row.get('unanswered', 0)} / {_fmt_pct(row.get('unanswered_rate'))}）"
        rst_s = f"{row['median_reset_sec']}s" if row.get("median_reset_sec") is not None else "—"
        def_rows.append(
            f"<tr><th>{esc(lbl)}</th><td>{row.get('count', 0)}</td><td>{_fmt_pct(row.get('reset_rate'))}</td>"
            f"<td>{_fmt_pct(row.get('casualty_rate'))}</td><td>{_fmt_pct(row.get('survive_15s_rate'))}</td>"
            f"<td>{_fmt_pct(row.get('survive_30s_rate'))}</td><td>{_fmt_pct(row.get('counter_rate'))}</td>"
            f"<td>{_fmt_pct(row.get('outside_ring_rate'))}</td><td>{esc(rst_s)}</td></tr>"
        )
    def_table = (
        '<div class="tbl-wrap"><table><thead><tr><th>压力等级</th><th>次数</th><th>重整率</th><th>减员率</th>'
        '<th>15s 零减员</th><th>30s 零减员</th><th>反打率</th><th>圈外占比</th><th>中位重整</th></tr></thead>'
        f'<tbody>{"".join(def_rows)}</tbody></table></div>'
        if def_rows
        else '<p class="note">暂无防守承压采样。</p>'
    )

    form_rows = "".join(
        f"<tr><th>{esc(fm['label'])}</th><td>{fm['fights']}</td><td>{_fmt_pct(fm.get('share'))}</td>"
        f"<td>{_fmt_num(fm.get('avg_damage'))}</td><td>{_fmt_num(fm.get('avg_peak_3s'))}</td>"
        f"<td>{_fmt_ratio(fm.get('trade_ratio'))}</td><td>{_fmt_pct(fm.get('productive_rate'))}</td>"
        f"<td>{_fmt_pct(fm.get('casualty_rate'))}</td></tr>"
        for fm in forms
    )
    form_table = (
        '<div class="tbl-wrap"><table><thead><tr><th>阵型</th><th>波次</th><th>占比</th><th>均伤</th>'
        '<th>3s 峰值均伤</th><th>换血比</th><th>有效交火率</th><th>己方减员率</th></tr></thead>'
        f'<tbody>{form_rows}</tbody></table></div>'
        if form_rows
        else '<p class="note">暂无阵型标注交火。</p>'
    )

    wpn_html = ""
    if by_weapon:
        w_trs = "".join(
            f"<tr><th>{esc(wb['weapon'])}</th><td>{wb['fights']}</td><td>{_fmt_num(wb.get('avg_damage'))}</td>"
            f"<td>{_fmt_ratio(wb.get('trade_ratio'))}</td><td>{_fmt_pct(wb.get('productive_rate'))}</td></tr>"
            for wb in by_weapon
        )
        wpn_html = (
            '<h3>按主战武器拆分</h3><div class="tbl-wrap"><table><thead><tr>'
            '<th>武器</th><th>波次</th><th>单波均伤</th><th>换血比</th><th>有效交火率</th>'
            f'</tr></thead><tbody>{w_trs}</tbody></table></div>'
        )

    hl_html = '<p class="note">暂无可展示的高光交火。</p>'
    if highlights:
        h_trs = "".join(
            f"<tr><th>{esc(hl['when'])}</th><td>{esc(hl['map_label'])}</td><td>{esc(hl['legend'])}</td>"
            f"<td>{esc(hl['clock'])}</td><td>{hl['damage']}</td><td>{hl['kills']}</td>"
            f"<td>{_fmt_ratio(hl.get('trade_ratio'))}</td><td>{_fmt_num(hl.get('duration_s'), 1)}s</td></tr>"
            for hl in highlights
        )
        hl_html = (
            '<h3>高光交火 Top 5</h3><div class="tbl-wrap"><table><thead><tr>'
            '<th>时间</th><th>地图</th><th>传奇</th><th>时刻</th><th>伤害</th><th>击杀</th><th>换血比</th><th>时长</th>'
            f'</tr></thead><tbody>{h_trs}</tbody></table></div>'
        )

    cas_html = '<p class="note">暂无关键减员记录。</p>'
    if casualties:
        c_trs_list = []
        for cs in casualties:
            sp_txt = f"{cs['spread_m']:.0f}m" if cs.get("spread_m") is not None else "—"
            c_trs_list.append(
                f"<tr><th>{esc(cs['when'])}</th><td>{esc(cs['map_label'])}</td><td>{esc(cs['legend'])}</td>"
                f"<td>{esc(cs['clock'])}</td><td>{esc(cs['pressure_level'])}</td>"
                f"<td>{_fmt_num(cs.get('duration_s'), 1)}s</td>"
                f"<td>{esc(sp_txt)}</td>"
                f"<td>{esc(cs['prior_ring_context'])}</td></tr>"
            )
        c_trs = "".join(c_trs_list)
        cas_html = (
            '<h3>关键减员倒推 Top 5</h3><div class="tbl-wrap"><table><thead><tr>'
            '<th>时间</th><th>地图</th><th>传奇</th><th>时刻</th><th>压力</th><th>时长</th><th>最近间距</th><th>前置安全区</th>'
            f'</tr></thead><tbody>{c_trs}</tbody></table></div>'
        )

    m_rows = "".join(
        f"<tr><th>{esc(str(m['when']))}</th><td>{esc(str(m['map_label']))}</td><td>{esc(str(m['legend']))}</td>"
        f"<td>{esc(str(m['clock']))}</td><td>{_fmt_num(m.get('damage'))}</td><td>{_fmt_num(m.get('kills'))}</td>"
        f"<td>{m['fights_count']}</td><td>{_fmt_ratio(m.get('trade_ratio'))}</td>"
        f"<td>{m['l2plus_count']}（减员 {m['l2plus_casualties']}）</td></tr>"
        for m in matches
    )
    p4_note = esc(str(meta.get("principle4_note") or ""))

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Evo 多局复盘总览报告 · {meta.get('match_count', 0)} 局</title>
<style>
:root{{--bg:#0d1016;--card:#141923;--line:rgba(148,163,184,.18);--fg:#e6ebf3;--muted:#8d99ae;--good:#34d399;--warn:#f59e0b;--info:#60a5fa;}}
*{{box-sizing:border-box;}}
body{{margin:0;padding:24px;background:var(--bg);color:var(--fg);font:14px/1.6 system-ui,-apple-system,"Segoe UI","Microsoft YaHei",sans-serif;}}
.wrap{{max-width:1280px;margin:0 auto;display:flex;flex-direction:column;gap:16px;}}
header{{display:flex;justify-content:space-between;align-items:flex-end;gap:16px;flex-wrap:wrap;padding-bottom:12px;border-bottom:1px solid var(--line);}}
h1{{margin:0;font-size:22px;}} h2{{margin:0 0 12px;font-size:15px;user-select:none;}} h3{{margin:14px 0 8px;font-size:13.5px;user-select:none;}}
.note{{color:var(--muted);font-size:12px;margin:4px 0 0;}}
.card{{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:16px 18px;display:flex;flex-direction:column;gap:10px;}}
.kpis{{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:12px;}}
.kpi{{padding:10px 12px;border:1px solid var(--line);border-radius:8px;display:flex;flex-direction:column;gap:3px;}}
.kpi .k{{color:var(--muted);font-size:12px;user-select:none;}} .kpi .v{{font-size:20px;font-variant-numeric:tabular-nums;user-select:text;}} .kpi .s{{color:var(--muted);font-size:12px;}}
.trends-grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(360px,1fr));gap:12px;margin-top:6px;}}
.svg-card{{border:1px solid var(--line);border-radius:8px;padding:10px 12px;background:rgba(255,255,255,.02);}}
.svg-title{{font-size:12px;color:var(--muted);margin-bottom:6px;user-select:none;}}
.svg-wrap svg{{display:block;width:100%;height:auto;color:var(--fg);}}
.svg-wrap text{{user-select:none;}}
[hidden]:not([hidden="until-found"]){{display:none !important;}}
.rrep-svg-wrap{{position:relative;}}
.rrep-crosshair{{stroke:rgba(148,163,184,.55);stroke-width:1;stroke-dasharray:3 3;pointer-events:none;}}
.rrep-hit{{cursor:crosshair;outline:none;}}
.rrep-hit.is-active{{fill:rgba(148,163,184,.08);}}
.rrep-hit:focus-visible{{fill:rgba(96,165,250,.14);stroke:rgba(96,165,250,.65);stroke-width:1;}}
.rrep-tooltip{{position:absolute;pointer-events:none;z-index:20;background:rgba(15,21,32,.96);border:1px solid rgba(148,163,184,.28);border-radius:8px;padding:8px 10px;font-size:12px;color:#f1f5f9;font-variant-numeric:tabular-nums;line-height:1.45;box-shadow:0 8px 24px rgba(0,0,0,.45);white-space:nowrap;}}
.rrep-tooltip-head{{font-weight:600;color:#f8fafc;margin-bottom:4px;padding-bottom:3px;border-bottom:1px solid rgba(148,163,184,.2);}}
.rrep-tooltip-row{{color:rgba(226,232,240,.92);font-size:11.5px;}}
.ins-grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:10px;}}
.ins{{padding:10px 12px;border-radius:8px;border:1px solid var(--line);display:flex;flex-direction:column;gap:4px;}}
.ins.is-good{{border-color:rgba(52,211,153,.4);}} .ins.is-warn{{border-color:rgba(245,158,11,.45);}} .ins.is-info{{border-color:rgba(96,165,250,.4);}}
.ins span{{color:var(--muted);font-size:12px;user-select:text;}}
.callout{{padding:10px 12px;border:1px solid var(--line);border-radius:8px;background:rgba(255,255,255,.02);}}
.callout h3{{margin-top:0;}}
.tbl-wrap{{overflow-x:auto;}}
table{{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums;font-size:13px;}}
th,td{{text-align:left;padding:8px 10px;border-bottom:1px solid var(--line);white-space:nowrap;}}
thead th{{color:var(--muted);font-size:12px;font-weight:600;user-select:none;}}
tbody td{{user-select:text;}}
tr.is-muted{{opacity:.62;}}
.badge{{display:inline-block;padding:1px 6px;border-radius:999px;font-size:11px;border:1px solid var(--line);color:var(--muted);user-select:none;}}
footer{{color:var(--muted);font-size:12px;padding:12px 14px;border-top:1px solid var(--line);user-select:none;}}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>Evo 多局复盘总览报告（共 {meta.get('match_count', 0)} 局）</h1>
      <p class="note">{esc(str(meta.get('observability_note') or ''))}</p>
    </div>
    <span class="note">生成时间：{esc(str(report.get('generated_at') or ''))}</span>
  </header>
  {insight_html}
  <section class="card"><h2>核心总览与走势</h2><div class="kpis">{kpi_html}</div>{trends_html}</section>
  <section class="card"><h2>大圈决策分析（R1–R2 布局期）</h2>{macro_html}</section>
  <section class="card"><h2>小圈决策与 3v3 决断分析（R3–R6 压缩与终局期）</h2>{micro_html}{m2m_html}{fdur_html}</section>
  <section class="card">
    <h2>防守抗压分层（L1–L4）与进攻施压对照</h2>
    {def_table}
    <div class="kpis">
      <div class="kpi"><span class="k">团战推进 / 远程消耗</span><strong class="v">{oc.get('commit_count', 0)} / {oc.get('poke_count', 0)}</strong><span class="s">团战占比 {_fmt_pct(oc.get('commit_share'))}</span></div>
      <div class="kpi"><span class="k">破甲转倒 / 击倒收割</span><strong class="v">{_fmt_pct(off_c.get('crack_to_knock_rate'))} / {_fmt_pct(off_c.get('knock_to_finish_rate'))}</strong><span class="s">前压同步 {_fmt_pct(off_c.get('median_push_sync'))}</span></div>
      <div class="kpi"><span class="k">抗压反打化解</span><strong class="v">{cr.get('counter_count', 0)} / {cr.get('l2plus_alive_episodes', 0)}</strong><span class="s">化解成功率 {_fmt_pct(cr.get('success_rate'))} · 翻盘 {_fmt_pct(cr.get('reversal_rate'))}</span></div>
      <div class="kpi"><span class="k">L2–L3 反打 vs 纯躲重整</span><strong class="v">{_fmt_pct(cr.get('reset_rate_with_counter'))} vs {_fmt_pct(cr.get('reset_rate_without_counter'))}</strong><span class="s">15s 零减员 {_fmt_pct(cr.get('survive_15s_with_counter'))} vs {_fmt_pct(cr.get('survive_15s_without_counter'))}</span></div>
    </div>
  </section>
  <section class="card">
    <h2>交火阵型与分维度表现</h2>
    <h3>交火阵型对比</h3>{form_table}
    <h3>按地图拆分</h3>{_html_dim_table(by_map, "地图")}
    <h3>按传奇拆分</h3>{_html_dim_table(by_legend, "传奇")}
    {wpn_html}
  </section>
  <section class="card"><h2>高光交火与关键减员倒推 Top 5</h2>{hl_html}{cas_html}</section>
  <section class="card">
    <h2>纳入对局明细</h2>
    <div class="tbl-wrap">
      <table>
        <thead><tr><th>时间</th><th>地图</th><th>传奇</th><th>时长</th><th>伤害</th><th>击杀</th><th>交火</th><th>换血比</th><th>L2+ 承压</th></tr></thead>
        <tbody>{m_rows}</tbody>
      </table>
    </div>
  </section>
  <footer>{p4_note}</footer>
</div>
<script>{_TREND_TOOLTIP_JS}</script>
</body>
</html>"""
