/* 赛后战术地图空间数据模型 列式样本解包 20Hz 微样本叠层 连续态稳态与安全区插值 */
(function () {
  "use strict";

  var SEG_COLORS = ["#3987E5", "#199E70", "#D95926", "#C98500", "#D55181"];
  var EVENT_META = {
    kill: { label: "击杀", color: "#FF5A5A", shape: "cross" },
    knock: { label: "击倒", color: "#F59E0B", shape: "diamond" },
    assist: { label: "助攻", color: "#4C9AFF", shape: "dot" },
    dead: { label: "成盒", color: "#EF4444", shape: "x" },
    respawned: { label: "复活", color: "#34D399", shape: "beacon" },
    champion: { label: "冠军", color: "#FACC15", shape: "star" },
    knocked: { label: "倒地", color: "#FB7185", shape: "dot" },
    revived: { label: "被扶起", color: "#38BDF8", shape: "dot" }
  };

  var MIN_ZOOM = 1.0;
  var MAX_ZOOM = 12.0;

  function clamp(v, lo, hi) {
    return Math.max(lo, Math.min(hi, v));
  }

  // 统一镜头边界裁剪 保证任意缩放与拖拽都不会露出画布黑边
  function clampCamera(panX, panY, zoom) {
    var z = Math.min(MAX_ZOOM, Math.max(MIN_ZOOM, Number(zoom) || MIN_ZOOM));
    if (z <= 1.0001) return { panX: 0.5, panY: 0.5, zoom: 1.0 };
    var half = 0.5 / z;
    var px = Number.isFinite(Number(panX)) ? Number(panX) : 0.5;
    var py = Number.isFinite(Number(panY)) ? Number(panY) : 0.5;
    return {
      panX: Math.max(half, Math.min(1.0 - half, px)),
      panY: Math.max(half, Math.min(1.0 - half, py)),
      zoom: z
    };
  }

  function resolvePregameWindow(replay, sp) {
    var pg = (replay && replay.pregame_phases) || (sp && sp.pregamePhases) || null;
    if (!pg || !pg.available) return null;
    var tDropship = Number.isFinite(Number(pg.t_dropship_start)) ? Number(pg.t_dropship_start) : null;
    var tLanding = Number.isFinite(Number(pg.t_landing)) ? Number(pg.t_landing) : null;
    if (Array.isArray(pg.phases)) {
      for (var i = 0; i < pg.phases.length; i++) {
        var ph = pg.phases[i];
        if (ph && ph.phase === "dropship") {
          if (tDropship === null && Number.isFinite(Number(ph.t_start))) tDropship = Number(ph.t_start);
          if (tLanding === null && Number.isFinite(Number(ph.t_end))) tLanding = Number(ph.t_end);
        }
      }
    }
    return { raw: pg, tDropship: tDropship, tLanding: tLanding };
  }

  function fmtClock(sec) {
    var s = Math.max(0, Math.floor(Number(sec) || 0));
    var m = Math.floor(s / 60);
    var r = s % 60;
    return m + ":" + (r < 10 ? "0" : "") + r;
  }

  function fmtRingClock(sec) {
    var s = Math.max(0, Math.round(Number(sec) || 0));
    var m = Math.floor(s / 60);
    var r = s % 60;
    return (m < 10 ? "0" : "") + m + ":" + (r < 10 ? "0" : "") + r;
  }

  // 清理伪跳伞残尾并前向补全队伍与战绩计数
  function stabilizePtsTelemetry(pts) {
    var n = pts.length;
    if (n < 2) return;

    // 清理每段末尾无后续落地帧的伪跳伞 如掉线或报错界面
    var si0 = 0;
    while (si0 < n) {
      var segCur = pts[si0].segment_id;
      var si1 = si0;
      while (si1 < n && pts[si1].segment_id === segCur) si1++;
      var lastGround = -1;
      for (var lg = si1 - 1; lg >= si0; lg--) {
        if (pts[lg].state !== "skydive" && pts[lg].state !== "lost") {
          lastGround = lg;
          break;
        }
      }
      if (lastGround >= si0 && lastGround < si1 - 1) {
        for (var tl = lastGround + 1; tl < si1; tl++) {
          if (pts[tl].state === "skydive") pts[tl].state = "lost";
        }
      }
      si0 = si1;
    }

    var firstGround = -1;
    for (var g = 0; g < n; g++) {
      if (pts[g].segment_id === 0 && pts[g].state !== "skydive") {
        firstGround = g;
        break;
      }
    }
    if (firstGround > 0) {
      for (var sg = 0; sg < firstGround; sg++) {
        if (pts[sg].state === "skydive" && pts[sg].ring_closing) {
          pts[sg].ring_phase = null;
          pts[sg].ring_closing = false;
          pts[sg].ring_clock_sec = null;
          pts[sg].ring_clock = null;
        }
      }
    }
    for (var i = 0; i < n; i++) {
      var ph = pts[i].ring_phase != null && Number.isFinite(Number(pts[i].ring_phase)) ? Number(pts[i].ring_phase) : null;
      pts[i].ring_phase = (ph != null && ph >= 1 && ph <= 6) ? ph : null;
    }

    var lastSq = null, lastPl = null, lastDmg = null, lastK = null, lastA = null;
    for (var s = 0; s < n; s++) {
      var p = pts[s];
      if (p.squads_left != null && Number.isFinite(Number(p.squads_left))) lastSq = Number(p.squads_left);
      else if (lastSq != null) p.squads_left = lastSq;
      if (p.players_left != null && Number.isFinite(Number(p.players_left))) lastPl = Number(p.players_left);
      else if (lastPl != null) p.players_left = lastPl;
      if (p.damage != null && Number.isFinite(Number(p.damage))) lastDmg = Number(p.damage);
      else if (lastDmg != null) p.damage = lastDmg;
      if (p.kills != null && Number.isFinite(Number(p.kills))) lastK = Number(p.kills);
      else if (lastK != null) p.kills = lastK;
      if (p.assists != null && Number.isFinite(Number(p.assists))) lastA = Number(p.assists);
      else if (lastA != null) p.assists = lastA;
    }
  }

  // 解析后端统一圈时表 缺省时用相邻轮次中位数做轻量兜底
  function buildRingTimeline(replay, pts) {
    var out = [];
    var raw = replay && Array.isArray(replay.ring_timeline) ? replay.ring_timeline : null;
    if (raw && raw.length) {
      for (var i = 0; i < raw.length; i++) {
        var seg = raw[i];
        if (!seg) continue;
        var ts = Number(seg.t_start), tz = Number(seg.t_zero), rn = Number(seg.round);
        if (!Number.isFinite(ts) || !Number.isFinite(tz) || tz < ts || !Number.isFinite(rn)) continue;
        out.push({ round: rn, closing: Boolean(seg.closing), t_start: ts, t_zero: tz, anchored: seg.anchored !== false });
      }
    } else if (Array.isArray(pts) && pts.length) {
      for (var k = 0; k < pts.length; ) {
        var rp = pts[k].ring_phase, rc = Boolean(pts[k].ring_closing);
        if (rp == null || rp < 1 || rp > 6) { k++; continue; }
        var end = k;
        while (end + 1 < pts.length && pts[end + 1].ring_phase === rp && Boolean(pts[end + 1].ring_closing) === rc && pts[end + 1].t - pts[end].t <= 12.0) end++;
        var maxSec = rc ? 299 : 240, tzs = [];
        for (var j = k; j <= end; j++) {
          var sc = pts[j].ring_clock_sec;
          if (sc != null && Number.isFinite(Number(sc)) && Number(sc) >= 0 && Number(sc) <= maxSec) tzs.push(pts[j].t + Number(sc));
        }
        if (tzs.length) {
          tzs.sort(function (a, b) { return a - b; });
          var medZero = tzs[Math.floor(tzs.length / 2)], t0 = pts[k].t;
          if (medZero >= t0 - 1.0) out.push({ round: rp, closing: rc, t_start: t0, t_zero: Math.max(t0, medZero), anchored: true });
        }
        k = end + 1;
      }
    }
    return out.sort(function (a, b) { return (a.t_start - b.t_start) || (a.round - b.round) || ((a.closing ? 1 : 0) - (b.closing ? 1 : 0)); });
  }

  // 按连续圈时表逐秒计算倒计时与缩圈进度 与定位状态完全解耦
  function evalRingClockAt(sp, curT) {
    var tl = sp && sp.ringTimeline;
    if (!Array.isArray(tl) || !tl.length) return null;
    var t = Number(curT);
    if (!Number.isFinite(t)) return null;
    var seg = null;
    for (var i = 0; i < tl.length; i++) {
      if (t >= tl[i].t_start && t <= tl[i].t_zero + 1.5) seg = tl[i];
    }
    if (!seg) {
      var bestDist = Infinity;
      for (var j = 0; j < tl.length; j++) {
        var c = tl[j];
        var d = t < c.t_start ? (c.t_start - t) : (t > c.t_zero ? (t - c.t_zero) : 0);
        if (d < bestDist) { bestDist = d; seg = c; }
      }
      if (!seg || (t < tl[0].t_start && bestDist > 2.0) || bestDist > 15.0) return null;
    }
    var rem = Math.max(0, Math.round(seg.t_zero - t));
    var closing = Boolean(seg.closing);
    return {
      round: seg.round,
      closing: closing,
      rem_sec: rem,
      ring_clock: fmtRingClock(rem),
      closing_pct: closing ? clamp((t - seg.t_start) / Math.max(1, seg.t_zero - seg.t_start), 0, 1) : 0,
      anchored: Boolean(seg.anchored),
      t_start: seg.t_start,
      t_zero: seg.t_zero
    };
  }

  function compassDir(deg) {
    if (!Number.isFinite(deg)) return "";
    var dirs = ["北", "东北", "东", "东南", "南", "西南", "西", "西北"];
    var idx = Math.round((((deg % 360) + 360) % 360) / 45) % 8;
    return dirs[idx];
  }

  function validXY(xy) {
    return Array.isArray(xy) && xy.length >= 2 && Number.isFinite(Number(xy[0])) && Number.isFinite(Number(xy[1]));
  }

  function installRovingToolbar(bar) {
    if (!bar || "focusGroup" in HTMLElement.prototype) return;
    var items = Array.prototype.slice.call(bar.querySelectorAll("button"));
    if (!items.length) return;
    items.forEach(function (b, i) { b.tabIndex = i === 0 ? 0 : -1; });
    bar.addEventListener("focusin", function (e) {
      if (items.indexOf(e.target) !== -1) {
        items.forEach(function (b) { b.tabIndex = b === e.target ? 0 : -1; });
      }
    });
    bar.addEventListener("keydown", function (e) {
      var idx = items.indexOf(document.activeElement);
      if (idx === -1) return;
      var next = -1;
      if (e.key === "ArrowRight") next = (idx + 1) % items.length;
      else if (e.key === "ArrowLeft") next = (idx - 1 + items.length) % items.length;
      else if (e.key === "Home") next = 0;
      else if (e.key === "End") next = items.length - 1;
      if (next !== -1) {
        e.preventDefault();
        items[next].focus();
      }
    });
  }

  function unpackSamplesColumnar(samplesCol) {
    if (!samplesCol || !Array.isArray(samplesCol.cols) || !Array.isArray(samplesCol.rows)) return [];
    var cols = samplesCol.cols;
    var rows = samplesCol.rows;
    var out = [];
    for (var i = 0; i < rows.length; i++) {
      var r = rows[i];
      if (!Array.isArray(r)) continue;
      var item = {};
      var lim = Math.min(cols.length, r.length);
      for (var j = 0; j < lim; j++) {
        if (r[j] != null) item[cols[j]] = r[j];
      }
      out.push(item);
    }
    return out;
  }

  // 同段前向保持查找微样本 避免稀疏战斗帧回退到低频基样本
  function findMicroOverlayAt(microSamples, t, segId) {
    if (!Array.isArray(microSamples) || !microSamples.length) return null;
    var lo = 0, hi = microSamples.length;
    while (lo < hi) {
      var mid = (lo + hi) >> 1;
      if ((Number(microSamples[mid].t) || 0) <= t) lo = mid + 1;
      else hi = mid;
    }
    for (var b = lo - 1; b >= 0; b--) {
      var mb = microSamples[b];
      if (!mb || mb.t == null) continue;
      var backDt = t - Number(mb.t);
      if (backDt > 2.2) break;
      if (backDt < 0) continue;
      if (segId != null && mb.segment_id != null && Number(mb.segment_id) !== Number(segId)) continue;
      return mb;
    }
    for (var f = lo; f < microSamples.length; f++) {
      var mf = microSamples[f];
      if (!mf || mf.t == null) continue;
      var fwdDt = Number(mf.t) - t;
      if (fwdDt > 0.15) break;
      if (segId != null && mf.segment_id != null && Number(mf.segment_id) !== Number(segId)) continue;
      return mf;
    }
    return null;
  }

  function prepareSpatialData(replay) {
    var samples = Array.isArray(replay.samples) ? replay.samples : unpackSamplesColumnar(replay.samples_col);
    var microSamples = Array.isArray(replay.micro_samples) ? replay.micro_samples : [];
    var anchors = Array.isArray(replay.fullmap_anchors) ? replay.fullmap_anchors : [];
    var fights = Array.isArray(replay.fights) ? replay.fights : [];
    var events = Array.isArray(replay.events) ? replay.events : [];
    var segments = Array.isArray(replay.segments) ? replay.segments : [];
    var ringDecisions = Array.isArray(replay.ring_decisions) ? replay.ring_decisions : [];
    var rawSpectate = Array.isArray(replay.spectate_tracks) ? replay.spectate_tracks : [];
    var pregamePhases = (replay.pregame_phases && typeof replay.pregame_phases === "object") ? replay.pregame_phases : null;
    var spreadPts = (replay.squad_spread && Array.isArray(replay.squad_spread.points))
      ? replay.squad_spread.points.slice().sort(function (a, b) { return (Number(a.t) || 0) - (Number(b.t) || 0); })
      : [];
    var mapSpanMeters = Number(replay.map_span_meters);
    if (!Number.isFinite(mapSpanMeters) || mapSpanMeters <= 0) mapSpanMeters = null;

    var hasWorldXY = samples.some(function (s) { return s && validXY(s.minimap_xy); });
    var hasVo = !hasWorldXY && samples.some(function (s) {
      return s && Number.isFinite(Number(s.vo_cum_x_px)) && Number.isFinite(Number(s.vo_cum_y_px));
    });

    // 若仅有纯小地图相对里程计（vo_cum_x_px / vo_cum_y_px） 保持纵横比归一化到 [0.12, 0.88]
    var voBounds = null;
    if (hasVo) {
      var minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
      for (var vi = 0; vi < samples.length; vi++) {
        var vs = samples[vi];
        if (!vs || !Number.isFinite(Number(vs.vo_cum_x_px)) || !Number.isFinite(Number(vs.vo_cum_y_px))) continue;
        var vx = Number(vs.vo_cum_x_px), vy = Number(vs.vo_cum_y_px);
        if (vx < minX) minX = vx;
        if (vx > maxX) maxX = vx;
        if (vy < minY) minY = vy;
        if (vy > maxY) maxY = vy;
      }
      var span = Math.max(10, maxX - minX, maxY - minY);
      voBounds = { cx: (minX + maxX) * 0.5, cy: (minY + maxY) * 0.5, span: span };
    }

    var pts = [];
    for (var i = 0; i < samples.length; i++) {
      var s = samples[i];
      if (!s) continue;
      var xy = null;
      if (hasWorldXY && validXY(s.minimap_xy)) {
        xy = [Number(s.minimap_xy[0]), Number(s.minimap_xy[1])];
      } else if (hasVo && voBounds && Number.isFinite(Number(s.vo_cum_x_px)) && Number.isFinite(Number(s.vo_cum_y_px))) {
        xy = [
          0.5 + ((Number(s.vo_cum_x_px) - voBounds.cx) / voBounds.span) * 0.76,
          0.5 + ((Number(s.vo_cum_y_px) - voBounds.cy) / voBounds.span) * 0.76
        ];
      }
      pts.push({
        t: Number(s.t) || 0,
        segment_id: Number(s.segment_id) || 0,
        xy: xy,
        state: s.minimap_state || (xy ? "locked" : "lost"),
        gapKind: (s.minimap_state === "skydive") ? "skydive" : ((s.minimap_state === "estimated") ? "interpolated" : null),
        heading_deg: s.heading_deg != null && Number.isFinite(Number(s.heading_deg)) ? Number(s.heading_deg) : null,
        ring_phase: s.ring_phase,
        ring_clock: s.ring_clock,
        ring_clock_sec: s.ring_clock_sec,
        ring_closing: Boolean(s.ring_closing),
        squads_left: s.squads_left,
        players_left: s.players_left,
        damage: s.damage,
        kills: s.kills,
        assists: s.assists
      });
    }
    stabilizePtsTelemetry(pts);
    var ringTimeline = buildRingTimeline(replay, pts);

    // 开局跳伞防外推夹边兜底：若该段首个 locked 锚点之前的点均为 skydive，不连假轨迹线，仅保留跳伞状态提示
    var firstLockedBySeg = {};
    for (var li = 0; li < pts.length; li++) {
      var lp = pts[li];
      if (lp.xy && lp.state === "locked" && firstLockedBySeg[lp.segment_id] === undefined) {
        firstLockedBySeg[lp.segment_id] = li;
      }
    }
    for (var si0 = 0; si0 < pts.length; si0++) {
      var sp0 = pts[si0];
      var fl = firstLockedBySeg[sp0.segment_id];
      if (sp0.state === "skydive" && fl !== undefined && si0 < fl) {
        sp0.xy = null;
      }
    }

    // 严格按 segment_id 与 minimap_state !== "lost" 切分折线段 杜绝复活跨图假连线
    var chains = [];
    var segBounds = {};
    var curChain = null;
    for (var ci = 0; ci < pts.length; ci++) {
      var p = pts[ci];
      var usable = p.xy !== null && p.state !== "lost";
      if (!usable) {
        curChain = null;
        continue;
      }
      if (!curChain || curChain.segment_id !== p.segment_id) {
        curChain = { segment_id: p.segment_id, points: [] };
        chains.push(curChain);
      }
      curChain.points.push(p);
      var sb = segBounds[p.segment_id];
      if (!sb) {
        segBounds[p.segment_id] = { segment_id: p.segment_id, first: p, last: p };
      } else {
        sb.last = p;
      }
    }

    // 提取每波交火在地图上的空间落点与包围半径
    var fightZones = [];
    for (var fi = 0; fi < fights.length; fi++) {
      var fw = fights[fi];
      var t0 = Number(fw.t_start) || 0;
      var t1 = Math.max(t0, Number(fw.t_last) || t0);
      var fSeg = fw.segment_id != null ? Number(fw.segment_id) : null;
      var sumX = 0, sumY = 0, cnt = 0;
      var xs = [], ys = [];
      for (var pi = 0; pi < pts.length; pi++) {
        var pt = pts[pi];
        if (!pt.xy || pt.state === "lost") continue;
        if (fSeg !== null && pt.segment_id !== fSeg) continue;
        if (pt.t >= t0 - 1.5 && pt.t <= t1 + 1.5) {
          sumX += pt.xy[0];
          sumY += pt.xy[1];
          xs.push(pt.xy[0]);
          ys.push(pt.xy[1]);
          cnt++;
        }
      }
      if (!cnt) {
        var nearest = findSampleAt(pts, t0);
        if (nearest && nearest.xy) {
          sumX = nearest.xy[0];
          sumY = nearest.xy[1];
          cnt = 1;
        }
      }
      if (cnt > 0) {
        var cx = sumX / cnt;
        var cy = sumY / cnt;
        var spread = 0.018;
        for (var ui = 0; ui < xs.length; ui++) {
          var d = Math.hypot(xs[ui] - cx, ys[ui] - cy);
          if (d + 0.012 > spread) spread = d + 0.012;
        }
        fightZones.push({
          fight_id: fw.fight_id,
          segment_id: fSeg,
          t_start: t0,
          t_last: t1,
          total_damage: Number(fw.total_damage) || 0,
          kills_gained: Number(fw.kills_gained) || 0,
          cx: cx,
          cy: cy,
          radius: clamp(spread, 0.016, 0.055)
        });
      }
    }

    // 检测稀疏前向填充（静止 N 秒后 1 秒内瞬移 >50m）并将其平滑展开，同时标记 gapKind 以便虚线与状态提示诚实告知用户
    // 真实驻点（后续步长 <= 0.022 正常步行）保持原位不动 绝不伪造多余移动
    for (var smi = 0; smi < chains.length; smi++) {
      var cpts = chains[smi].points;
      var runStart = 0;
      while (runStart < cpts.length - 1) {
        var baseXY = cpts[runStart].xy;
        var runEnd = runStart;
        while (
          runEnd + 1 < cpts.length &&
          cpts[runEnd + 1].xy[0] === baseXY[0] &&
          cpts[runEnd + 1].xy[1] === baseXY[1]
        ) {
          runEnd++;
        }
        var nextIdx = runEnd + 1;
        if (runEnd > runStart && nextIdx < cpts.length) {
          var nx = cpts[nextIdx].xy[0], ny = cpts[nextIdx].xy[1];
          var jumpDist = Math.hypot(nx - baseXY[0], ny - baseXY[1]);
          var dtJump = Math.max(0.1, cpts[nextIdx].t - cpts[runEnd].t);
          if (jumpDist / dtJump > 0.022) {
            var tA = cpts[runStart].t;
            var tB = cpts[nextIdx].t;
            var spanT = Math.max(1e-6, tB - tA);
            var avgSpeed = jumpDist / spanT;
            var kind = cpts[runStart].gapKind || ((tA <= 15.0 && avgSpeed > 0.018) ? "skydive" : "interpolated");
            var hA = cpts[runStart].heading_deg;
            var hB = cpts[nextIdx].heading_deg;
            var hDiff = (hA != null && hB != null) ? (((hB - hA + 540) % 360) - 180) : null;
            for (var fill = runStart + 1; fill <= runEnd; fill++) {
              var uFill = clamp((cpts[fill].t - tA) / spanT, 0, 1);
              cpts[fill].xy = [
                baseXY[0] + (nx - baseXY[0]) * uFill,
                baseXY[1] + (ny - baseXY[1]) * uFill
              ];
              if (!cpts[fill].gapKind) cpts[fill].gapKind = kind;
              if (hDiff !== null) {
                cpts[fill].heading_deg = (hA + hDiff * uFill + 360) % 360;
              }
            }
            if (!cpts[nextIdx].gapKind) cpts[nextIdx].gapKind = kind;
          }
        }
        runStart = nextIdx;
      }
      // 局内高速位移（滑索/跳板/重力炮）标为 interpolated 估算虚线，不再误标成「跳伞中」
      for (var ti = 1; ti < cpts.length; ti++) {
        if (cpts[ti].gapKind) continue;
        var dStep = Math.hypot(cpts[ti].xy[0] - cpts[ti - 1].xy[0], cpts[ti].xy[1] - cpts[ti - 1].xy[1]);
        var dtStep = Math.max(0.1, cpts[ti].t - cpts[ti - 1].t);
        if (dStep / dtStep > 0.025) {
          cpts[ti].gapKind = "interpolated";
        }
      }
    }

    // 保留全部 M 键大地图锚点（含 safe_zone=null 的纯坐标锚点），安全区序列仅取有观测圈的锚点，绝不编造假圈
    var allAnchors = anchors
      .filter(function (a) { return a && (validXY(a.player_xy) || (Array.isArray(a.teammates_xy) && a.teammates_xy.length) || (a.safe_zone && Number.isFinite(Number(a.safe_zone.cx)))); })
      .sort(function (a, b) { return (Number(a.t) || 0) - (Number(b.t) || 0); });
    var ringAnchors = allAnchors
      .filter(function (a) { return a.safe_zone && Number.isFinite(Number(a.safe_zone.cx)); });

    // 去重相同半径的平台锚点（保留平台末时刻与目标圈） 避免 120s/240s/360s 处安全区半径回弹抽搐
    var distinctRings = [];
    for (var ri = 0; ri < ringAnchors.length; ri++) {
      var az = ringAnchors[ri].safe_zone;
      var zObj = { cx: Number(az.cx), cy: Number(az.cy), r: Number(az.r), tFirst: Number(ringAnchors[ri].t) || 0, tLast: Number(ringAnchors[ri].t) || 0 };
      if (
        distinctRings.length &&
        Math.abs(distinctRings[distinctRings.length - 1].r - zObj.r) <= 0.002 &&
        Math.hypot(distinctRings[distinctRings.length - 1].cx - zObj.cx, distinctRings[distinctRings.length - 1].cy - zObj.cy) <= 0.002
      ) {
        distinctRings[distinctRings.length - 1].tLast = zObj.tLast;
      } else {
        distinctRings.push(zObj);
      }
    }

    // 从样本提取每轮真实缩圈起止窗口 并按倒计时反推真实缩圈结束零点
    var closeWindows = [];
    var cwCur = null;
    for (var wi = 0; wi < pts.length; wi++) {
      var wp = pts[wi];
      if (wp.ring_closing) {
        if (!cwCur || cwCur.phase !== wp.ring_phase || wp.t - cwCur.tEnd > 8.0) {
          cwCur = { phase: wp.ring_phase, tStart: wp.t, tEnd: wp.t, tZeros: [] };
          closeWindows.push(cwCur);
        } else {
          cwCur.tEnd = wp.t;
        }
        if (wp.ring_clock_sec != null && Number.isFinite(Number(wp.ring_clock_sec)) && Number(wp.ring_clock_sec) > 0) {
          cwCur.tZeros.push(wp.t + Number(wp.ring_clock_sec));
        }
      } else {
        cwCur = null;
      }
    }
    for (var czi = 0; czi < closeWindows.length; czi++) {
      var zList = closeWindows[czi].tZeros;
      if (zList.length) {
        zList.sort(function (a, b) { return a - b; });
        closeWindows[czi].tZero = zList[Math.floor(zList.length / 2)];
      } else {
        closeWindows[czi].tZero = null;
      }
    }

    // 按真实圈次构建已观测安全区索引（优先使用后端客观 ring_decisions，绝不按数组下标错位或偷画后期小圈）
    var observedRings = [];
    var ringsByRound = {};
    var roundWindows = {};
    for (var rdi = 0; rdi < ringDecisions.length; rdi++) {
      var rd = ringDecisions[rdi];
      if (!rd || !Number.isFinite(Number(rd.round))) continue;
      var rn = Number(rd.round);
      roundWindows[rn] = {
        round: rn,
        tier: rd.tier || (rn <= 2 ? "macro" : "micro"),
        tStart: Number(rd.t_start) || 0,
        tEnd: Number(rd.t_end) || Number(rd.t_start) || 0,
        tClose: rd.t_close != null && Number.isFinite(Number(rd.t_close)) ? Number(rd.t_close) : null,
        observed: Boolean(rd.observed && rd.safe_zone && Number.isFinite(Number(rd.safe_zone.cx)))
      };
      if (roundWindows[rn].observed) {
        var rObj = {
          round: rn,
          tier: roundWindows[rn].tier,
          cx: Number(rd.safe_zone.cx),
          cy: Number(rd.safe_zone.cy),
          r: Number(rd.safe_zone.r),
          tStart: roundWindows[rn].tStart,
          tEnd: roundWindows[rn].tEnd,
          tClose: roundWindows[rn].tClose,
          source: rd.safe_zone.source || "observed"
        };
        observedRings.push(rObj);
        ringsByRound[rn] = rObj;
      }
    }
    // 用每轮首个有效缩圈窗口及倒计时零点锁定起止时刻 防止复活后跨段窗口倒写起点导致进度卡零
    for (var cwi = 0; cwi < closeWindows.length; cwi++) {
      var cw = closeWindows[cwi];
      if (!cw || cw.phase == null || !roundWindows[cw.phase]) continue;
      var rwt = roundWindows[cw.phase];
      if (rwt._cwLocked) continue;
      var cwDur = cw.tEnd - cw.tStart;
      if (cwDur < 1.5 && cw.tZero == null) continue;
      if (rwt.tClose == null || cw.tStart < rwt.tClose) {
        rwt.tClose = cw.tStart;
      } else if (Math.abs(cw.tStart - rwt.tClose) > 40 && rwt.tClose < rwt.tStart) {
        rwt.tClose = cw.tStart;
      }
      if (cw.tZero != null && cw.tZero > rwt.tClose + 5.0) {
        rwt.tCloseEnd = cw.tZero;
      } else if (cw.tEnd > rwt.tClose + 2.0) {
        rwt.tCloseEnd = cw.tEnd;
      }
      rwt._cwLocked = true;
    }
    for (var rnk in roundWindows) {
      if (!Object.prototype.hasOwnProperty.call(roundWindows, rnk)) continue;
      var rwItem = roundWindows[rnk];
      if (rwItem.tCloseEnd == null) rwItem.tCloseEnd = rwItem.tEnd;
    }
    observedRings.sort(function (a, b) { return a.round - b.round; });

    // 补齐每个事件的空间坐标（优先 event.xy 其次按时间插值同段样本）
    var mappedEvents = [];
    for (var ei = 0; ei < events.length; ei++) {
      var ev = events[ei];
      if (!ev || ev.t == null) continue;
      var exy = validXY(ev.xy) ? [Number(ev.xy[0]), Number(ev.xy[1])] : null;
      if (!exy) {
        var smp = findSampleAt(pts, Number(ev.t) || 0);
        if (smp && smp.xy) exy = smp.xy;
      }
      if (exy) {
        mappedEvents.push({
          t: Number(ev.t) || 0,
          type: ev.type || "event",
          segment_id: ev.segment_id != null ? Number(ev.segment_id) : 0,
          xy: exy
        });
      }
    }

    // 解析观战轨迹 并与本人轨迹及交火区严格隔离
    var spectateChains = [];
    for (var sti = 0; sti < rawSpectate.length; sti++) {
      var st = rawSpectate[sti];
      if (!st || !Array.isArray(st.points) || !st.points.length) continue;
      var sPts = [];
      for (var spj = 0; spj < st.points.length; spj++) {
        var spt = st.points[spj];
        if (!spt || !validXY(spt.xy)) continue;
        var sT = Number(spt.t);
        if (!Number.isFinite(sT)) continue;
        sPts.push({
          t: sT,
          xy: [Number(spt.xy[0]), Number(spt.xy[1])],
          state: spt.state || "spectate",
          heading_deg: spt.heading_deg != null && Number.isFinite(Number(spt.heading_deg)) ? Number(spt.heading_deg) : null,
          conf: spt.conf != null && Number.isFinite(Number(spt.conf)) ? Number(spt.conf) : null
        });
      }
      if (!sPts.length) continue;
      sPts.sort(function (a, b) { return a.t - b.t; });
      var stStart = Number.isFinite(Number(st.t_start)) ? Number(st.t_start) : sPts[0].t;
      var stEnd = Number.isFinite(Number(st.t_end)) ? Number(st.t_end) : sPts[sPts.length - 1].t;
      spectateChains.push({
        track_id: st.track_id != null ? st.track_id : ("spec-" + sti),
        t_start: stStart,
        t_end: Math.max(stStart, stEnd),
        legend: st.legend || "",
        legend_zh: st.legend_zh || st.legend || "",
        points: sPts
      });
    }

    return {
      pts: pts,
      chains: chains,
      spectateChains: spectateChains,
      pregamePhases: pregamePhases,
      segBounds: Object.keys(segBounds).sort(function (a, b) { return Number(a) - Number(b); }).map(function (k) { return segBounds[k]; }),
      allAnchors: allAnchors,
      anchors: ringAnchors,
      distinctRings: distinctRings,
      closeWindows: closeWindows,
      ringDecisions: ringDecisions,
      ringTimeline: ringTimeline,
      observedRings: observedRings,
      ringsByRound: ringsByRound,
      roundWindows: roundWindows,
      spreadPts: spreadPts,
      mapSpanMeters: mapSpanMeters,
      fights: fightZones,
      events: mappedEvents,
      segments: segments,
      microSamples: microSamples,
      hasWorldXY: hasWorldXY,
      hasVo: hasVo
    };
  }

  function findSampleAt(pts, t) {
    if (!pts.length) return null;
    var lo = 0, hi = pts.length - 1;
    while (lo < hi) {
      var mid = (lo + hi) >> 1;
      if (pts[mid].t < t) lo = mid + 1;
      else hi = mid;
    }
    if (lo > 0 && Math.abs(pts[lo - 1].t - t) < Math.abs(pts[lo].t - t)) return pts[lo - 1];
    return pts[lo];
  }

  function interpolatePose(pts, t, microSamples) {
    if (!pts.length) return null;
    if (t <= pts[0].t) return pts[0];
    if (t >= pts[pts.length - 1].t) return pts[pts.length - 1];
    var lo = 0, hi = pts.length - 1;
    while (lo + 1 < hi) {
      var mid = (lo + hi) >> 1;
      if (pts[mid].t <= t) lo = mid;
      else hi = mid;
    }
    var a = pts[lo], b = pts[hi];
    // 严格遵守复活切段：跨 segment_id 或存在失锁点绝不做位置插值
    if (a.segment_id !== b.segment_id) {
      return (t - a.t) < 0.5 ? a : (b.t - t < 0.5 ? b : {
        t: t,
        segment_id: a.segment_id,
        xy: null,
        state: "gap",
        heading_deg: null,
        ring_phase: a.ring_phase,
        ring_clock: a.ring_clock,
        ring_closing: a.ring_closing,
        squads_left: a.squads_left,
        players_left: a.players_left
      });
    }
    if (!a.xy || !b.xy || a.state === "lost" || b.state === "lost") {
      return (t - a.t) <= (b.t - t) ? a : b;
    }
    var span = Math.max(1e-6, b.t - a.t);
    var u = clamp((t - a.t) / span, 0, 1);
    var hdg = a.heading_deg;
    if (a.heading_deg != null && b.heading_deg != null) {
      var diff = ((b.heading_deg - a.heading_deg + 540) % 360) - 180;
      hdg = (a.heading_deg + diff * u + 360) % 360;
    }
    var liveClkSec = a.ring_clock_sec;
    var liveClkStr = a.ring_clock;
    if (
      a.ring_phase != null &&
      a.ring_phase === b.ring_phase &&
      Boolean(a.ring_closing) === Boolean(b.ring_closing) &&
      a.ring_clock_sec != null &&
      Number.isFinite(Number(a.ring_clock_sec)) &&
      span <= 12.0
    ) {
      var ticked = Math.max(0, Math.round(Number(a.ring_clock_sec) - (t - a.t)));
      liveClkSec = ticked;
      liveClkStr = fmtRingClock(ticked);
    }
    var mOv = findMicroOverlayAt(microSamples, t, a.segment_id);
    var effHdg = (mOv && mOv.heading_deg != null && Number.isFinite(Number(mOv.heading_deg))) ? Number(mOv.heading_deg) : hdg;
    var effDmg = (mOv && mOv.damage != null && Number.isFinite(Number(mOv.damage))) ? Number(mOv.damage) : a.damage;
    return {
      t: t,
      segment_id: a.segment_id,
      xy: [a.xy[0] + (b.xy[0] - a.xy[0]) * u, a.xy[1] + (b.xy[1] - a.xy[1]) * u],
      state: a.state,
      heading_deg: effHdg,
      ring_phase: a.ring_phase,
      ring_clock: liveClkStr,
      ring_clock_sec: liveClkSec,
      ring_closing: a.ring_closing,
      squads_left: a.squads_left,
      players_left: a.players_left,
      damage: effDmg,
      kills: a.kills,
      assists: a.assists,
      gapKind: b.gapKind || a.gapKind || null
    };
  }

  function findSpreadAt(spreadPts, t, segId) {
    if (!spreadPts || !spreadPts.length) return null;
    var lo = 0, hi = spreadPts.length - 1;
    while (lo < hi) {
      var mid = (lo + hi) >> 1;
      if ((Number(spreadPts[mid].t) || 0) < t) lo = mid + 1;
      else hi = mid;
    }
    var best = null, bestDt = 3.5;
    for (var k = Math.max(0, lo - 2); k <= Math.min(spreadPts.length - 1, lo + 2); k++) {
      var p = spreadPts[k];
      if (segId != null && p.segment_id != null && Number(p.segment_id) !== Number(segId)) continue;
      var dt = Math.abs((Number(p.t) || 0) - t);
      if (dt < bestDt) {
        bestDt = dt;
        best = p;
      }
    }
    return best;
  }

  function interpolateRings(sp, t, pose) {
    var allAnchors = sp.allAnchors || sp.anchors || [];
    var rings = sp.distinctRings || [];
    var observedRings = sp.observedRings || [];
    var ringsByRound = sp.ringsByRound || {};
    var roundWindows = sp.roundWindows || {};
    var segId = pose ? pose.segment_id : null;

    var spreadInfo = findSpreadAt(sp.spreadPts, t, segId);
    var mateNearRecently = false;
    for (var mk = 0; sp.spreadPts && mk < sp.spreadPts.length; mk++) {
      var mp = sp.spreadPts[mk];
      if (segId != null && mp.segment_id != null && Number(mp.segment_id) !== Number(segId)) continue;
      if (Math.abs((Number(mp.t) || 0) - t) <= 6.0 && mp.nearest_mate_m != null && Number(mp.nearest_mate_m) <= 40.0) {
        mateNearRecently = true;
        break;
      }
    }
    var tm = [], tmSource = "fullmap";
    if (spreadInfo && Array.isArray(spreadInfo.mates_xy) && spreadInfo.mates_xy.length) {
      tm = spreadInfo.mates_xy;
      tmSource = "minimap";
    } else {
      for (var ai = 0; ai < allAnchors.length; ai++) {
        var at = Number(allAnchors[ai].t) || 0;
        if (at > t) break;
        if (t - at <= 130.0 && Array.isArray(allAnchors[ai].teammates_xy) && allAnchors[ai].teammates_xy.length) {
          tm = allAnchors[ai].teammates_xy;
        }
      }
    }
    function pack(cur, nxt, az, round, closing, prog) {
      var out = { current: cur, next: nxt, activeZone: az, activeRound: round, teammates: tm, teammateSource: tmSource, spreadInfo: spreadInfo };
      if (closing !== undefined) { out.isClosing = closing; out.closeProgress = prog; out.mateNearRecently = mateNearRecently; }
      return out;
    }

    // 优先按真实圈次精确对齐安全区 未观测轮次诚实返回空值绝不错位
    if (observedRings.length) {
      var activeRound = (pose && pose.ring_phase != null && Number.isFinite(Number(pose.ring_phase))) ? Number(pose.ring_phase) : null;
      if (activeRound === null) {
        var rwKeys = Object.keys(roundWindows).map(Number).sort(function (a, b) { return a - b; });
        for (var rk = 0; rk < rwKeys.length; rk++) {
          var rw = roundWindows[rwKeys[rk]];
          if (t >= rw.tStart - 1.5 && t <= rw.tEnd + 1.5) { activeRound = rw.round; break; }
        }
      }
      if (activeRound === null) return pack(null, null, null, null);
      var curRing = ringsByRound[activeRound] || null;
      if (!curRing) return pack(null, null, null, activeRound);
      var prevRing = ringsByRound[activeRound - 1] || null;
      var rwCur = roundWindows[activeRound] || null;
      var tClose = rwCur && rwCur.tClose != null ? rwCur.tClose : curRing.tClose;
      var tCloseEnd = rwCur && rwCur.tCloseEnd != null ? rwCur.tCloseEnd : (rwCur ? rwCur.tEnd : curRing.tEnd);
      var isClosingNow = Boolean((pose && pose.ring_closing) || (tClose != null && t >= tClose && t <= tCloseEnd + 1.0));
      var curTarget = { cx: curRing.cx, cy: curRing.cy, r: curRing.r, round: curRing.round };
      if (isClosingNow && tClose != null && tCloseEnd > tClose + 1.0) {
        var fromZone = prevRing || (activeRound === 1 ? { cx: 0.5, cy: 0.5, r: 0.72 } : null);
        if (fromZone) {
          var u = clamp((t - tClose) / Math.max(1e-6, tCloseEnd - tClose), 0, 1);
          return pack({
            cx: fromZone.cx + (curRing.cx - fromZone.cx) * u,
            cy: fromZone.cy + (curRing.cy - fromZone.cy) * u,
            r: Math.max(0, fromZone.r + (curRing.r - fromZone.r) * u)
          }, curTarget, curRing, activeRound, true, u);
        }
      }
      // 等待期 有上轮观测圈则外圈画上轮毒墙 虚线预告本轮安全区
      if (prevRing) return pack({ cx: prevRing.cx, cy: prevRing.cy, r: prevRing.r, round: prevRing.round }, curTarget, curRing, activeRound, false, 0);
      if (activeRound === 1 && (tClose == null || t < tClose)) {
        return pack({ cx: 0.5, cy: 0.5, r: 0.72, round: 0 }, curTarget, curRing, activeRound, false, 0);
      }
      return pack(curTarget, null, curRing, activeRound, false, 0);
    }

    if (!rings.length) return pack(null, null, null, null);
    var idx = -1;
    for (var i = 0; i < rings.length; i++) {
      if (rings[i].tFirst <= t) idx = i; else break;
    }
    if (idx < 0) return pack(null, null, null, null);
    var curR = rings[idx], nxtR = rings[idx + 1] || null;
    var curZone = { cx: curR.cx, cy: curR.cy, r: curR.r };
    if (nxtR && t > curR.tLast && t < nxtR.tFirst) {
      var u2 = clamp((t - curR.tLast) / Math.max(1e-6, nxtR.tFirst - curR.tLast), 0, 1);
      curZone = { cx: curR.cx + (nxtR.cx - curR.cx) * u2, cy: curR.cy + (nxtR.cy - curR.cy) * u2, r: Math.max(0, curR.r + (nxtR.r - curR.r) * u2) };
    }
    return pack(curZone, nxtR ? { cx: nxtR.cx, cy: nxtR.cy, r: nxtR.r } : null, curZone, null);
  }

  // 按时间查询观战队友姿态 仅在同一段观战轨迹内插值 严禁跨轨迹连接
  function findSpectatePoseAt(sp, t) {
    if (!sp || !Array.isArray(sp.spectateChains) || !sp.spectateChains.length) return null;
    var curT = Number(t);
    if (!Number.isFinite(curT)) return null;
    function pack(tr, xy, hdg, st) {
      return { t: curT, xy: [xy[0], xy[1]], heading_deg: hdg, legend: tr.legend, legend_zh: tr.legend_zh, track_id: tr.track_id, state: st || "spectate" };
    }
    for (var i = 0; i < sp.spectateChains.length; i++) {
      var tr = sp.spectateChains[i];
      if (!tr || !Array.isArray(tr.points) || !tr.points.length) continue;
      if (curT < tr.t_start - 0.001 || curT > tr.t_end + 0.001) continue;
      var pts = tr.points;
      if (curT < pts[0].t - 0.001 || curT > pts[pts.length - 1].t + 0.001) continue;
      if (pts.length === 1) return Math.abs(pts[0].t - curT) <= 4.0 ? pack(tr, pts[0].xy, pts[0].heading_deg, pts[0].state) : null;
      if (curT <= pts[0].t) return pack(tr, pts[0].xy, pts[0].heading_deg, pts[0].state);
      var last = pts[pts.length - 1];
      if (curT >= last.t) return pack(tr, last.xy, last.heading_deg, last.state);
      var lo = 0, hi = pts.length - 1;
      while (lo + 1 < hi) {
        var mid = (lo + hi) >> 1;
        if (pts[mid].t <= curT) lo = mid; else hi = mid;
      }
      var a = pts[lo], b = pts[hi];
      if (Math.abs(curT - a.t) < 0.001) return pack(tr, a.xy, a.heading_deg, a.state);
      if (Math.abs(b.t - curT) < 0.001) return pack(tr, b.xy, b.heading_deg, b.state);
      var span = b.t - a.t;
      if (span <= 0 || span > 4.0) return null;
      var u = clamp((curT - a.t) / span, 0, 1);
      var hdg = a.heading_deg;
      if (a.heading_deg != null && b.heading_deg != null) {
        hdg = (a.heading_deg + ((((b.heading_deg - a.heading_deg + 540) % 360) - 180) * u) + 360) % 360;
      }
      return pack(tr, [a.xy[0] + (b.xy[0] - a.xy[0]) * u, a.xy[1] + (b.xy[1] - a.xy[1]) * u], hdg, a.state);
    }
    return null;
  }

  window.EvoReplaySpatialModel = {
    SEG_COLORS: SEG_COLORS,
    EVENT_META: EVENT_META,
    MIN_ZOOM: MIN_ZOOM,
    MAX_ZOOM: MAX_ZOOM,
    clamp: clamp,
    clampCamera: clampCamera,
    resolvePregameWindow: resolvePregameWindow,
    fmtClock: fmtClock,
    fmtRingClock: fmtRingClock,
    compassDir: compassDir,
    validXY: validXY,
    unpackSamplesColumnar: unpackSamplesColumnar,
    findMicroOverlayAt: findMicroOverlayAt,
    installRovingToolbar: installRovingToolbar,
    prepareSpatialData: prepareSpatialData,
    findSampleAt: findSampleAt,
    findSpectatePoseAt: findSpectatePoseAt,
    evalRingClockAt: evalRingClockAt,
    interpolatePose: interpolatePose,
    findSpreadAt: findSpreadAt,
    interpolateRings: interpolateRings
  };
})();
