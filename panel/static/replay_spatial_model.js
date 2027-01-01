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
    var spreadObj = (replay.squad_spread && typeof replay.squad_spread === "object") ? replay.squad_spread : null;
    var spreadPts = (spreadObj && Array.isArray(spreadObj.points))
      ? spreadObj.points.slice().sort(function (a, b) { return (Number(a.t) || 0) - (Number(b.t) || 0); })
      : [];
    var slotHuesDeg = (spreadObj && Array.isArray(spreadObj.slot_hues_deg)) ? spreadObj.slot_hues_deg : [];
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

    // 解析观战轨迹 保留槽位与反哺队友位置 并与本人轨迹严格隔离
    var spectateChains = [];
    for (var sti = 0; sti < rawSpectate.length; sti++) {
      var st = rawSpectate[sti];
      if (!st || !Array.isArray(st.points) || !st.points.length) continue;
      var stSlot = (st.slot != null && Number.isFinite(Number(st.slot))) ? Number(st.slot) : null;
      var sPts = [];
      for (var spj = 0; spj < st.points.length; spj++) {
        var spt = st.points[spj];
        if (!spt || !validXY(spt.xy)) continue;
        var sT = Number(spt.t);
        if (!Number.isFinite(sT)) continue;
        var sMateInfo = extractPointMateMap(spt);
        var sMates = [];
        var sMateKeys = Object.keys(sMateInfo.map).map(Number).sort(function (x, y) { return x - y; });
        for (var smk = 0; smk < sMateKeys.length; smk++) {
          sMates.push(sMateInfo.map[sMateKeys[smk]]);
        }
        var sOorSlots = [];
        if (Array.isArray(spt.oor_slots)) {
          for (var sok = 0; sok < spt.oor_slots.length; sok++) {
            var sOor = spt.oor_slots[sok];
            if (!sOor || !Number.isFinite(Number(sOor.slot))) continue;
            var sBearing = (sOor.bearing_deg != null && Number.isFinite(Number(sOor.bearing_deg))) ? Number(sOor.bearing_deg) : null;
            sOorSlots.push({ slot: Number(sOor.slot), bearing_deg: sBearing });
          }
        }
        sPts.push({
          t: sT,
          xy: [Number(spt.xy[0]), Number(spt.xy[1])],
          state: spt.state || "spectate",
          heading_deg: spt.heading_deg != null && Number.isFinite(Number(spt.heading_deg)) ? Number(spt.heading_deg) : null,
          conf: spt.conf != null && Number.isFinite(Number(spt.conf)) ? Number(spt.conf) : null,
          mates: sMates,
          oor_slots: sOorSlots
        });
      }
      if (!sPts.length) continue;
      sPts.sort(function (a, b) { return a.t - b.t; });
      var stStart = Number.isFinite(Number(st.t_start)) ? Number(st.t_start) : sPts[0].t;
      var stEnd = Number.isFinite(Number(st.t_end)) ? Number(st.t_end) : sPts[sPts.length - 1].t;
      spectateChains.push({
        track_id: st.track_id != null ? st.track_id : ("spec-" + sti),
        slot: stSlot,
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
      slotHuesDeg: slotHuesDeg,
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

  // 按槽位提取单点队友坐标与状态 兼容旧版数组
  function extractPointMateMap(pt) {
    var map = {};
    if (!pt) return { map: map, hasStructured: false };
    if (Array.isArray(pt.mates)) {
      for (var i = 0; i < pt.mates.length; i++) {
        var m = pt.mates[i];
        if (!m || !validXY(m.xy)) continue;
        var slot = Number.isFinite(Number(m.slot)) ? Number(m.slot) : i;
        var st = (m.state === "knocked" || m.state === "lost_hold" || m.state === "estimated") ? m.state : "live";
        var distM = (m.dist_m != null && Number.isFinite(Number(m.dist_m))) ? Number(m.dist_m) : null;
        map[slot] = {
          slot: slot,
          xy: [Number(m.xy[0]), Number(m.xy[1])],
          dist_m: distM,
          state: st,
          source: m.source || "minimap"
        };
      }
      return { map: map, hasStructured: true };
    }
    if (Array.isArray(pt.mates_xy) && pt.mates_xy.length) {
      for (var j = 0; j < pt.mates_xy.length; j++) {
        var lxy = pt.mates_xy[j];
        if (!validXY(lxy)) continue;
        map[j] = {
          slot: j,
          xy: [Number(lxy[0]), Number(lxy[1])],
          dist_m: null,
          state: "live",
          source: "minimap"
        };
      }
    }
    return { map: map, hasStructured: false };
  }

  // 合并相邻插值端点的队友状态 倒地高于保持高于估算高于实时
  function mergeMateState(sa, sb) {
    if (sa === "knocked" || sb === "knocked") return "knocked";
    if (sa === "lost_hold" || sb === "lost_hold") return "lost_hold";
    if (sa === "estimated" || sb === "estimated") return "estimated";
    return "live";
  }

  // 按槽位进行队友轨迹插值 兼容旧版数组并提取视野外槽位与近距记录
  function interpolateTeammatesAt(sp, t, segId) {
    var allAnchors = (sp && (sp.allAnchors || sp.anchors)) || [];
    var spreadPts = (sp && Array.isArray(sp.spreadPts)) ? sp.spreadPts : [];
    var spreadInfo = findSpreadAt(spreadPts, t, segId);
    var mateNearRecently = false;
    var recentNearSlots = { 0: false, 1: false };
    var teammateSlots = [];
    var tmSource = "fullmap";
    var oorSlots = [];

    if (spreadPts.length) {
      // 二分查找当前时间两侧的同段扩散点
      var n = spreadPts.length;
      var lo = 0, hi = n;
      while (lo < hi) {
        var mid = (lo + hi) >> 1;
        if ((Number(spreadPts[mid].t) || 0) < t) lo = mid + 1;
        else hi = mid;
      }

      // 统计邻近时间窗内的近距槽位与旧版近距标记
      for (var bl = lo - 1; bl >= 0; bl--) {
        var mpL = spreadPts[bl];
        var dtL = t - (Number(mpL.t) || 0);
        if (dtL > 6.0) break;
        if (segId != null && mpL.segment_id != null && Number(mpL.segment_id) !== Number(segId)) continue;
        if (mpL.nearest_mate_m != null && Number(mpL.nearest_mate_m) <= 40.0) mateNearRecently = true;
        if (Array.isArray(mpL.mates)) {
          for (var ml = 0; ml < mpL.mates.length; ml++) {
            var mmL = mpL.mates[ml];
            if (mmL && Number.isFinite(Number(mmL.slot)) && mmL.dist_m != null && Number.isFinite(Number(mmL.dist_m)) && Number(mmL.dist_m) <= 35.0) {
              recentNearSlots[Number(mmL.slot)] = true;
            }
          }
        }
      }
      for (var br = lo; br < n; br++) {
        var mpR = spreadPts[br];
        var dtR = (Number(mpR.t) || 0) - t;
        if (dtR > 6.0) break;
        if (segId != null && mpR.segment_id != null && Number(mpR.segment_id) !== Number(segId)) continue;
        if (mpR.nearest_mate_m != null && Number(mpR.nearest_mate_m) <= 40.0) mateNearRecently = true;
        if (Array.isArray(mpR.mates)) {
          for (var mr = 0; mr < mpR.mates.length; mr++) {
            var mmR = mpR.mates[mr];
            if (mmR && Number.isFinite(Number(mmR.slot)) && mmR.dist_m != null && Number.isFinite(Number(mmR.dist_m)) && Number(mmR.dist_m) <= 35.0) {
              recentNearSlots[Number(mmR.slot)] = true;
            }
          }
        }
      }

      var leftPt = null;
      for (var li = lo - 1; li >= 0; li--) {
        var lp = spreadPts[li];
        if (t - (Number(lp.t) || 0) > 4.0) break;
        if (segId != null && lp.segment_id != null && Number(lp.segment_id) !== Number(segId)) continue;
        leftPt = lp;
        break;
      }
      var rightPt = null;
      for (var ri = lo; ri < n; ri++) {
        var rp = spreadPts[ri];
        if ((Number(rp.t) || 0) - t > 4.0) break;
        if (segId != null && rp.segment_id != null && Number(rp.segment_id) !== Number(segId)) continue;
        rightPt = rp;
        break;
      }

      var leftDt = leftPt ? (t - (Number(leftPt.t) || 0)) : Infinity;
      var rightDt = rightPt ? ((Number(rightPt.t) || 0) - t) : Infinity;
      var nearestPt = (leftDt <= rightDt) ? leftPt : rightPt;
      var nearestDt = Math.min(leftDt, rightDt);
      var infoA = extractPointMateMap(leftPt);
      var infoB = extractPointMateMap(rightPt);

      if (rightPt && rightDt <= 1e-6) {
        var exactKeys = Object.keys(infoB.map).map(Number).sort(function (x, y) { return x - y; });
        for (var ei = 0; ei < exactKeys.length; ei++) {
          var em = infoB.map[exactKeys[ei]];
          teammateSlots.push({
            slot: em.slot,
            xy: [em.xy[0], em.xy[1]],
            dist_m: em.dist_m,
            state: em.state,
            source: em.source
          });
        }
      } else if (infoA.hasStructured || infoB.hasStructured) {
        // 优先按槽位在相邻同段点间线性插值
        var sameSeg = Boolean(leftPt && rightPt && (leftPt.segment_id == null || rightPt.segment_id == null || Number(leftPt.segment_id) === Number(rightPt.segment_id)));
        var span = (leftPt && rightPt) ? ((Number(rightPt.t) || 0) - (Number(leftPt.t) || 0)) : Infinity;
        var canInterp = Boolean(sameSeg && leftPt !== rightPt && span > 1e-6 && span <= 4.0);
        var slotSet = {};
        var keysA = Object.keys(infoA.map);
        var keysB = Object.keys(infoB.map);
        for (var ka = 0; ka < keysA.length; ka++) slotSet[keysA[ka]] = true;
        for (var kb = 0; kb < keysB.length; kb++) slotSet[keysB[kb]] = true;
        var sortedSlots = Object.keys(slotSet).map(Number).sort(function (x, y) { return x - y; });
        for (var si = 0; si < sortedSlots.length; si++) {
          var s = sortedSlots[si];
          var ma = infoA.map[s] || null;
          var mb = infoB.map[s] || null;
          if (canInterp && infoA.hasStructured && infoB.hasStructured && ma && mb) {
            var u = clamp((t - (Number(leftPt.t) || 0)) / Math.max(1e-6, span), 0, 1);
            var dInterp = (ma.dist_m != null && mb.dist_m != null)
              ? (ma.dist_m + (mb.dist_m - ma.dist_m) * u)
              : (u <= 0.5 ? ma.dist_m : mb.dist_m);
            teammateSlots.push({
              slot: s,
              xy: [ma.xy[0] + (mb.xy[0] - ma.xy[0]) * u, ma.xy[1] + (mb.xy[1] - ma.xy[1]) * u],
              dist_m: dInterp,
              state: mergeMateState(ma.state, mb.state),
              source: u <= 0.5 ? ma.source : mb.source
            });
          } else {
            var useA = Boolean(ma && leftDt <= 2.5);
            var useB = Boolean(mb && rightDt <= 2.5);
            var chosen = (useA && useB) ? (leftDt <= rightDt ? ma : mb) : (useA ? ma : (useB ? mb : null));
            if (chosen) {
              teammateSlots.push({
                slot: s,
                xy: [chosen.xy[0], chosen.xy[1]],
                dist_m: chosen.dist_m,
                state: chosen.state,
                source: chosen.source
              });
            }
          }
        }
      } else if (nearestPt && nearestDt <= 2.5) {
        // 旧版无结构化队友字段时按最近单点取值
        var nInfo = (nearestPt === rightPt) ? infoB : infoA;
        var nKeys = Object.keys(nInfo.map).map(Number).sort(function (x, y) { return x - y; });
        for (var ni = 0; ni < nKeys.length; ni++) {
          var nm = nInfo.map[nKeys[ni]];
          teammateSlots.push({
            slot: nm.slot,
            xy: [nm.xy[0], nm.xy[1]],
            dist_m: nm.dist_m,
            state: nm.state,
            source: nm.source
          });
        }
      }

      // 保持缺失队友并跳过已阵亡槽位
      var deadSet = {};
      if (rightPt && rightDt <= 1e-6) {
        if (Array.isArray(rightPt.dead_slots)) {
          for (var dlr = 0; dlr < rightPt.dead_slots.length; dlr++) {
            if (Number.isFinite(Number(rightPt.dead_slots[dlr]))) deadSet[Number(rightPt.dead_slots[dlr])] = true;
          }
        }
      } else {
        if (leftPt && Array.isArray(leftPt.dead_slots)) {
          for (var dll = 0; dll < leftPt.dead_slots.length; dll++) {
            if (Number.isFinite(Number(leftPt.dead_slots[dll]))) deadSet[Number(leftPt.dead_slots[dll])] = true;
          }
        }
        if (nearestPt && nearestPt !== leftPt && Array.isArray(nearestPt.dead_slots)) {
          for (var dln = 0; dln < nearestPt.dead_slots.length; dln++) {
            if (Number.isFinite(Number(nearestPt.dead_slots[dln]))) deadSet[Number(nearestPt.dead_slots[dln])] = true;
          }
        }
      }
      var presentNow = {};
      for (var pni = 0; pni < teammateSlots.length; pni++) presentNow[teammateSlots[pni].slot] = true;
      for (var hs = 0; hs <= 1; hs++) {
        if (presentNow[hs] || deadSet[hs]) continue;
        for (var hbi = lo - 1; hbi >= 0; hbi--) {
          var hp = spreadPts[hbi];
          if (segId != null && hp.segment_id != null && Number(hp.segment_id) !== Number(segId)) continue;
          if (Array.isArray(hp.dead_slots) && hp.dead_slots.indexOf(hs) !== -1) break;
          var prevM = extractPointMateMap(hp).map[hs] || null;
          if (prevM) {
            teammateSlots.push({
              slot: hs,
              xy: [prevM.xy[0], prevM.xy[1]],
              dist_m: null,
              state: "lost_hold",
              source: "hold"
            });
            break;
          }
        }
      }
      teammateSlots.sort(function (x, y) { return x.slot - y.slot; });

      if (teammateSlots.length) {
        tmSource = "minimap";
      }

      // 仅过滤非保持态槽位 保留失联槽位方位提示
      var oorRef = (nearestPt && nearestDt <= 3.0) ? nearestPt : null;
      if (oorRef && Array.isArray(oorRef.oor_slots)) {
        var present = {};
        for (var pi = 0; pi < teammateSlots.length; pi++) {
          if (teammateSlots[pi].state !== "lost_hold") present[teammateSlots[pi].slot] = true;
        }
        for (var oi = 0; oi < oorRef.oor_slots.length; oi++) {
          var oItem = oorRef.oor_slots[oi];
          if (!oItem || !Number.isFinite(Number(oItem.slot))) continue;
          var oSlot = Number(oItem.slot);
          if (present[oSlot]) continue;
          var bDeg = (oItem.bearing_deg != null && Number.isFinite(Number(oItem.bearing_deg))) ? Number(oItem.bearing_deg) : null;
          oorSlots.push({ slot: oSlot, bearing_deg: bDeg });
        }
      }
    }

    if (!teammateSlots.length) {
      // 兜底读取大地图锚点队友位置
      var anchorTm = null;
      for (var ai = 0; ai < allAnchors.length; ai++) {
        var at = Number(allAnchors[ai].t) || 0;
        if (at > t) break;
        if (t - at <= 130.0 && Array.isArray(allAnchors[ai].teammates_xy) && allAnchors[ai].teammates_xy.length) {
          anchorTm = allAnchors[ai].teammates_xy;
        }
      }
      if (anchorTm) {
        tmSource = "fullmap";
        for (var ati = 0; ati < anchorTm.length; ati++) {
          if (!validXY(anchorTm[ati])) continue;
          teammateSlots.push({
            slot: ati,
            xy: [Number(anchorTm[ati][0]), Number(anchorTm[ati][1])],
            dist_m: null,
            state: "live",
            source: "fullmap"
          });
        }
      }
    }

    if (oorSlots.length && tmSource === "fullmap" && teammateSlots.length) {
      var fullPresent = {};
      for (var fpi = 0; fpi < teammateSlots.length; fpi++) {
        if (teammateSlots[fpi].state !== "lost_hold") fullPresent[teammateSlots[fpi].slot] = true;
      }
      oorSlots = oorSlots.filter(function (item) { return !fullPresent[item.slot]; });
    }

    return {
      teammateSlots: teammateSlots,
      teammates: teammateSlots.map(function (item) { return item.xy; }),
      teammateSource: tmSource,
      oorSlots: oorSlots,
      recentNearSlots: recentNearSlots,
      mateNearRecently: mateNearRecently,
      spreadInfo: spreadInfo
    };
  }

  function interpolateRings(sp, t, pose) {
    var rings = sp.distinctRings || [];
    var observedRings = sp.observedRings || [];
    var ringsByRound = sp.ringsByRound || {};
    var roundWindows = sp.roundWindows || {};
    var segId = pose ? pose.segment_id : null;

    var tmInfo = interpolateTeammatesAt(sp, t, segId);
    function pack(cur, nxt, az, round, closing, prog) {
      var out = {
        current: cur,
        next: nxt,
        activeZone: az,
        activeRound: round,
        teammates: tmInfo.teammates,
        teammateSlots: tmInfo.teammateSlots,
        teammateSource: tmInfo.teammateSource,
        oorSlots: tmInfo.oorSlots,
        recentNearSlots: tmInfo.recentNearSlots,
        mateNearRecently: tmInfo.mateNearRecently,
        spreadInfo: tmInfo.spreadInfo
      };
      if (closing !== undefined) { out.isClosing = closing; out.closeProgress = prog; }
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

  // 按时间查询观战队友姿态 同步插值反哺队友位置并排除视野外重复槽位
  function findSpectatePoseAt(sp, t) {
    if (!sp || !Array.isArray(sp.spectateChains) || !sp.spectateChains.length) return null;
    var curT = Number(t);
    if (!Number.isFinite(curT)) return null;
    function cloneMates(list) {
      if (!Array.isArray(list) || !list.length) return [];
      var out = [];
      for (var mi = 0; mi < list.length; mi++) {
        var m = list[mi];
        if (!m || !validXY(m.xy)) continue;
        out.push({
          slot: m.slot,
          xy: [m.xy[0], m.xy[1]],
          dist_m: m.dist_m != null && Number.isFinite(Number(m.dist_m)) ? Number(m.dist_m) : null,
          state: m.state || "live",
          source: m.source || "minimap"
        });
      }
      return out;
    }
    function filterOorSlots(oorList, matesList) {
      if (!Array.isArray(oorList) || !oorList.length) return [];
      // 仅过滤非保持态槽位 保留失联槽位方位提示
      var present = {};
      for (var pi = 0; pi < matesList.length; pi++) {
        if (matesList[pi].state !== "lost_hold") present[matesList[pi].slot] = true;
      }
      var out = [];
      for (var oi = 0; oi < oorList.length; oi++) {
        var oItem = oorList[oi];
        if (!oItem || !Number.isFinite(Number(oItem.slot))) continue;
        var oSlot = Number(oItem.slot);
        if (present[oSlot]) continue;
        var bDeg = (oItem.bearing_deg != null && Number.isFinite(Number(oItem.bearing_deg))) ? Number(oItem.bearing_deg) : null;
        out.push({ slot: oSlot, bearing_deg: bDeg });
      }
      return out;
    }
    // 未观测到队友时向前回扫最近已知队友作为保持态
    function appendMissingHoldMates(tr, fromIdx, matesList) {
      for (var hi = 0; hi < matesList.length; hi++) {
        if (tr.slot == null || Number(matesList[hi].slot) !== Number(tr.slot)) return matesList;
      }
      var trPts = tr.points;
      for (var bk = Math.min(fromIdx, trPts.length - 1); bk >= 0; bk--) {
        var bMap = extractPointMateMap(trPts[bk]).map;
        var bKeys = Object.keys(bMap).map(Number).sort(function (x, y) { return x - y; });
        var found = false;
        for (var bki = 0; bki < bKeys.length; bki++) {
          var bm = bMap[bKeys[bki]];
          if (tr.slot != null && Number(bm.slot) === Number(tr.slot)) continue;
          matesList.push({
            slot: bm.slot,
            xy: [bm.xy[0], bm.xy[1]],
            dist_m: null,
            state: "lost_hold",
            source: "hold"
          });
          found = true;
        }
        if (found) break;
      }
      return matesList;
    }
    function pack(tr, xy, hdg, st, mates, oorSlots) {
      var mList = Array.isArray(mates) ? mates : [];
      return {
        t: curT,
        slot: tr.slot != null ? tr.slot : null,
        xy: [xy[0], xy[1]],
        heading_deg: hdg,
        legend: tr.legend,
        legend_zh: tr.legend_zh,
        track_id: tr.track_id,
        state: st || "spectate",
        mates: mList,
        oor_slots: filterOorSlots(oorSlots, mList)
      };
    }
    for (var i = 0; i < sp.spectateChains.length; i++) {
      var tr = sp.spectateChains[i];
      if (!tr || !Array.isArray(tr.points) || !tr.points.length) continue;
      if (curT < tr.t_start - 0.001 || curT > tr.t_end + 0.001) continue;
      var pts = tr.points;
      if (curT < pts[0].t - 0.001 || curT > pts[pts.length - 1].t + 0.001) continue;
      if (pts.length === 1) {
        return Math.abs(pts[0].t - curT) <= 4.0
          ? pack(tr, pts[0].xy, pts[0].heading_deg, pts[0].state, appendMissingHoldMates(tr, 0, cloneMates(pts[0].mates)), pts[0].oor_slots)
          : null;
      }
      if (curT <= pts[0].t) return pack(tr, pts[0].xy, pts[0].heading_deg, pts[0].state, appendMissingHoldMates(tr, 0, cloneMates(pts[0].mates)), pts[0].oor_slots);
      var last = pts[pts.length - 1];
      if (curT >= last.t) return pack(tr, last.xy, last.heading_deg, last.state, appendMissingHoldMates(tr, pts.length - 1, cloneMates(last.mates)), last.oor_slots);
      var lo = 0, hi = pts.length - 1;
      while (lo + 1 < hi) {
        var mid = (lo + hi) >> 1;
        if (pts[mid].t <= curT) lo = mid; else hi = mid;
      }
      var a = pts[lo], b = pts[hi];
      if (Math.abs(curT - a.t) < 0.001) return pack(tr, a.xy, a.heading_deg, a.state, appendMissingHoldMates(tr, lo, cloneMates(a.mates)), a.oor_slots);
      if (Math.abs(b.t - curT) < 0.001) return pack(tr, b.xy, b.heading_deg, b.state, appendMissingHoldMates(tr, hi, cloneMates(b.mates)), b.oor_slots);
      var span = b.t - a.t;
      var leftDt = curT - a.t;
      var rightDt = b.t - curT;
      var mapA = extractPointMateMap(a).map;
      var mapB = extractPointMateMap(b).map;
      // 同轨长缺口保持上个已知姿态避免观战视角消失
      if (span <= 0 || span > 12.0) {
        var holdMates = [];
        var holdKeysA = Object.keys(mapA).map(Number).sort(function (x, y) { return x - y; });
        for (var hka = 0; hka < holdKeysA.length; hka++) {
          var hma = mapA[holdKeysA[hka]];
          holdMates.push({
            slot: hma.slot,
            xy: [hma.xy[0], hma.xy[1]],
            dist_m: leftDt <= 2.5 ? hma.dist_m : null,
            state: leftDt <= 2.5 ? hma.state : "lost_hold",
            source: leftDt <= 2.5 ? hma.source : "hold"
          });
        }
        appendMissingHoldMates(tr, lo, holdMates);
        return pack(tr, a.xy, a.heading_deg, "lost_hold", holdMates, a.oor_slots);
      }
      var u = clamp((curT - a.t) / span, 0, 1);
      var hdg = a.heading_deg;
      if (a.heading_deg != null && b.heading_deg != null) {
        hdg = (a.heading_deg + ((((b.heading_deg - a.heading_deg + 540) % 360) - 180) * u) + 360) % 360;
      }
      var poseState = (a.state === "lost_hold" || b.state === "lost_hold")
        ? "lost_hold"
        : ((span > 4.0 || a.state === "estimated" || b.state === "estimated") ? "estimated" : a.state);
      var slotSet = {};
      var keysA = Object.keys(mapA);
      var keysB = Object.keys(mapB);
      for (var ka = 0; ka < keysA.length; ka++) slotSet[keysA[ka]] = true;
      for (var kb = 0; kb < keysB.length; kb++) slotSet[keysB[kb]] = true;
      var sortedSlots = Object.keys(slotSet).map(Number).sort(function (x, y) { return x - y; });
      var interpMates = [];
      for (var si = 0; si < sortedSlots.length; si++) {
        var s = sortedSlots[si];
        var ma = mapA[s] || null;
        var mb = mapB[s] || null;
        if (ma && mb) {
          var dInterp = (ma.dist_m != null && mb.dist_m != null)
            ? (ma.dist_m + (mb.dist_m - ma.dist_m) * u)
            : (u <= 0.5 ? ma.dist_m : mb.dist_m);
          var mState = mergeMateState(ma.state, mb.state);
          if (span > 4.0 && mState === "live") mState = "estimated";
          interpMates.push({
            slot: s,
            xy: [ma.xy[0] + (mb.xy[0] - ma.xy[0]) * u, ma.xy[1] + (mb.xy[1] - ma.xy[1]) * u],
            dist_m: dInterp,
            state: mState,
            source: u <= 0.5 ? ma.source : mb.source
          });
        } else if (ma) {
          if (leftDt <= 2.5) {
            interpMates.push({
              slot: s,
              xy: [ma.xy[0], ma.xy[1]],
              dist_m: ma.dist_m,
              state: ma.state,
              source: ma.source
            });
          } else {
            interpMates.push({
              slot: s,
              xy: [ma.xy[0], ma.xy[1]],
              dist_m: null,
              state: "lost_hold",
              source: "hold"
            });
          }
        } else if (mb && rightDt <= 2.5) {
          interpMates.push({
            slot: s,
            xy: [mb.xy[0], mb.xy[1]],
            dist_m: mb.dist_m,
            state: mb.state,
            source: mb.source
          });
        }
      }
      appendMissingHoldMates(tr, lo, interpMates);
      var oorSrc = u <= 0.5 ? a.oor_slots : b.oor_slots;
      return pack(tr, [a.xy[0] + (b.xy[0] - a.xy[0]) * u, a.xy[1] + (b.xy[1] - a.xy[1]) * u], hdg, poseState, interpMates, oorSrc);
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
    interpolateTeammatesAt: interpolateTeammatesAt,
    interpolateRings: interpolateRings
  };
})();
