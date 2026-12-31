/* 赛后全景 2D 战术地图复盘组件（replay_tactical_map.js）
 * 零第三方依赖 Canvas 2D 渲染：轨迹回放 / 严格复活切段防假连线 / 缩圈动画 / 交火区高亮 / 朝向视锥 / 滚轮缩放平移。
 * 同时供独立赛后全景复盘页（/recordings/replay/view）与录像播放页（/recordings/watch）复用。
 */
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

  function clamp(v, lo, hi) {
    return Math.max(lo, Math.min(hi, v));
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

  /* 前端轻量连续态兜底 保证旧侧车文件也有无闪烁圈号 倒计时与队人数 */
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
    var validPh = [];
    for (var i = 0; i < n; i++) {
      var ph = pts[i].ring_phase != null && Number.isFinite(Number(pts[i].ring_phase)) ? Number(pts[i].ring_phase) : null;
      if (ph != null && ph >= 1 && ph <= 6) {
        pts[i].ring_phase = ph;
        validPh.push(i);
      } else {
        pts[i].ring_phase = null;
      }
    }
    if (validPh.length) {
      for (var vi = 0; vi + 1 < validPh.length; vi++) {
        var aIdx = validPh[vi], bIdx = validPh[vi + 1];
        for (var k = aIdx + 1; k < bIdx; k++) pts[k].ring_phase = pts[aIdx].ring_phase;
      }
      var fIdx = validPh[0];
      if (pts[fIdx].ring_phase === 1 && firstGround >= 0 && firstGround < fIdx && (pts[fIdx].t - pts[firstGround].t) <= 220) {
        for (var k0 = firstGround; k0 < fIdx; k0++) pts[k0].ring_phase = 1;
      }
      var lIdx = validPh[validPh.length - 1];
      for (var k1 = lIdx + 1; k1 < n; k1++) pts[k1].ring_phase = pts[lIdx].ring_phase;
    }

    function lockTZero(list) {
      if (list.length < 2) return list.length === 1 ? list[0] : null;
      var bestInl = [];
      for (var ti = 0; ti < list.length; ti++) {
        var inl = [];
        for (var tj = 0; tj < list.length; tj++) {
          if (Math.abs(list[tj] - list[ti]) <= 3.0) inl.push(list[tj]);
        }
        if (inl.length > bestInl.length) bestInl = inl;
      }
      if (bestInl.length < 2) return null;
      bestInl.sort(function (x, y) { return x - y; });
      return bestInl[Math.floor(bestInl.length / 2)];
    }

    // 识别跳轮后紧接下轮等待期的真实缩圈归属 例如成盒错过 R2 等待期但复活落在 R2 缩圈尾段
    var rawRuns = [];
    var rScan = 0;
    while (rScan < n) {
      var rp0 = pts[rScan].ring_phase;
      var rc0 = Boolean(pts[rScan].ring_closing);
      var rEnd = rScan;
      while (
        rEnd + 1 < n &&
        pts[rEnd + 1].ring_phase === rp0 &&
        Boolean(pts[rEnd + 1].ring_closing) === rc0 &&
        pts[rEnd + 1].t - pts[rEnd].t <= 12.0
      ) rEnd++;
      var maxS0 = rc0 ? 299 : 240;
      var tzs0 = [];
      for (var rkk = rScan; rkk <= rEnd; rkk++) {
        var sc0 = pts[rkk].ring_clock_sec;
        if (sc0 != null && Number.isFinite(Number(sc0)) && Number(sc0) >= 0 && Number(sc0) <= maxS0) {
          tzs0.push(pts[rkk].t + Number(sc0));
        }
      }
      rawRuns.push({
        i0: rScan,
        i1: rEnd,
        t0: pts[rScan].t,
        t1: pts[rEnd].t,
        phase: rp0,
        closing: rc0,
        tZero: lockTZero(tzs0)
      });
      rScan = rEnd + 1;
    }
    var firstCloseZeroByPh = {};
    for (var ri0 = 0; ri0 < rawRuns.length; ri0++) {
      var rr0 = rawRuns[ri0];
      if (rr0.phase != null && rr0.closing && rr0.tZero != null && firstCloseZeroByPh[rr0.phase] == null) {
        firstCloseZeroByPh[rr0.phase] = rr0.tZero;
      }
    }
    for (var ri1 = 0; ri1 < rawRuns.length; ri1++) {
      var rr1 = rawRuns[ri1];
      if (rr1.phase == null || !rr1.closing || rr1.tZero == null) continue;
      var baseZero = firstCloseZeroByPh[rr1.phase];
      if (baseZero == null || rr1.tZero <= baseZero + 40.0) continue;
      var nextWait = null;
      for (var ri2 = ri1 + 1; ri2 < rawRuns.length; ri2++) {
        if (rawRuns[ri2].phase != null && !rawRuns[ri2].closing && rawRuns[ri2].phase >= rr1.phase + 2) {
          nextWait = rawRuns[ri2];
          break;
        }
      }
      if (nextWait && nextWait.t0 - rr1.tZero <= 25.0 && nextWait.t0 >= rr1.tZero - 5.0) {
        var deducedPh = nextWait.phase - 1;
        for (var rfix = rr1.i0; rfix <= nextWait.i0 - 1; rfix++) {
          if (pts[rfix].t >= rr1.t0 - 1.0 && pts[rfix].t <= nextWait.t0) {
            pts[rfix].ring_phase = deducedPh;
          }
        }
      }
    }

    // 汇总每轮全局等待零点与缩圈零点 全场圈时统一 复活跳伞或短遮挡期间自动连续推算
    var waitZeros = {};
    var closeZeros = {};
    for (var phScan = 1; phScan <= 6; phScan++) {
      var wList = [], cList = [];
      for (var pIdx = 0; pIdx < n; pIdx++) {
        if (pts[pIdx].ring_phase !== phScan) continue;
        var scv = pts[pIdx].ring_clock_sec;
        if (scv == null || !Number.isFinite(Number(scv))) continue;
        var scNum = Number(scv);
        if (pts[pIdx].ring_closing) {
          if (scNum >= 0 && scNum <= 299) cList.push(pts[pIdx].t + scNum);
        } else {
          if (scNum >= 0 && scNum <= 240) wList.push(pts[pIdx].t + scNum);
        }
      }
      var wz = lockTZero(wList);
      var cz = lockTZero(cList);
      if (wz != null) waitZeros[phScan] = wz;
      if (cz != null) closeZeros[phScan] = cz;
    }

    for (var phFill = 1; phFill <= 6; phFill++) {
      var wZero = waitZeros[phFill];
      var cZero = closeZeros[phFill];
      var prevCZero = closeZeros[phFill - 1];
      if (wZero != null) {
        var wStart = prevCZero != null ? prevCZero + 0.5 : (firstGround >= 0 ? pts[firstGround].t : 0);
        for (var wf = 0; wf < n; wf++) {
          if (pts[wf].ring_phase !== phFill) continue;
          if (pts[wf].t >= wStart && pts[wf].t <= wZero + 0.4) {
            var wRem = clamp(Math.round(wZero - pts[wf].t), 0, 240);
            pts[wf].ring_closing = false;
            pts[wf].ring_clock_sec = wRem;
            pts[wf].ring_clock = fmtRingClock(wRem);
          }
        }
      }
      if (cZero != null) {
        var cStart = wZero != null ? wZero + 0.5 : null;
        if (cStart == null) {
          for (var cf0 = 0; cf0 < n; cf0++) {
            if (pts[cf0].ring_phase === phFill && pts[cf0].ring_closing) {
              cStart = pts[cf0].t;
              break;
            }
          }
        }
        if (cStart != null && cZero > cStart + 2.0) {
          for (var cf = 0; cf < n; cf++) {
            if (pts[cf].t >= cStart && pts[cf].t <= cZero + 0.4) {
              if (pts[cf].ring_phase == null || pts[cf].ring_phase === phFill) {
                var cRem = clamp(Math.round(cZero - pts[cf].t), 0, 299);
                pts[cf].ring_phase = phFill;
                pts[cf].ring_closing = true;
                pts[cf].ring_clock_sec = cRem;
                pts[cf].ring_clock = fmtRingClock(cRem);
              }
            }
          }
        }
      }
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

  function prepareSpatialData(replay) {
    var samples = Array.isArray(replay.samples) ? replay.samples : [];
    var anchors = Array.isArray(replay.fullmap_anchors) ? replay.fullmap_anchors : [];
    var fights = Array.isArray(replay.fights) ? replay.fights : [];
    var events = Array.isArray(replay.events) ? replay.events : [];
    var segments = Array.isArray(replay.segments) ? replay.segments : [];
    var ringDecisions = Array.isArray(replay.ring_decisions) ? replay.ring_decisions : [];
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

    return {
      pts: pts,
      chains: chains,
      segBounds: Object.keys(segBounds).sort(function (a, b) { return Number(a) - Number(b); }).map(function (k) { return segBounds[k]; }),
      allAnchors: allAnchors,
      anchors: ringAnchors,
      distinctRings: distinctRings,
      closeWindows: closeWindows,
      ringDecisions: ringDecisions,
      observedRings: observedRings,
      ringsByRound: ringsByRound,
      roundWindows: roundWindows,
      spreadPts: spreadPts,
      mapSpanMeters: mapSpanMeters,
      fights: fightZones,
      events: mappedEvents,
      segments: segments,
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

  function interpolatePose(pts, t) {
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
    return {
      t: t,
      segment_id: a.segment_id,
      xy: [a.xy[0] + (b.xy[0] - a.xy[0]) * u, a.xy[1] + (b.xy[1] - a.xy[1]) * u],
      state: a.state,
      heading_deg: hdg,
      ring_phase: a.ring_phase,
      ring_clock: liveClkStr,
      ring_clock_sec: liveClkSec,
      ring_closing: a.ring_closing,
      squads_left: a.squads_left,
      players_left: a.players_left,
      damage: a.damage,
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
    var windows = sp.closeWindows || [];
    var observedRings = sp.observedRings || [];
    var ringsByRound = sp.ringsByRound || {};
    var roundWindows = sp.roundWindows || {};

    function hasRecentCloseMate(spreadPts, t, segId, maxWinSec, maxDistM) {
      if (!spreadPts || !spreadPts.length) return false;
      for (var k = 0; k < spreadPts.length; k++) {
        var p = spreadPts[k];
        if (segId != null && p.segment_id != null && Number(p.segment_id) !== Number(segId)) continue;
        var dt = Math.abs((Number(p.t) || 0) - t);
        if (dt <= maxWinSec && p.nearest_mate_m != null && Number(p.nearest_mate_m) <= maxDistM) {
          return true;
        }
      }
      return false;
    }

    // 优先使用实时小地图队友估算坐标（±3.5s），缺失时回退至最近 130s 内的大地图锚点队友位置
    var spreadInfo = findSpreadAt(sp.spreadPts, t, pose ? pose.segment_id : null);
    var mateNearRecently = hasRecentCloseMate(sp.spreadPts, t, pose ? pose.segment_id : null, 6.0, 40.0);
    var tm = [];
    var tmSource = "fullmap";
    if (spreadInfo && Array.isArray(spreadInfo.mates_xy) && spreadInfo.mates_xy.length) {
      tm = spreadInfo.mates_xy;
      tmSource = "minimap";
    } else {
      for (var ai = 0; ai < allAnchors.length; ai++) {
        var at = Number(allAnchors[ai].t) || 0;
        if (at <= t) {
          if (t - at <= 130.0 && Array.isArray(allAnchors[ai].teammates_xy) && allAnchors[ai].teammates_xy.length) {
            tm = allAnchors[ai].teammates_xy;
            tmSource = "fullmap";
          }
        } else {
          break;
        }
      }
    }

    // 优先按真实圈次（ring_phase / ring_decisions）精确对齐安全区：
    // 1) 未观测到安全区的轮次（例如无 R1 半径或未按 M）诚实返回 null，绝不把 R2/R3 错位提前画到开局；
    // 2) 已观测到的轮次在等待期显示本轮安全区，缩圈期在上一观测圈 -> 本轮安全区之间单调平滑缩放。
    if (observedRings.length) {
      var activeRound = (pose && pose.ring_phase != null && Number.isFinite(Number(pose.ring_phase)))
        ? Number(pose.ring_phase)
        : null;
      if (activeRound === null) {
        var rwKeys = Object.keys(roundWindows).map(Number).sort(function (a, b) { return a - b; });
        for (var rk = 0; rk < rwKeys.length; rk++) {
          var rw = roundWindows[rwKeys[rk]];
          if (t >= rw.tStart - 1.5 && t <= rw.tEnd + 1.5) {
            activeRound = rw.round;
            break;
          }
        }
      }
      if (activeRound === null) {
        return { current: null, next: null, activeZone: null, activeRound: null, teammates: tm, teammateSource: tmSource, spreadInfo: spreadInfo };
      }
      var curRing = ringsByRound[activeRound] || null;
      if (!curRing) {
        return { current: null, next: null, activeZone: null, activeRound: activeRound, teammates: tm, teammateSource: tmSource, spreadInfo: spreadInfo };
      }
      var prevRing = ringsByRound[activeRound - 1] || null;
      var rwCur = roundWindows[activeRound] || null;
      var tClose = rwCur && rwCur.tClose != null ? rwCur.tClose : curRing.tClose;
      var tCloseEnd = rwCur && rwCur.tCloseEnd != null ? rwCur.tCloseEnd : (rwCur ? rwCur.tEnd : curRing.tEnd);
      var isClosingNow = Boolean(
        (pose && pose.ring_closing) ||
        (tClose != null && t >= tClose && t <= tCloseEnd + 1.0)
      );
      if (isClosingNow && tClose != null && tCloseEnd > tClose + 1.0) {
        var fromZone = prevRing || (activeRound === 1 ? { cx: 0.5, cy: 0.5, r: 0.72 } : null);
        if (fromZone) {
          var u = clamp((t - tClose) / Math.max(1e-6, tCloseEnd - tClose), 0, 1);
          var interp = {
            cx: fromZone.cx + (curRing.cx - fromZone.cx) * u,
            cy: fromZone.cy + (curRing.cy - fromZone.cy) * u,
            r: Math.max(0, fromZone.r + (curRing.r - fromZone.r) * u)
          };
          return {
            current: interp,
            next: { cx: curRing.cx, cy: curRing.cy, r: curRing.r, round: curRing.round },
            activeZone: curRing,
            activeRound: activeRound,
            isClosing: true,
            closeProgress: u,
            teammates: tm,
            teammateSource: tmSource,
            spreadInfo: spreadInfo,
            mateNearRecently: mateNearRecently
          };
        }
      }
      // 等待期 有上轮已观测圈则外圈画上轮毒墙 虚线预告本轮安全区 否则直接展示本轮目标圈
      if (prevRing) {
        return {
          current: { cx: prevRing.cx, cy: prevRing.cy, r: prevRing.r, round: prevRing.round },
          next: { cx: curRing.cx, cy: curRing.cy, r: curRing.r, round: curRing.round },
          activeZone: curRing,
          activeRound: activeRound,
          isClosing: false,
          closeProgress: 0,
          teammates: tm,
          teammateSource: tmSource,
          spreadInfo: spreadInfo,
          mateNearRecently: mateNearRecently
        };
      }
      if (activeRound === 1 && (tClose == null || t < tClose)) {
        return {
          current: { cx: 0.5, cy: 0.5, r: 0.72, round: 0 },
          next: { cx: curRing.cx, cy: curRing.cy, r: curRing.r, round: curRing.round },
          activeZone: curRing,
          activeRound: activeRound,
          isClosing: false,
          closeProgress: 0,
          teammates: tm,
          teammateSource: tmSource,
          spreadInfo: spreadInfo,
          mateNearRecently: mateNearRecently
        };
      }
      return {
        current: { cx: curRing.cx, cy: curRing.cy, r: curRing.r, round: curRing.round },
        next: null,
        activeZone: curRing,
        activeRound: activeRound,
        isClosing: false,
        closeProgress: 0,
        teammates: tm,
        teammateSource: tmSource,
        spreadInfo: spreadInfo,
        mateNearRecently: mateNearRecently
      };
    }

    if (!rings.length) {
      return { current: null, next: null, activeZone: null, activeRound: null, teammates: tm, teammateSource: tmSource, spreadInfo: spreadInfo };
    }

    // 兼容无 ring_decisions 的旧版样例
    var idx = -1;
    for (var i = 0; i < rings.length; i++) {
      if (rings[i].tFirst <= t) idx = i;
      else break;
    }
    if (idx < 0) {
      return { current: null, next: null, activeZone: null, activeRound: null, teammates: tm, teammateSource: tmSource, spreadInfo: spreadInfo };
    }
    var curR = rings[idx];
    var nxtR = rings[idx + 1] || null;
    var curZone = { cx: curR.cx, cy: curR.cy, r: curR.r };
    if (nxtR && t > curR.tLast && t < nxtR.tFirst) {
      var u2 = clamp((t - curR.tLast) / Math.max(1e-6, nxtR.tFirst - curR.tLast), 0, 1);
      curZone = {
        cx: curR.cx + (nxtR.cx - curR.cx) * u2,
        cy: curR.cy + (nxtR.cy - curR.cy) * u2,
        r: Math.max(0, curR.r + (nxtR.r - curR.r) * u2)
      };
    }
    return {
      current: curZone,
      next: nxtR ? { cx: nxtR.cx, cy: nxtR.cy, r: nxtR.r } : null,
      activeZone: curZone,
      activeRound: null,
      teammates: tm,
      teammateSource: tmSource,
      spreadInfo: spreadInfo
    };
  }

  function mount(host, opts) {
    if (!host) return null;
    opts = opts || {};

    host.innerHTML =
      '<div class="rmap-shell">' +
        '<div class="rmap-head">' +
          '<div class="rmap-title-wrap">' +
            '<div class="rmap-title-row">' +
              '<strong class="rmap-map-name">2D 战术轨迹</strong>' +
              '<div class="rmap-squad" data-rmap-squad hidden></div>' +
            '</div>' +
            '<span class="rmap-sub num" data-rmap-sub></span>' +
          '</div>' +
          '<div class="rmap-toolbar" role="toolbar" focusgroup="toolbar wrap" aria-label="地图视图模式">' +
            '<div role="group" aria-label="显示模式" class="rmap-seg">' +
              '<button type="button" data-mode="trail" aria-pressed="true">轨迹</button>' +
              '<button type="button" data-mode="full" aria-pressed="false">全图</button>' +
              '<button type="button" data-mode="fights" aria-pressed="false">交火区</button>' +
            '</div>' +
            '<span role="separator" aria-orientation="vertical" class="rmap-sep"></span>' +
            '<div role="group" aria-label="视角控制" class="rmap-seg">' +
              '<button type="button" data-all-rings="1" aria-pressed="false" title="同屏叠加所有已观测安全区（R1–R6）">全圈</button>' +
              '<button type="button" data-follow="1" aria-pressed="true" title="播放时镜头自动跟随玩家">跟随</button>' +
              '<button type="button" data-zoom="in" aria-label="放大地图" title="放大">+</button>' +
              '<button type="button" data-zoom="out" aria-label="缩小地图" title="缩小">−</button>' +
              '<button type="button" data-zoom="reset" aria-label="重置视角" title="重置视角">重置</button>' +
            '</div>' +
          '</div>' +
        '</div>' +
        '<div class="rmap-stage">' +
          '<canvas class="rmap-canvas" aria-label="赛后 2D 战术轨迹与缩圈复盘画布"></canvas>' +
          '<div class="rmap-hud-tl" data-rmap-tl></div>' +
          '<div class="rmap-hud-bl num" data-rmap-bl></div>' +
          '<div class="rmap-hover-card" data-rmap-hover hidden aria-hidden="true"></div>' +
        '</div>' +
        '<div class="rmap-legend" aria-label="图例">' +
          '<span class="rmap-leg-item"><i class="rmap-dot rmap-dot-seg0"></i>移动轨迹</span>' +
          '<span class="rmap-leg-item"><i class="rmap-dash"></i>跳伞 / 估算</span>' +
          '<span class="rmap-leg-item" data-leg-respawn hidden><i class="rmap-dot rmap-dot-seg1"></i>复活后</span>' +
          '<span class="rmap-leg-item" data-leg-anchors hidden><i class="rmap-dot rmap-dot-anchor"></i>大地图校准</span>' +
          '<span class="rmap-leg-item"><i class="rmap-dot rmap-dot-ring"></i>安全区</span>' +
          '<span class="rmap-leg-item"><i class="rmap-dot rmap-dot-kill"></i>击杀</span>' +
          '<span class="rmap-leg-item"><i class="rmap-dot rmap-dot-knock"></i>击倒</span>' +
          '<span class="rmap-leg-item"><i class="rmap-dot rmap-dot-fight"></i>交火区</span>' +
        '</div>' +
        '<p class="sr-only" role="status" data-rmap-live></p>' +
      '</div>';

    var canvas = host.querySelector(".rmap-canvas");
    var toolbar = host.querySelector(".rmap-toolbar");
    var nameEl = host.querySelector(".rmap-map-name");
    var squadEl = host.querySelector("[data-rmap-squad]");
    var subEl = host.querySelector("[data-rmap-sub]");
    var tlEl = host.querySelector("[data-rmap-tl]");
    var blEl = host.querySelector("[data-rmap-bl]");
    var hoverEl = host.querySelector("[data-rmap-hover]");
    var respawnLeg = host.querySelector("[data-leg-respawn]");
    var anchorsLeg = host.querySelector("[data-leg-anchors]");
    var liveEl = host.querySelector("[data-rmap-live]");
    var modeBtns = Array.prototype.slice.call(host.querySelectorAll("button[data-mode]"));
    var allRingsBtn = host.querySelector("button[data-all-rings]");
    var followBtn = host.querySelector("button[data-follow]");
    var legendCatalog = (opts.legendCatalog && typeof opts.legendCatalog === "object") ? opts.legendCatalog : {};

    installRovingToolbar(toolbar);

    var state = {
      replay: null,
      spatial: null,
      mode: "trail",
      allRings: false,
      focusRound: null,
      follow: true,
      t: 0,
      zoom: 1,
      panX: 0.5,
      panY: 0.5,
      backdropImg: null,
      backdropSlug: null,
      activeFightId: null,
      drag: null,
      raf: 0,
      smoothHeading: null,
      pointerCss: null,
      hoverKey: null,
      hoverScale: 1.0,
      hoverEntities: [],
      lastTlHtml: "",
      lastBlHtml: "",
      lastHoverKey: ""
    };

    function resolveLegend(raw) {
      if (!raw || typeof raw !== "string") return null;
      var k = raw.trim();
      return legendCatalog[k] || legendCatalog[k.toLowerCase()] || legendCatalog[k.toLowerCase().replace(/\s+/g, "_")] || null;
    }

    function renderSquadBadges(replay) {
      if (!squadEl) return;
      squadEl.innerHTML = "";
      var match = (replay && replay.match) || {};
      var selfRaw = match.legend_zh || match.legend || match.legend_en ||
        (replay && replay.model_meta && replay.model_meta.legend) || "";
      var tmList = Array.isArray(match.teammates_legend_zh) && match.teammates_legend_zh.length
        ? match.teammates_legend_zh
        : (Array.isArray(match.teammates_legend) ? match.teammates_legend : []);
      var entries = [];
      if (selfRaw) entries.push({ raw: selfRaw, self: true });
      for (var i = 0; i < tmList.length && i < 2; i++) {
        if (tmList[i]) entries.push({ raw: tmList[i], self: false });
      }
      if (!entries.length) {
        squadEl.hidden = true;
        return;
      }
      for (var j = 0; j < entries.length; j++) {
        var leg = resolveLegend(entries[j].raw);
        var chip = document.createElement("span");
        chip.className = entries[j].self ? "rmap-squad-chip is-self" : "rmap-squad-chip";
        if (leg && leg.url) {
          var icon = document.createElement("span");
          icon.className = "legend-icon";
          icon.style.setProperty("--icon", 'url("' + leg.url + '")');
          icon.setAttribute("aria-hidden", "true");
          chip.appendChild(icon);
        }
        var label = document.createElement("span");
        label.textContent = leg ? leg.name : entries[j].raw;
        chip.appendChild(label);
        squadEl.appendChild(chip);
      }
      squadEl.hidden = false;
    }

    function setAllRings(on) {
      state.allRings = Boolean(on);
      if (allRingsBtn) allRingsBtn.setAttribute("aria-pressed", state.allRings ? "true" : "false");
      if (liveEl) liveEl.textContent = state.allRings ? "已开启全圈同屏对照" : "已关闭全圈同屏对照";
      scheduleDraw();
    }

    function setFollow(on) {
      state.follow = Boolean(on);
      if (followBtn) followBtn.setAttribute("aria-pressed", state.follow ? "true" : "false");
      if (state.follow && state.spatial) {
        var p = interpolatePose(state.spatial.pts, state.t);
        if (p && p.xy) {
          state.panX = p.xy[0];
          state.panY = p.xy[1];
          if (state.zoom < 1.8) state.zoom = 2.4;
        }
      }
      scheduleDraw();
    }

    function worldToScreen(wx, wy, size) {
      var sx = (wx - state.panX) * state.zoom * size + size * 0.5;
      var sy = (wy - state.panY) * state.zoom * size + size * 0.5;
      return [sx, sy];
    }

    function screenToWorld(sx, sy, size) {
      return [
        (sx - size * 0.5) / (state.zoom * size) + state.panX,
        (sy - size * 0.5) / (state.zoom * size) + state.panY
      ];
    }

    function fitToTrajectory() {
      var sp = state.spatial;
      if (!sp || !sp.pts.length) {
        state.zoom = 1;
        state.panX = 0.5;
        state.panY = 0.5;
        return;
      }
      var minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
      for (var i = 0; i < sp.pts.length; i++) {
        var xy = sp.pts[i].xy;
        if (!xy) continue;
        if (xy[0] < minX) minX = xy[0];
        if (xy[0] > maxX) maxX = xy[0];
        if (xy[1] < minY) minY = xy[1];
        if (xy[1] > maxY) maxY = xy[1];
      }
      if (!Number.isFinite(minX)) {
        state.zoom = 1;
        state.panX = 0.5;
        state.panY = 0.5;
        return;
      }
      var span = Math.max(0.18, maxX - minX, maxY - minY);
      state.panX = clamp((minX + maxX) * 0.5, 0.05, 0.95);
      state.panY = clamp((minY + maxY) * 0.5, 0.05, 0.95);
      state.zoom = clamp(0.78 / span, 1.0, 4.5);
    }

    function resetFullView() {
      state.zoom = 1.0;
      state.panX = 0.5;
      state.panY = 0.5;
    }

    function loadBackdrop(slug) {
      if (!slug || !opts.mapImageUrlTemplate) {
        state.backdropImg = null;
        state.backdropSlug = null;
        return;
      }
      if (state.backdropSlug === slug) return;
      state.backdropSlug = slug;
      state.backdropImg = null;
      var img = new Image();
      img.decoding = "async";
      img.onload = function () {
        if (state.backdropSlug === slug) {
          state.backdropImg = img;
          scheduleDraw();
        }
      };
      img.onerror = function () {
        if (state.backdropSlug === slug) {
          state.backdropImg = null;
          scheduleDraw();
        }
      };
      img.src = opts.mapImageUrlTemplate.replace("__SLUG__", encodeURIComponent(slug));
    }

    function setMode(mode) {
      if (mode !== "trail" && mode !== "full" && mode !== "fights") return;
      state.mode = mode;
      modeBtns.forEach(function (b) {
        b.setAttribute("aria-pressed", b.dataset.mode === mode ? "true" : "false");
      });
      if (mode === "full") resetFullView();
      else if (mode === "trail" || mode === "fights") fitToTrajectory();
      if (liveEl) {
        liveEl.textContent = mode === "full" ? "已切换至全图视角" : (mode === "fights" ? "已切换至交火区高亮模式" : "已切换至轨迹复盘模式");
      }
      scheduleDraw();
    }

    function scheduleDraw() {
      if (state.raf) return;
      state.raf = requestAnimationFrame(function () {
        state.raf = 0;
        draw();
      });
    }

    function draw() {
      if (!canvas) return;
      var dpr = Math.max(1, Math.min(2, window.devicePixelRatio || 1));
      var cssSize = Math.max(260, Math.round(canvas.clientWidth || 480));
      if (canvas.width !== Math.round(cssSize * dpr) || canvas.height !== Math.round(cssSize * dpr)) {
        canvas.width = Math.round(cssSize * dpr);
        canvas.height = Math.round(cssSize * dpr);
      }
      var ctx = canvas.getContext("2d");
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

      var isLight = document.documentElement.dataset.theme === "light";
      var bgColor = isLight ? "#EFEFE9" : "#0B0E14";
      var gridMajor = isLight ? "rgba(23, 25, 30, 0.11)" : "rgba(148, 163, 184, 0.13)";
      var gridMinor = isLight ? "rgba(23, 25, 30, 0.05)" : "rgba(148, 163, 184, 0.05)";
      var labelColor = isLight ? "rgba(23, 25, 30, 0.45)" : "rgba(148, 163, 184, 0.48)";
      var textStrong = isLight ? "#17191E" : "#ECEEF2";

      ctx.fillStyle = bgColor;
      ctx.fillRect(0, 0, cssSize, cssSize);

      var sp = state.spatial;
      var curT = state.t;
      var pose = sp ? interpolatePose(sp.pts, curT) : null;
      // 在底图与前景渲染之前先完成跟随镜头插值 消除底图和轨迹之间的错帧抖动
      if (sp && state.follow && pose && pose.xy && !state.drag) {
        var fdx = pose.xy[0] - state.panX;
        var fdy = pose.xy[1] - state.panY;
        var fdist = Math.hypot(fdx, fdy);
        if (fdist > 0.14) {
          state.panX = pose.xy[0];
          state.panY = pose.xy[1];
        } else if (fdist > 0.00025) {
          state.panX += fdx * 0.22;
          state.panY += fdy * 0.22;
          scheduleDraw();
        } else {
          state.panX = pose.xy[0];
          state.panY = pose.xy[1];
        }
      }

      // 1. 可选本地底图 或 战术坐标系网格
      var tl = worldToScreen(0, 0, cssSize);
      var br = worldToScreen(1, 1, cssSize);
      var mapW = br[0] - tl[0], mapH = br[1] - tl[1];
      if (state.backdropImg) {
        ctx.save();
        ctx.globalAlpha = isLight ? 0.85 : 0.72;
        ctx.drawImage(state.backdropImg, tl[0], tl[1], mapW, mapH);
        ctx.restore();
      } else {
        // 细密战术雷达网（8x8 主格 + 32x32 细格 + 经纬标尺）
        ctx.strokeStyle = gridMinor;
        ctx.lineWidth = 1;
        ctx.beginPath();
        for (var g32 = 0; g32 <= 32; g32++) {
          if (g32 % 4 === 0) continue;
          var p32 = g32 / 32;
          var gx = worldToScreen(p32, 0, cssSize)[0];
          var gy = worldToScreen(0, p32, cssSize)[1];
          ctx.moveTo(gx, tl[1]); ctx.lineTo(gx, br[1]);
          ctx.moveTo(tl[0], gy); ctx.lineTo(br[0], gy);
        }
        ctx.stroke();

        ctx.strokeStyle = gridMajor;
        ctx.lineWidth = 1;
        ctx.beginPath();
        var cols = "ABCDEFGH";
        ctx.fillStyle = labelColor;
        ctx.font = '600 10px "Chakra Petch", sans-serif';
        for (var g8 = 0; g8 <= 8; g8++) {
          var p8 = g8 / 8;
          var mx = worldToScreen(p8, 0, cssSize)[0];
          var my = worldToScreen(0, p8, cssSize)[1];
          ctx.moveTo(mx, tl[1]); ctx.lineTo(mx, br[1]);
          ctx.moveTo(tl[0], my); ctx.lineTo(br[0], my);
          if (g8 < 8) {
            var midX = worldToScreen((g8 + 0.5) / 8, 0.015, cssSize);
            ctx.fillText(cols[g8], midX[0] - 3, Math.max(12, tl[1] + 13));
            var midY = worldToScreen(0.012, (g8 + 0.5) / 8, cssSize);
            ctx.fillText(String(g8 + 1), Math.max(6, tl[0] + 6), midY[1] + 3);
          }
        }
        ctx.stroke();
      }

      // 世界边界细框
      ctx.strokeStyle = gridMajor;
      ctx.lineWidth = 1.2;
      ctx.strokeRect(tl[0], tl[1], mapW, mapH);

      if (!sp) return;

      // 2. 缩圈动画（毒圈外部轻染色 + 当前安全区圈 + 下阶段目标白圈）
      var rings = interpolateRings(sp, curT, pose);
      var showAllRings = state.allRings || state.mode === "full" || state.focusRound != null;
      if (rings.current) {
        var rc = worldToScreen(rings.current.cx, rings.current.cy, cssSize);
        var rr = rings.current.r * state.zoom * cssSize;
        var ringClosingAnim = Boolean(rings.isClosing);
        if (rr > 0.5) {
          ctx.save();
          ctx.beginPath();
          ctx.rect(0, 0, cssSize, cssSize);
          ctx.arc(rc[0], rc[1], rr, 0, Math.PI * 2, true);
          ctx.fillStyle = ringClosingAnim
            ? (isLight ? "rgba(220, 38, 38, 0.12)" : "rgba(255, 82, 66, 0.16)")
            : (isLight ? "rgba(217, 54, 54, 0.08)" : "rgba(255, 90, 90, 0.10)");
          ctx.fill("evenodd");
          ctx.restore();

          /* 缩圈中叠加强化毒墙光晕与柔和收缩脉冲环 */
          if (ringClosingAnim) {
            ctx.save();
            ctx.strokeStyle = "rgba(255, 98, 68, 0.28)";
            ctx.lineWidth = 6.0;
            ctx.beginPath();
            ctx.arc(rc[0], rc[1], rr, 0, Math.PI * 2);
            ctx.stroke();
            var reduceAnim = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
            if (!reduceAnim && rr > 14) {
              var pulsePhase = (performance.now() % 1800) / 1800;
              var pr = Math.max(4, rr - pulsePhase * Math.min(18, rr * 0.22));
              ctx.strokeStyle = "rgba(255, 138, 91, " + ((1 - pulsePhase) * 0.45).toFixed(3) + ")";
              ctx.lineWidth = 1.2;
              ctx.beginPath();
              ctx.arc(rc[0], rc[1], pr, 0, Math.PI * 2);
              ctx.stroke();
            }
            ctx.restore();
          }

          ctx.strokeStyle = ringClosingAnim ? "rgba(255, 102, 68, 0.96)" : "rgba(255, 118, 87, 0.85)";
          ctx.lineWidth = ringClosingAnim ? 2.2 : 1.8;
          ctx.beginPath();
          ctx.arc(rc[0], rc[1], rr, 0, Math.PI * 2);
          ctx.stroke();
        } else {
          // 6 圈归零终点靶心
          ctx.strokeStyle = "rgba(255, 90, 90, 0.9)";
          ctx.lineWidth = 1.5;
          ctx.beginPath();
          ctx.arc(rc[0], rc[1], 5, 0, Math.PI * 2);
          ctx.stroke();
        }
      }
      if (rings.next) {
        var rn = worldToScreen(rings.next.cx, rings.next.cy, cssSize);
        var rnr = rings.next.r * state.zoom * cssSize;
        ctx.save();
        ctx.setLineDash([5, 4]);
        ctx.strokeStyle = isLight ? "rgba(34, 102, 204, 0.78)" : "rgba(236, 238, 242, 0.76)";
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        ctx.arc(rn[0], rn[1], Math.max(2, rnr), 0, Math.PI * 2);
        ctx.stroke();
        if (!showAllRings && rings.next.round != null && rnr >= 12) {
          var nLbl = "R" + rings.next.round;
          var nlx = rn[0];
          var nly = rn[1] - rnr - 6;
          if (nly < 14) nly = rn[1] + rnr + 12;
          if (nlx > 12 && nlx < cssSize - 12 && nly > 10 && nly < cssSize - 10) {
            ctx.setLineDash([]);
            ctx.font = '600 10px "Chakra Petch", sans-serif';
            var ntw = ctx.measureText(nLbl).width;
            ctx.fillStyle = isLight ? "rgba(255,255,255,0.84)" : "rgba(11,14,20,0.80)";
            ctx.fillRect(nlx - ntw * 0.5 - 4, nly - 7.5, ntw + 8, 12.5);
            ctx.fillStyle = isLight ? "#1D4F99" : "#E2E8F0";
            ctx.textAlign = "center";
            ctx.textBaseline = "middle";
            ctx.fillText(nLbl, nlx, nly - 1);
            ctx.textAlign = "start";
            ctx.textBaseline = "alphabetic";
          }
        }
        ctx.restore();
      }

      // 全圈同屏对照 / 全图模式 / 聚焦单圈：分层绘制所有已观测到的安全区（大圈 R1–R2 偏冷青，小圈 R3–R6 偏暖橙，并带圈号标签）
      if (showAllRings && sp.observedRings && sp.observedRings.length) {
        for (var ori = 0; ori < sp.observedRings.length; ori++) {
          var orz = sp.observedRings[ori];
          var isFocusedRing = state.focusRound === orz.round;
          var isMacro = orz.round <= 2;
          var orc = worldToScreen(orz.cx, orz.cy, cssSize);
          var orr = orz.r * state.zoom * cssSize;
          ctx.save();
          if (isFocusedRing && orr > 2) {
            ctx.fillStyle = isMacro ? "rgba(56, 189, 248, 0.08)" : "rgba(255, 138, 91, 0.10)";
            ctx.beginPath();
            ctx.arc(orc[0], orc[1], orr, 0, Math.PI * 2);
            ctx.fill();
          }
          ctx.setLineDash(isMacro && !isFocusedRing ? [7, 4] : []);
          ctx.strokeStyle = isFocusedRing
            ? (isMacro ? "#38BDF8" : "#FF8A5B")
            : (isMacro
                ? (isLight ? "rgba(14, 116, 144, 0.68)" : "rgba(125, 211, 252, 0.68)")
                : (isLight ? "rgba(194, 65, 12, 0.58)" : "rgba(255, 146, 102, 0.62)"));
          ctx.lineWidth = isFocusedRing ? 2.5 : 1.35;
          ctx.beginPath();
          ctx.arc(orc[0], orc[1], Math.max(2, orr), 0, Math.PI * 2);
          ctx.stroke();

          // 圈北侧小标签（R1 / R2 / R3...）
          var lbl = "R" + orz.round;
          var lx = orc[0];
          var ly = orc[1] - Math.max(10, orr) - 6;
          if (ly < 14) ly = orc[1] + Math.max(10, orr) + 12;
          if (lx > 12 && lx < cssSize - 12 && ly > 10 && ly < cssSize - 10) {
            ctx.font = (isFocusedRing ? "700" : "600") + ' 10px "Chakra Petch", sans-serif';
            var tw = ctx.measureText(lbl).width;
            ctx.fillStyle = isLight ? "rgba(255, 255, 255, 0.86)" : "rgba(11, 14, 20, 0.82)";
            ctx.fillRect(lx - tw * 0.5 - 4, ly - 8, tw + 8, 13);
            ctx.fillStyle = isFocusedRing
              ? (isMacro ? "#38BDF8" : "#FF8A5B")
              : (isMacro ? (isLight ? "#0E7490" : "#7DD3FC") : (isLight ? "#C2410C" : "#FFA57A"));
            ctx.textAlign = "center";
            ctx.textBaseline = "middle";
            ctx.fillText(lbl, lx, ly - 1);
            ctx.textAlign = "start";
            ctx.textBaseline = "alphabetic";
          }
          ctx.restore();
        }
      } else if (state.mode === "full" && sp.anchors.length > 1) {
        var seenR = [];
        for (var ai = 0; ai < sp.anchors.length; ai++) {
          var az = sp.anchors[ai].safe_zone;
          var dup = seenR.some(function (r0) { return Math.abs(r0 - az.r) < 0.004; });
          if (dup) continue;
          seenR.push(az.r);
          var ac = worldToScreen(az.cx, az.cy, cssSize);
          var ar = az.r * state.zoom * cssSize;
          ctx.strokeStyle = isLight ? "rgba(23, 25, 30, 0.16)" : "rgba(236, 238, 242, 0.16)";
          ctx.lineWidth = 1;
          ctx.beginPath();
          ctx.arc(ac[0], ac[1], Math.max(1.5, ar), 0, Math.PI * 2);
          ctx.stroke();
        }
      }

      // 3. 交火区空间光晕（交火区模式强高亮，其余模式轻提示）
      for (var fi = 0; fi < sp.fights.length; fi++) {
        var fz = sp.fights[fi];
        var fp = worldToScreen(fz.cx, fz.cy, cssSize);
        var isCurFight = curT >= fz.t_start - 1.5 && curT <= fz.t_last + 2.5;
        var isPicked = state.activeFightId === fz.fight_id;
        var rad = Math.max(state.mode === "fights" ? 13 : 7, fz.radius * state.zoom * cssSize);
        if (state.mode === "fights" || isCurFight || isPicked) {
          ctx.fillStyle = (isCurFight || isPicked) ? "rgba(245, 158, 11, 0.30)" : "rgba(255, 90, 90, 0.16)";
          ctx.strokeStyle = (isCurFight || isPicked) ? "#F59E0B" : "rgba(255, 90, 90, 0.65)";
          ctx.lineWidth = (isCurFight || isPicked) ? 2 : 1.2;
          ctx.beginPath();
          ctx.arc(fp[0], fp[1], rad, 0, Math.PI * 2);
          ctx.fill();
          ctx.stroke();

          if (state.mode === "fights" || isCurFight) {
            ctx.fillStyle = textStrong;
            ctx.font = '700 10px "Chakra Petch", sans-serif';
            ctx.textAlign = "center";
            ctx.textBaseline = "middle";
            ctx.fillText("#" + fz.fight_id, fp[0], fp[1]);
            ctx.textAlign = "start";
            ctx.textBaseline = "alphabetic";
          }
        }
      }

      // 4. 玩家轨迹折线（严格按 segment_id 分段 绝不跨复活或失锁连线；聚焦某圈时高亮该圈轨迹并淡化其他圈）
      var focusWin = (state.focusRound != null && sp.roundWindows && sp.roundWindows[state.focusRound])
        ? sp.roundWindows[state.focusRound]
        : null;
      for (var ci = 0; ci < sp.chains.length; ci++) {
        var ch = sp.chains[ci];
        if (!ch.points.length) continue;
        var segCol = SEG_COLORS[Math.abs(ch.segment_id) % SEG_COLORS.length];

        // 未来/完整轮廓（聚焦单圈时压低底线亮度）
        ctx.save();
        ctx.strokeStyle = segCol;
        ctx.globalAlpha = focusWin ? 0.14 : (state.mode === "full" ? 0.55 : 0.25);
        ctx.lineWidth = 1.6;
        ctx.beginPath();
        for (var k = 0; k < ch.points.length; k++) {
          var spt = worldToScreen(ch.points[k].xy[0], ch.points[k].xy[1], cssSize);
          if (k === 0) ctx.moveTo(spt[0], spt[1]);
          else ctx.lineTo(spt[0], spt[1]);
        }
        ctx.stroke();
        ctx.restore();

        // 已走过路径（聚焦单圈模式下画全段但仅高亮该圈时段，方便直接对照该圈的进圈路线）
        var segPoints = [];
        for (var pIdx = 0; pIdx < ch.points.length; pIdx++) {
          var pt = ch.points[pIdx];
          if (!focusWin && pt.t > curT) break;
          segPoints.push({ xy: pt.xy, t: pt.t, gapKind: pt.gapKind || null });
        }
        if (
          !focusWin &&
          segPoints.length &&
          pose &&
          pose.xy &&
          pose.segment_id === ch.segment_id &&
          curT <= ch.points[ch.points.length - 1].t
        ) {
          segPoints.push({ xy: pose.xy, t: curT, gapKind: pose.gapKind || null });
        }
        if (segPoints.length >= 2) {
          ctx.save();
          ctx.lineJoin = "round";
          ctx.lineCap = "round";
          for (var sIdx = 1; sIdx < segPoints.length; sIdx++) {
            var aPt = worldToScreen(segPoints[sIdx - 1].xy[0], segPoints[sIdx - 1].xy[1], cssSize);
            var bPt = worldToScreen(segPoints[sIdx].xy[0], segPoints[sIdx].xy[1], cssSize);
            var isDashed = Boolean(segPoints[sIdx].gapKind);
            var inFocus = !focusWin || (segPoints[sIdx].t >= focusWin.tStart - 1.0 && segPoints[sIdx].t <= focusWin.tEnd + 1.0);
            ctx.beginPath();
            ctx.strokeStyle = inFocus ? (focusWin ? (focusWin.round <= 2 ? "#38BDF8" : "#FF8A5B") : segCol) : segCol;
            ctx.setLineDash(isDashed ? [6, 5] : []);
            ctx.globalAlpha = inFocus ? (isDashed ? 0.68 : 0.98) : 0.16;
            ctx.lineWidth = inFocus ? (isDashed ? 2.1 : (focusWin ? 3.1 : 2.6)) : 1.5;
            ctx.moveTo(aPt[0], aPt[1]);
            ctx.lineTo(bPt[0], bPt[1]);
            ctx.stroke();
          }
          ctx.restore();
        }
      }

      // 复活切段端标（成盒断线点 + 复活信标点，绝无假实线相连）
      if (sp.segBounds.length > 1) {
        for (var si = 0; si < sp.segBounds.length; si++) {
          var sb = sp.segBounds[si];
          var segCol2 = SEG_COLORS[Math.abs(sb.segment_id) % SEG_COLORS.length];
          if (si < sp.segBounds.length - 1 && sb.last && sb.last.xy) {
            var endPt = worldToScreen(sb.last.xy[0], sb.last.xy[1], cssSize);
            ctx.save();
            ctx.strokeStyle = "#EF4444";
            ctx.lineWidth = 2;
            ctx.beginPath();
            ctx.moveTo(endPt[0] - 4.5, endPt[1] - 4.5); ctx.lineTo(endPt[0] + 4.5, endPt[1] + 4.5);
            ctx.moveTo(endPt[0] + 4.5, endPt[1] - 4.5); ctx.lineTo(endPt[0] - 4.5, endPt[1] + 4.5);
            ctx.stroke();
            ctx.restore();
          }
          if (si > 0 && sb.first && sb.first.xy) {
            var stPt = worldToScreen(sb.first.xy[0], sb.first.xy[1], cssSize);
            ctx.save();
            ctx.strokeStyle = segCol2;
            ctx.fillStyle = isLight ? "#FFFFFF" : "#0B0E14";
            ctx.lineWidth = 2.2;
            ctx.beginPath();
            ctx.arc(stPt[0], stPt[1], 6, 0, Math.PI * 2);
            ctx.fill();
            ctx.stroke();
            ctx.fillStyle = segCol2;
            ctx.font = '700 10px "Chakra Petch", sans-serif';
            ctx.fillText("复活 #" + sb.segment_id, stPt[0] + 9, stPt[1] + 3);
            ctx.restore();
          }
        }
      }

      // 4.5 M 键全图硬锚点标记（包含 safe_zone=null 的纯定位锚点）
      var fmAnchors = sp.allAnchors || [];
      for (var mai = 0; mai < fmAnchors.length; mai++) {
        var ma = fmAnchors[mai];
        if (!validXY(ma.player_xy)) continue;
        var maPast = (Number(ma.t) || 0) <= curT;
        if (!maPast && state.mode !== "full") continue;
        var mp = worldToScreen(Number(ma.player_xy[0]), Number(ma.player_xy[1]), cssSize);
        ctx.save();
        ctx.globalAlpha = maPast ? 0.82 : 0.35;
        ctx.strokeStyle = isLight ? "#0F766E" : "#5EEAD4";
        ctx.lineWidth = 1.4;
        ctx.beginPath();
        ctx.moveTo(mp[0], mp[1] - 4.5);
        ctx.lineTo(mp[0] + 4.5, mp[1]);
        ctx.lineTo(mp[0], mp[1] + 4.5);
        ctx.lineTo(mp[0] - 4.5, mp[1]);
        ctx.closePath();
        ctx.stroke();
        ctx.restore();
      }

      // 5. 战斗事件打点（击杀 / 击倒 / 助攻）
      for (var ei = 0; ei < sp.events.length; ei++) {
        var ev = sp.events[ei];
        var past = ev.t <= curT;
        if (!past && state.mode === "trail") continue;
        var em = EVENT_META[ev.type] || { color: "#9AA3B2", shape: "dot" };
        var ep = worldToScreen(ev.xy[0], ev.xy[1], cssSize);
        ctx.save();
        ctx.globalAlpha = past ? 0.95 : 0.30;
        ctx.fillStyle = em.color;
        ctx.strokeStyle = isLight ? "#FFFFFF" : "#0B0E14";
        ctx.lineWidth = 1.4;
        if (em.shape === "diamond") {
          ctx.beginPath();
          ctx.moveTo(ep[0], ep[1] - 5);
          ctx.lineTo(ep[0] + 5, ep[1]);
          ctx.lineTo(ep[0], ep[1] + 5);
          ctx.lineTo(ep[0] - 5, ep[1]);
          ctx.closePath();
          ctx.fill();
          ctx.stroke();
        } else if (em.shape === "cross") {
          ctx.beginPath();
          ctx.arc(ep[0], ep[1], 5, 0, Math.PI * 2);
          ctx.fill();
          ctx.stroke();
        } else {
          ctx.beginPath();
          ctx.arc(ep[0], ep[1], 3.5, 0, Math.PI * 2);
          ctx.fill();
        }
        ctx.restore();
      }

      // 6. 实时队友位置 + 阵型连线/三角几何 + 7. 当前玩家播放头
      var entities = [];
      var matchMeta = (state.replay && state.replay.match) || {};
      var tmLegends = Array.isArray(matchMeta.teammates_legend_zh) && matchMeta.teammates_legend_zh.length
        ? matchMeta.teammates_legend_zh
        : (Array.isArray(matchMeta.teammates_legend) ? matchMeta.teammates_legend : []);
      var playerLegendRaw = matchMeta.legend_zh || matchMeta.legend || matchMeta.legend_en ||
        (state.replay && state.replay.model_meta && state.replay.model_meta.legend) || "";

      var validTmPts = [];
      if (rings.teammates && rings.teammates.length) {
        for (var ti0 = 0; ti0 < rings.teammates.length; ti0++) {
          var txy0 = rings.teammates[ti0];
          if (!validXY(txy0)) continue;
          var tp0 = worldToScreen(Number(txy0[0]), Number(txy0[1]), cssSize);
          validTmPts.push({ idx: ti0, xy: [Number(txy0[0]), Number(txy0[1])], px: tp0 });
        }
      }

      // 当本人与至少 1 名队友坐标可见时，绘制轻量化阵型几何连线（2 名队友时叠加半透明阵型三角区）
      if (pose && pose.xy && validTmPts.length) {
        var ppForm = worldToScreen(pose.xy[0], pose.xy[1], cssSize);
        ctx.save();
        if (validTmPts.length >= 2) {
          ctx.beginPath();
          ctx.moveTo(ppForm[0], ppForm[1]);
          ctx.lineTo(validTmPts[0].px[0], validTmPts[0].px[1]);
          ctx.lineTo(validTmPts[1].px[0], validTmPts[1].px[1]);
          ctx.closePath();
          ctx.fillStyle = isLight ? "rgba(14, 116, 144, 0.10)" : "rgba(56, 189, 248, 0.11)";
          ctx.fill();
        }
        ctx.setLineDash([4, 4]);
        ctx.strokeStyle = isLight ? "rgba(14, 116, 144, 0.55)" : "rgba(56, 189, 248, 0.52)";
        ctx.lineWidth = 1.25;
        for (var fi2 = 0; fi2 < validTmPts.length; fi2++) {
          var tObj = validTmPts[fi2];
          ctx.beginPath();
          ctx.moveTo(ppForm[0], ppForm[1]);
          ctx.lineTo(tObj.px[0], tObj.px[1]);
          ctx.stroke();
          var screenLen = Math.hypot(tObj.px[0] - ppForm[0], tObj.px[1] - ppForm[1]);
          if (sp.mapSpanMeters && screenLen >= 38) {
            var dM = Math.round(Math.hypot(tObj.xy[0] - pose.xy[0], tObj.xy[1] - pose.xy[1]) * sp.mapSpanMeters);
            var midX = (ppForm[0] + tObj.px[0]) * 0.5;
            var midY = (ppForm[1] + tObj.px[1]) * 0.5;
            ctx.setLineDash([]);
            ctx.font = '600 9.5px "Chakra Petch", sans-serif';
            var mTxt = dM + "m";
            var mTw = ctx.measureText(mTxt).width;
            ctx.fillStyle = isLight ? "rgba(255,255,255,0.84)" : "rgba(11,14,20,0.78)";
            ctx.fillRect(midX - mTw * 0.5 - 3, midY - 6.5, mTw + 6, 12);
            ctx.fillStyle = isLight ? "#0E7490" : "#7DD3FC";
            ctx.textAlign = "center";
            ctx.textBaseline = "middle";
            ctx.fillText(mTxt, midX, midY);
            ctx.textAlign = "start";
            ctx.textBaseline = "alphabetic";
            ctx.setLineDash([4, 4]);
          }
        }
        ctx.restore();
      }

      for (var ti = 0; ti < validTmPts.length; ti++) {
        var tItem = validTmPts[ti];
        var tp = tItem.px;
        var tKey = "tm-" + tItem.idx;
        var tHovered = state.hoverKey === tKey;
        var tRad = tHovered ? 6.5 : 4.4;
        var distSub = (pose && pose.xy && sp.mapSpanMeters)
          ? (" · 距本人 " + Math.round(Math.hypot(tItem.xy[0] - pose.xy[0], tItem.xy[1] - pose.xy[1]) * sp.mapSpanMeters) + "m")
          : "";
        entities.push({
          key: tKey,
          kind: "teammate",
          x: tp[0],
          y: tp[1],
          hitR: 16,
          legendRaw: tmLegends[tItem.idx] || "",
          title: "队友 #" + (tItem.idx + 1),
          sub: (rings.teammateSource === "minimap" ? "小地图估算" : "大地图位置") + distSub
        });
        ctx.save();
        if (tHovered) {
          ctx.beginPath();
          ctx.arc(tp[0], tp[1], 11, 0, Math.PI * 2);
          ctx.fillStyle = "rgba(56, 189, 248, 0.25)";
          ctx.fill();
        }
        ctx.fillStyle = "#38BDF8";
        ctx.strokeStyle = isLight ? "#FFFFFF" : "#0B0E14";
        ctx.lineWidth = 1.6;
        ctx.beginPath();
        ctx.arc(tp[0], tp[1], tRad, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();
        ctx.restore();
      }

      if (pose && pose.xy) {
        var pp = worldToScreen(pose.xy[0], pose.xy[1], cssSize);
        if (pose.heading_deg != null) {
          if (state.smoothHeading === null) {
            state.smoothHeading = pose.heading_deg;
          } else {
            var hDelta = ((pose.heading_deg - state.smoothHeading + 540) % 360) - 180;
            state.smoothHeading = (state.smoothHeading + hDelta * 0.28 + 360) % 360;
          }
          var radAngle = ((state.smoothHeading - 90) * Math.PI) / 180;
          var coneSpread = (26 * Math.PI) / 180;
          var coneLen = 28;
          var grad = ctx.createRadialGradient(pp[0], pp[1], 2, pp[0], pp[1], coneLen);
          grad.addColorStop(0, "rgba(124, 232, 184, 0.48)");
          grad.addColorStop(1, "rgba(124, 232, 184, 0.0)");
          ctx.fillStyle = grad;
          ctx.beginPath();
          ctx.moveTo(pp[0], pp[1]);
          ctx.arc(pp[0], pp[1], coneLen, radAngle - coneSpread, radAngle + coneSpread);
          ctx.closePath();
          ctx.fill();
        }

        var pHovered = state.hoverKey === "player";
        var targetScale = pHovered ? 1.48 : 1.0;
        state.hoverScale += (targetScale - state.hoverScale) * 0.35;
        if (Math.abs(targetScale - state.hoverScale) > 0.015) scheduleDraw();
        var pRad = 6 * state.hoverScale;

        entities.unshift({
          key: "player",
          kind: "player",
          x: pp[0],
          y: pp[1],
          hitR: 18,
          legendRaw: playerLegendRaw,
          title: "本人",
          sub: "伤害 " + (pose.damage != null ? pose.damage : "—") +
            " · 击杀 " + (pose.kills != null ? pose.kills : "—") +
            (pose.heading_deg != null ? " · " + Math.round(pose.heading_deg) + "°" : "")
        });

        if (pHovered || state.hoverScale > 1.05) {
          ctx.save();
          ctx.beginPath();
          ctx.arc(pp[0], pp[1], pRad + 6, 0, Math.PI * 2);
          ctx.fillStyle = "rgba(124, 232, 184, 0.24)";
          ctx.fill();
          ctx.restore();
        }

        ctx.fillStyle = "#7CE8B8";
        ctx.strokeStyle = isLight ? "#17191E" : "#0B0E14";
        ctx.lineWidth = 2.2;
        ctx.beginPath();
        ctx.arc(pp[0], pp[1], pRad, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();
      }
      state.hoverEntities = entities;
      updateHoverCard(cssSize);

      // 8. 角落遥测 HUD（仅在文案实际变化时更新 DOM 避免每帧重排抖动）
      if (tlEl) {
        var pills = [];
        if (pose && pose.ring_phase != null) {
          var isCls = Boolean(pose.ring_closing || rings.isClosing);
          var ringCls = isCls ? "rmap-pill rmap-pill-closing" : "rmap-pill";
          var pctTag = (rings.isClosing && rings.closeProgress != null) ? (" " + Math.round(rings.closeProgress * 100) + "%") : "";
          var ringTxt = "R" + pose.ring_phase + (pose.ring_clock ? " · " + pose.ring_clock : "") + (isCls ? (" 缩圈中" + pctTag) : "");
          pills.push('<span class="' + ringCls + '">' + ringTxt + "</span>");
        }
        if (pose && (pose.squads_left != null || pose.players_left != null)) {
          pills.push('<span class="rmap-pill num">' + (pose.squads_left != null ? pose.squads_left + " 队" : "—") +
            (pose.players_left != null ? " · " + pose.players_left + " 人" : "") + "</span>");
        }
        if (pose && pose.gapKind === "skydive") {
          pills.push('<span class="rmap-pill rmap-pill-transit">跳伞中</span>');
        } else if (pose && pose.gapKind === "interpolated") {
          pills.push('<span class="rmap-pill rmap-pill-interp">位置估算</span>');
        }
        var nextTlHtml = pills.join("");
        if (nextTlHtml !== state.lastTlHtml) {
          state.lastTlHtml = nextTlHtml;
          tlEl.innerHTML = nextTlHtml;
        }
      }
      if (blEl) {
        var blParts = [];
        if (pose) {
          // 仅在真正复活过或观战间隔时显示阶段提示，避免普通局全程写「开局阶段」
          if (pose.segment_id > 0) {
            var segTag = pose.segment_id === 1 ? "复活后" : ("第 " + pose.segment_id + " 次复活");
            blParts.push("<span>" + segTag + (pose.state === "gap" ? "（观战间隔）" : "") + "</span>");
          } else if (pose.state === "gap") {
            blParts.push("<span>观战间隔</span>");
          }
          // 实时圈内 / 圈外距边距离 始终绑定当前时刻所在圈次 避免被历史点选圈次卡住
          var evalZone = rings.activeZone || null;
          var evalRound = rings.activeRound != null ? rings.activeRound : (evalZone && evalZone.round != null ? evalZone.round : null);
          if (pose.xy && evalZone && Number.isFinite(evalZone.r)) {
            var edgeNorm = evalZone.r - Math.hypot(pose.xy[0] - evalZone.cx, pose.xy[1] - evalZone.cy);
            var rPrefix = evalRound != null ? ("R" + evalRound + " ") : "";
            if (sp.mapSpanMeters) {
              var edgeM = Math.round(Math.abs(edgeNorm) * sp.mapSpanMeters);
              if (edgeNorm >= 0) {
                blParts.push('<span class="rmap-bl-in">' + rPrefix + "安全区内 · 距边 " + edgeM + "m</span>");
              } else {
                blParts.push('<span class="rmap-bl-out">' + rPrefix + "圈外 " + edgeM + "m</span>");
              }
            } else {
              blParts.push(edgeNorm >= 0 ? '<span class="rmap-bl-in">' + rPrefix + "安全区内</span>" : '<span class="rmap-bl-out">' + rPrefix + "圈外</span>");
            }
          }
          // 实时最近队友距离 队友与自己重合进中心掩码时结合邻近窗避免误报视野外
          if (rings.spreadInfo && rings.spreadInfo.nearest_mate_m != null) {
            blParts.push("<span>队友 " + Math.round(Number(rings.spreadInfo.nearest_mate_m)) + "m</span>");
          } else if (rings.spreadInfo && rings.spreadInfo.out_of_range_count > 0) {
            if (rings.mateNearRecently) {
              blParts.push("<span>队友在附近</span>");
            } else {
              blParts.push('<span class="rmap-bl-out">队友在视野外</span>');
            }
          } else if (pose.xy && validTmPts.length && sp.mapSpanMeters) {
            var minTmM = Infinity;
            for (var dm = 0; dm < validTmPts.length; dm++) {
              var distM = Math.hypot(validTmPts[dm].xy[0] - pose.xy[0], validTmPts[dm].xy[1] - pose.xy[1]) * sp.mapSpanMeters;
              if (distM < minTmM) minTmM = distM;
            }
            if (Number.isFinite(minTmM)) blParts.push("<span>队友 " + Math.round(minTmM) + "m</span>");
          }
          if (pose.heading_deg != null) {
            blParts.push("<span>朝向 " + Math.round(pose.heading_deg) + "° " + compassDir(pose.heading_deg) + "</span>");
          }
        }
        var nextBlHtml = blParts.join('<span class="rmap-bl-sep" aria-hidden="true">·</span>');
        if (nextBlHtml !== state.lastBlHtml) {
          state.lastBlHtml = nextBlHtml;
          blEl.innerHTML = nextBlHtml;
          blEl.hidden = !nextBlHtml;
        }
      }
    }

    function updateHoverCard(cssSize) {
      if (!hoverEl) return;
      var target = null;
      if (state.hoverKey) {
        for (var i = 0; i < state.hoverEntities.length; i++) {
          if (state.hoverEntities[i].key === state.hoverKey) {
            target = state.hoverEntities[i];
            break;
          }
        }
      }
      if (!target) {
        if (!hoverEl.hidden) {
          hoverEl.hidden = true;
          hoverEl.classList.remove("is-open");
          state.lastHoverKey = "";
        }
        return;
      }
      var leg = resolveLegend(target.legendRaw);
      var displayName = leg ? leg.name : (target.legendRaw ? target.legendRaw : target.title);
      var sig = target.key + "|" + displayName + "|" + target.sub;
      if (state.lastHoverKey !== sig) {
        state.lastHoverKey = sig;
        hoverEl.innerHTML = "";
        var avatar = document.createElement("span");
        avatar.className = "rmap-hover-avatar";
        if (leg && leg.url) {
          var icon = document.createElement("span");
          icon.className = "legend-icon";
          icon.style.setProperty("--icon", 'url("' + leg.url + '")');
          icon.setAttribute("aria-hidden", "true");
          avatar.appendChild(icon);
        } else {
          avatar.textContent = target.kind === "player" ? "我" : "队";
        }
        var info = document.createElement("span");
        info.className = "rmap-hover-info";
        var strong = document.createElement("strong");
        strong.textContent = displayName;
        var small = document.createElement("span");
        small.className = "num";
        small.textContent = target.sub;
        info.appendChild(strong);
        info.appendChild(small);
        hoverEl.appendChild(avatar);
        hoverEl.appendChild(info);
      }
      hoverEl.hidden = false;
      var left = clamp(target.x, 86, Math.max(86, cssSize - 86));
      var top = target.y > 68 ? target.y - 18 : target.y + 52;
      hoverEl.style.left = left + "px";
      hoverEl.style.top = top + "px";
      hoverEl.classList.add("is-open");
    }

    // 按钮交互
    modeBtns.forEach(function (btn) {
      btn.addEventListener("click", function () { setMode(btn.dataset.mode); });
    });
    if (allRingsBtn) {
      allRingsBtn.addEventListener("click", function () { setAllRings(!state.allRings); });
    }
    if (followBtn) {
      followBtn.addEventListener("click", function () { setFollow(!state.follow); });
    }
    host.querySelectorAll("button[data-zoom]").forEach(function (btn) {
      btn.addEventListener("click", function () {
        var act = btn.dataset.zoom;
        if (act === "in") state.zoom = clamp(state.zoom * 1.35, 0.85, 12);
        else if (act === "out") state.zoom = clamp(state.zoom / 1.35, 0.85, 12);
        else {
          setFollow(false);
          resetFullView();
        }
        scheduleDraw();
      });
    });

    // 画布交互：滚轮缩放、拖拽平移、单击交火区跳转
    canvas.addEventListener("wheel", function (e) {
      e.preventDefault();
      var rect = canvas.getBoundingClientRect();
      var size = Math.max(1, rect.width);
      var sx = e.clientX - rect.left;
      var sy = e.clientY - rect.top;
      var before = screenToWorld(sx, sy, size);
      var factor = e.deltaY < 0 ? 1.18 : 1 / 1.18;
      state.zoom = clamp(state.zoom * factor, 0.85, 12);
      var after = screenToWorld(sx, sy, size);
      state.panX = clamp(state.panX + (before[0] - after[0]), 0, 1);
      state.panY = clamp(state.panY + (before[1] - after[1]), 0, 1);
      scheduleDraw();
    }, { passive: false });

    canvas.addEventListener("pointerdown", function (e) {
      if (e.button !== 0) return;
      canvas.setPointerCapture(e.pointerId);
      state.drag = { id: e.pointerId, x: e.clientX, y: e.clientY, panX: state.panX, panY: state.panY, moved: false };
    });

    canvas.addEventListener("pointermove", function (e) {
      var rect = canvas.getBoundingClientRect();
      var sx = e.clientX - rect.left;
      var sy = e.clientY - rect.top;
      if (state.drag && e.pointerId === state.drag.id) {
        var dx = e.clientX - state.drag.x;
        var dy = e.clientY - state.drag.y;
        if (!state.drag.moved && Math.hypot(dx, dy) > 4) {
          state.drag.moved = true;
          if (state.follow) setFollow(false);
        }
        if (!state.drag.moved) return;
        var size = Math.max(1, canvas.clientWidth);
        state.panX = clamp(state.drag.panX - dx / (state.zoom * size), 0, 1);
        state.panY = clamp(state.drag.panY - dy / (state.zoom * size), 0, 1);
        scheduleDraw();
        return;
      }
      // 悬停命中小圆点检测
      var hit = null;
      for (var i = 0; i < state.hoverEntities.length; i++) {
        var ent = state.hoverEntities[i];
        if (Math.hypot(ent.x - sx, ent.y - sy) <= ent.hitR) {
          hit = ent.key;
          break;
        }
      }
      if (hit !== state.hoverKey) {
        state.hoverKey = hit;
        canvas.style.cursor = hit ? "pointer" : "grab";
        scheduleDraw();
      }
    });

    canvas.addEventListener("pointerleave", function () {
      if (state.hoverKey !== null) {
        state.hoverKey = null;
        canvas.style.cursor = "grab";
        scheduleDraw();
      }
    });

    function endDrag(e) {
      if (!state.drag || e.pointerId !== state.drag.id) return;
      var wasMoved = state.drag.moved;
      state.drag = null;
      if (!wasMoved && state.spatial && typeof opts.onSeek === "function") {
        // 单击检测是否点中交火区光晕
        var rect = canvas.getBoundingClientRect();
        var size = Math.max(1, rect.width);
        var sx = e.clientX - rect.left, sy = e.clientY - rect.top;
        var best = null, bestDist = 22;
        for (var i = 0; i < state.spatial.fights.length; i++) {
          var fz = state.spatial.fights[i];
          var fp = worldToScreen(fz.cx, fz.cy, size);
          var d = Math.hypot(fp[0] - sx, fp[1] - sy);
          if (d < bestDist) {
            bestDist = d;
            best = fz;
          }
        }
        if (best) {
          state.activeFightId = best.fight_id;
          opts.onSeek(Math.max(0, best.t_start - 2.0));
          scheduleDraw();
        }
      }
    }

    canvas.addEventListener("pointerup", endDrag);
    canvas.addEventListener("pointercancel", endDrag);
    canvas.addEventListener("dblclick", function () {
      resetFullView();
      scheduleDraw();
    });

    var resizeObserver = typeof ResizeObserver === "function" ? new ResizeObserver(scheduleDraw) : null;
    if (resizeObserver) resizeObserver.observe(canvas);
    else window.addEventListener("resize", scheduleDraw);

    var themeObserver = typeof MutationObserver === "function" ? new MutationObserver(scheduleDraw) : null;
    if (themeObserver) {
      themeObserver.observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
    }

    return {
      setReplay: function (replay) {
        state.replay = replay;
        state.spatial = replay ? prepareSpatialData(replay) : null;
        state.activeFightId = null;
        state.focusRound = null;
        state.smoothHeading = null;
        state.hoverKey = null;
        state.hoverScale = 1.0;
        if (allRingsBtn) {
          var hasObsRings = Boolean(state.spatial && state.spatial.observedRings && state.spatial.observedRings.length > 0);
          allRingsBtn.hidden = !hasObsRings;
          if (!hasObsRings && state.allRings) {
            state.allRings = false;
            allRingsBtn.setAttribute("aria-pressed", "false");
          }
        }
        if (replay) {
          var mapLabel = replay.map_label || (replay.match && replay.match.map) || "对局地图";
          nameEl.textContent = mapLabel;
          var segCnt = (replay.segments || []).length;
          var ancCnt = (state.spatial && state.spatial.allAnchors) ? state.spatial.allAnchors.length : 0;
          var subParts = [];
          if (segCnt > 1) subParts.push("有复活");
          if (state.spatial && state.spatial.hasVo) subParts.push("相对位置");
          subEl.textContent = subParts.join(" · ");
          if (respawnLeg) respawnLeg.hidden = segCnt <= 1;
          if (anchorsLeg) anchorsLeg.hidden = ancCnt === 0;
          renderSquadBadges(replay);
          loadBackdrop(replay.map_slug || null);
          if (state.mode === "full") {
            resetFullView();
          } else if (state.follow && state.spatial && state.spatial.pts && state.spatial.pts.length) {
            var fp = interpolatePose(state.spatial.pts, state.t);
            if (!fp || !fp.xy) {
              for (var ip = 0; ip < state.spatial.pts.length; ip++) {
                if (state.spatial.pts[ip].xy) { fp = state.spatial.pts[ip]; break; }
              }
            }
            if (fp && fp.xy) {
              state.panX = fp.xy[0];
              state.panY = fp.xy[1];
              state.zoom = 2.4;
            } else {
              fitToTrajectory();
            }
          } else {
            fitToTrajectory();
          }
        }
        scheduleDraw();
      },
      setTime: function (t, immediate) {
        state.t = Math.max(0, Number(t) || 0);
        if (immediate) {
          if (state.raf) {
            cancelAnimationFrame(state.raf);
            state.raf = 0;
          }
          draw();
        } else {
          scheduleDraw();
        }
      },
      focusFight: function (fightId) {
        state.activeFightId = fightId;
        if (state.spatial) {
          var fz = state.spatial.fights.find(function (x) { return x.fight_id === fightId; });
          if (fz) {
            state.panX = fz.cx;
            state.panY = fz.cy;
            state.zoom = Math.max(state.zoom, 2.4);
          }
        }
        scheduleDraw();
      },
      focusRound: function (roundNum) {
        var nextR = (roundNum == null || state.focusRound === Number(roundNum)) ? null : Number(roundNum);
        state.focusRound = nextR;
        if (nextR != null && state.spatial) {
          var rObj = state.spatial.ringsByRound && state.spatial.ringsByRound[nextR];
          var rw = state.spatial.roundWindows && state.spatial.roundWindows[nextR];
          if (rObj) {
            // 计算该圈与该圈内走位的联合包围盒，自动把镜头拉到刚好能看清进圈决策的位置
            var minX = rObj.cx - rObj.r, maxX = rObj.cx + rObj.r;
            var minY = rObj.cy - rObj.r, maxY = rObj.cy + rObj.r;
            if (rw) {
              for (var pi = 0; pi < state.spatial.pts.length; pi++) {
                var p = state.spatial.pts[pi];
                if (!p.xy || p.t < rw.tStart || p.t > rw.tEnd) continue;
                if (p.xy[0] < minX) minX = p.xy[0];
                if (p.xy[0] > maxX) maxX = p.xy[0];
                if (p.xy[1] < minY) minY = p.xy[1];
                if (p.xy[1] > maxY) maxY = p.xy[1];
              }
            }
            var span = Math.max(0.16, maxX - minX, maxY - minY);
            state.panX = clamp((minX + maxX) * 0.5, 0.05, 0.95);
            state.panY = clamp((minY + maxY) * 0.5, 0.05, 0.95);
            state.zoom = clamp(0.80 / span, 1.0, 4.5);
          }
          if (liveEl) liveEl.textContent = "已高亮第 " + nextR + " 圈安全区与该阶段轨迹";
        } else if (liveEl) {
          liveEl.textContent = "已恢复整局轨迹视图";
        }
        scheduleDraw();
        return state.focusRound;
      },
      setAllRings: setAllRings,
      setMode: setMode,
      destroy: function () {
        if (state.raf) cancelAnimationFrame(state.raf);
        if (resizeObserver) resizeObserver.disconnect();
        if (themeObserver) themeObserver.disconnect();
      }
    };
  }

  window.EvoReplayMap = { mount: mount, fmtClock: fmtClock };
})();
