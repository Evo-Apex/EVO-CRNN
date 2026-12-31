/* 赛后战术地图纯 Canvas 2D 渲染层 底图 轨迹 缩圈光环 朝向锥与队友标记绘制 */
(function () {
  "use strict";

  function drawMapCanvas(env) {
    var canvas = env.canvas;
    var state = env.state;
    var worldToScreen = env.worldToScreen;
    var scheduleDraw = env.scheduleDraw;
    var updateHoverCard = env.updateHoverCard;
    var tlEl = env.tlEl;
    var blEl = env.blEl;
    var M = window.EvoReplaySpatialModel;
    var SEG_COLORS = M.SEG_COLORS;
    var EVENT_META = M.EVENT_META;
    var clamp = M.clamp;
    var fmtClock = M.fmtClock;
    var fmtRingClock = M.fmtRingClock;
    var compassDir = M.compassDir;
    var validXY = M.validXY;
    var findSampleAt = M.findSampleAt;
    var findSpreadAt = M.findSpreadAt;
    var interpolatePose = M.interpolatePose;
    var interpolateRings = M.interpolateRings;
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
      var pose = sp ? interpolatePose(sp.pts, curT, sp.microSamples) : null;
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


  window.EvoReplayMapRenderer = {
    drawMapCanvas: drawMapCanvas
  };
})();
