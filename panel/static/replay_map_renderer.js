/* 赛后战术地图纯 Canvas 2D 渲染层 底图 轨迹 缩圈光环 朝向锥与队友标记绘制 */
(function () {
  "use strict";

  function escapeHtml(s) {
    return String(s == null ? "" : s)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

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
    var clampCamera = M.clampCamera;
    var resolvePregameWindow = M.resolvePregameWindow;
    var fmtClock = M.fmtClock;
    var fmtRingClock = M.fmtRingClock;
    var compassDir = M.compassDir;
    var validXY = M.validXY;
    var findSampleAt = M.findSampleAt;
    var findSpreadAt = M.findSpreadAt;
    var findSpectatePoseAt = M.findSpectatePoseAt;
    var evalRingClockAt = M.evalRingClockAt;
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
      var pgInfo = resolvePregameWindow(state.replay, sp);
      var inPregamePreDrop = Boolean(pgInfo && pgInfo.tDropship !== null && curT < pgInfo.tDropship);
      var inPregameDropship = Boolean(pgInfo && pgInfo.tDropship !== null && curT >= pgInfo.tDropship && (pgInfo.tLanding === null || curT < pgInfo.tLanding));
      var inPregameFullHold = inPregamePreDrop || inPregameDropship;
      var selfLocked = Boolean(
        pose && pose.xy && pose.state === "locked" &&
        Math.abs((Number(pose.t) || 0) - curT) <= 0.6 &&
        !(sp && sp.pts && sp.pts.length && (curT > sp.pts[sp.pts.length - 1].t + 0.6 || curT < sp.pts[0].t - 0.6))
      );
      var spectatePose = (sp && !selfLocked) ? findSpectatePoseAt(sp, curT) : null;
      var followXY = (selfLocked && pose && pose.xy)
        ? pose.xy
        : ((spectatePose && spectatePose.xy) ? spectatePose.xy : (pose && pose.xy && Math.abs((Number(pose.t) || 0) - curT) <= 0.6 ? pose.xy : null));
      // 选角与运输机起跳阶段未手动操作时保持全图视野
      if (inPregamePreDrop && !state.userAdjustedCamera && !state.drag) {
        state.panX = 0.5;
        state.panY = 0.5;
        state.zoom = 1.0;
      } else if (sp && state.follow && followXY && !state.drag && !inPregameFullHold) {
        // 先裁剪目标镜头中心再插值 防止跟随边界玩家时露出画布黑边
        var needFollowRaf = false;
        var targetZoom = state.zoom;
        if (!state.autoZoomedAfterLanding && !state.userAdjustedCamera && state.zoom < 2.38) {
          var nextZ = Math.abs(2.4 - state.zoom) < 0.025 ? 2.4 : (state.zoom + (2.4 - state.zoom) * 0.16);
          targetZoom = nextZ;
          if (nextZ >= 2.399) state.autoZoomedAfterLanding = true;
          else needFollowRaf = true;
        }
        var clampedTarget = clampCamera(followXY[0], followXY[1], targetZoom);
        state.zoom = clampedTarget.zoom;
        var fdx = clampedTarget.panX - state.panX;
        var fdy = clampedTarget.panY - state.panY;
        var fdist = Math.hypot(fdx, fdy);
        if (fdist > 0.14) {
          state.panX = clampedTarget.panX;
          state.panY = clampedTarget.panY;
        } else if (fdist > 0.00025) {
          // 提高跟随阻尼系数 保证快节奏战斗移动跟踪跟手
          state.panX += fdx * 0.38;
          state.panY += fdy * 0.38;
          needFollowRaf = true;
        } else {
          state.panX = clampedTarget.panX;
          state.panY = clampedTarget.panY;
        }
        var postFollowCam = clampCamera(state.panX, state.panY, state.zoom);
        state.panX = postFollowCam.panX;
        state.panY = postFollowCam.panY;
        state.zoom = postFollowCam.zoom;
        if (needFollowRaf) scheduleDraw();
      }
      var safeCam = clampCamera(state.panX, state.panY, state.zoom);
      state.panX = safeCam.panX;
      state.panY = safeCam.panY;
      state.zoom = safeCam.zoom;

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

      // 按槽位解析队友元数据与双主题配色 供观战轨迹与实体渲染复用
      var matchMeta = (state.replay && state.replay.match) || {};
      var tmMetaList = Array.isArray(matchMeta.teammates) ? matchMeta.teammates : [];
      var tmLegendsZh = Array.isArray(matchMeta.teammates_legend_zh) ? matchMeta.teammates_legend_zh : [];
      var tmLegendsEn = Array.isArray(matchMeta.teammates_legend) ? matchMeta.teammates_legend : [];
      var tmPalette = [
        {
          fill: "#38BDF8",
          rgb: "56, 189, 248",
          stroke: isLight ? "#0284C7" : "#0B0E14",
          line: isLight ? "rgba(2, 132, 199, 0.58)" : "rgba(56, 189, 248, 0.55)",
          halo: isLight ? "rgba(2, 132, 199, 0.22)" : "rgba(56, 189, 248, 0.25)",
          pill: isLight ? "#0369A1" : "#7DD3FC"
        },
        {
          fill: "#F59E0B",
          rgb: "245, 158, 11",
          stroke: isLight ? "#D97706" : "#0B0E14",
          line: isLight ? "rgba(217, 119, 6, 0.58)" : "rgba(245, 158, 11, 0.55)",
          halo: isLight ? "rgba(217, 119, 6, 0.22)" : "rgba(245, 158, 11, 0.25)",
          pill: isLight ? "#B45309" : "#FCD34D"
        }
      ];
      function slotMeta(slotIdx) {
        var s = Number.isFinite(Number(slotIdx)) ? Number(slotIdx) : 0;
        var entry = null;
        for (var mi = 0; mi < tmMetaList.length; mi++) {
          var cand = tmMetaList[mi];
          if (cand && Number.isFinite(Number(cand.slot)) && Number(cand.slot) === s + 1) {
            entry = cand;
            break;
          }
        }
        if (!entry && s >= 0 && s < tmMetaList.length && tmMetaList[s]) {
          entry = tmMetaList[s];
        }
        var legendZh = (entry && entry.legend_zh) ? String(entry.legend_zh) : (tmLegendsZh[s] ? String(tmLegendsZh[s]) : "");
        var legendRaw = (entry && (entry.legend_zh || entry.legend)) ? String(entry.legend_zh || entry.legend) : (tmLegendsZh[s] || tmLegendsEn[s] || "");
        var name = (entry && entry.name) ? String(entry.name) : "";
        return {
          legendZh: legendZh,
          legendRaw: legendRaw,
          name: name,
          label: legendZh || ("队友 #" + (s + 1))
        };
      }

      // 观战队友轨迹 按槽位配色或默认紫虚线与本人轨迹隔离
      if (sp.spectateChains && sp.spectateChains.length) {
        for (var sci = 0; sci < sp.spectateChains.length; sci++) {
          var sch = sp.spectateChains[sci];
          var isActTrack = Boolean(spectatePose && spectatePose.track_id === sch.track_id);
          if (!isActTrack && state.mode !== "full") continue;
          if (!sch.points.length) continue;
          ctx.save();
          if (sch.slot != null) {
            ctx.strokeStyle = tmPalette[Math.abs(sch.slot) % tmPalette.length].fill;
            ctx.globalAlpha = isActTrack ? 0.78 : 0.30;
            ctx.lineWidth = isActTrack ? 2.3 : 1.5;
          } else {
            ctx.strokeStyle = "#A78BFA";
            ctx.globalAlpha = isActTrack ? 0.72 : 0.30;
            ctx.lineWidth = isActTrack ? 2.2 : 1.5;
          }
          ctx.lineJoin = "round";
          ctx.lineCap = "round";
          ctx.setLineDash([6, 4]);
          ctx.beginPath();
          var lastDrawnSp = null;
          for (var spk = 0; spk < sch.points.length; spk++) {
            var spItem = sch.points[spk];
            if (isActTrack && spItem.t > curT) break;
            var scPt = worldToScreen(spItem.xy[0], spItem.xy[1], cssSize);
            if (!lastDrawnSp || (spItem.t - lastDrawnSp.t > 12.0)) ctx.moveTo(scPt[0], scPt[1]);
            else ctx.lineTo(scPt[0], scPt[1]);
            lastDrawnSp = spItem;
          }
          if (isActTrack && spectatePose && spectatePose.xy && lastDrawnSp && curT - lastDrawnSp.t <= 12.0) {
            var spLivePt = worldToScreen(spectatePose.xy[0], spectatePose.xy[1], cssSize);
            ctx.lineTo(spLivePt[0], spLivePt[1]);
          }
          ctx.stroke();
          ctx.restore();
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

      var entities = [];
      var playerLegendRaw = matchMeta.legend_zh || matchMeta.legend || matchMeta.legend_en ||
        (state.replay && state.replay.model_meta && state.replay.model_meta.legend) || "";

      var validTmPts = [];
      if (Array.isArray(rings.teammateSlots) && rings.teammateSlots.length) {
        for (var ti0 = 0; ti0 < rings.teammateSlots.length; ti0++) {
          var ts0 = rings.teammateSlots[ti0];
          if (!ts0 || !validXY(ts0.xy)) continue;
          var tSlot0 = Number.isFinite(Number(ts0.slot)) ? Number(ts0.slot) : ti0;
          var txy0 = [Number(ts0.xy[0]), Number(ts0.xy[1])];
          validTmPts.push({
            slot: tSlot0,
            xy: txy0,
            px: worldToScreen(txy0[0], txy0[1], cssSize),
            state: ts0.state || "live",
            source: ts0.source || rings.teammateSource || "minimap",
            color: tmPalette[Math.abs(tSlot0) % tmPalette.length],
            meta: slotMeta(tSlot0)
          });
        }
      } else if (Array.isArray(rings.teammates) && rings.teammates.length) {
        for (var ti1 = 0; ti1 < rings.teammates.length; ti1++) {
          var txy1 = rings.teammates[ti1];
          if (!validXY(txy1)) continue;
          var txy1Num = [Number(txy1[0]), Number(txy1[1])];
          validTmPts.push({
            slot: ti1,
            xy: txy1Num,
            px: worldToScreen(txy1Num[0], txy1Num[1], cssSize),
            state: "live",
            source: rings.teammateSource || "minimap",
            color: tmPalette[ti1 % tmPalette.length],
            meta: slotMeta(ti1)
          });
        }
      }

      // 绘制本人与队友阵型连线 双队友叠加半透明阵型三角
      var showSelfPlayhead = Boolean(pose && pose.xy && !spectatePose && !inPregamePreDrop);
      if (showSelfPlayhead && validTmPts.length) {
        var ppForm = worldToScreen(pose.xy[0], pose.xy[1], cssSize);
        ctx.save();
        if (validTmPts.length >= 2) {
          ctx.beginPath();
          ctx.moveTo(ppForm[0], ppForm[1]);
          ctx.lineTo(validTmPts[0].px[0], validTmPts[0].px[1]);
          ctx.lineTo(validTmPts[1].px[0], validTmPts[1].px[1]);
          ctx.closePath();
          ctx.fillStyle = isLight ? "rgba(14, 116, 144, 0.08)" : "rgba(56, 189, 248, 0.09)";
          ctx.fill();
        }
        for (var fi2 = 0; fi2 < validTmPts.length; fi2++) {
          var tObj = validTmPts[fi2];
          var isTmLost = tObj.state === "lost_hold";
          var isTmEst = tObj.state === "estimated";
          ctx.save();
          ctx.strokeStyle = tObj.color.line;
          // 失联队友不绘制精确距离标签
          if (isTmLost) {
            ctx.globalAlpha = 0.42;
            ctx.setLineDash([3, 4]);
            ctx.lineWidth = 1.2;
          } else if (isTmEst) {
            ctx.setLineDash([4, 4]);
            ctx.lineWidth = 1.25;
          } else {
            ctx.setLineDash([]);
            ctx.lineWidth = 1.5;
          }
          ctx.beginPath();
          ctx.moveTo(ppForm[0], ppForm[1]);
          ctx.lineTo(tObj.px[0], tObj.px[1]);
          ctx.stroke();
          var screenLen = Math.hypot(tObj.px[0] - ppForm[0], tObj.px[1] - ppForm[1]);
          if (!isTmLost && sp.mapSpanMeters && screenLen >= 38) {
            var dM = Math.round(Math.hypot(tObj.xy[0] - pose.xy[0], tObj.xy[1] - pose.xy[1]) * sp.mapSpanMeters);
            var midX = (ppForm[0] + tObj.px[0]) * 0.5;
            var midY = (ppForm[1] + tObj.px[1]) * 0.5;
            ctx.setLineDash([]);
            ctx.font = '600 9.5px "Chakra Petch", sans-serif';
            var mTxt = (isTmEst ? "~" : "") + dM + "m";
            var mTw = ctx.measureText(mTxt).width;
            ctx.fillStyle = isLight ? "rgba(255,255,255,0.84)" : "rgba(11,14,20,0.78)";
            ctx.fillRect(midX - mTw * 0.5 - 3, midY - 6.5, mTw + 6, 12);
            ctx.fillStyle = tObj.color.pill;
            ctx.textAlign = "center";
            ctx.textBaseline = "middle";
            ctx.fillText(mTxt, midX, midY);
            ctx.textAlign = "start";
            ctx.textBaseline = "alphabetic";
          }
          ctx.restore();
        }
        ctx.restore();
      }

      // 统一绘制非视角队友状态外环与失联透明度
      for (var ti = 0; ti < validTmPts.length; ti++) {
        var tItem = validTmPts[ti];
        var tp = tItem.px;
        var tKey = "tm-" + tItem.slot;
        var tHovered = state.hoverKey === tKey;
        var tRad = tHovered ? 6.6 : 4.6;
        var tDistVal = (pose && pose.xy && sp.mapSpanMeters)
          ? Math.round(Math.hypot(tItem.xy[0] - pose.xy[0], tItem.xy[1] - pose.xy[1]) * sp.mapSpanMeters)
          : null;
        var distSub = (tItem.state === "lost_hold" || tDistVal == null)
          ? ""
          : (tItem.state === "estimated" ? (" · 约 " + tDistVal + "m") : (" · 距本人 " + tDistVal + "m"));
        var stateLabel = tItem.state === "knocked"
          ? "倒地位置"
          : (tItem.state === "lost_hold"
            ? "定位消失（保留上次位置）"
            : (tItem.state === "estimated"
              ? "位置估算"
              : (tItem.source === "fullmap" ? "大地图位置" : "小地图定位")));
        var subPrefix = tItem.meta.name ? (tItem.meta.name + " · ") : "";
        entities.push({
          key: tKey,
          kind: "teammate",
          x: tp[0],
          y: tp[1],
          hitR: 16,
          legendRaw: tItem.meta.legendRaw,
          title: tItem.meta.label,
          sub: subPrefix + stateLabel + distSub
        });
        ctx.save();
        if (tHovered) {
          ctx.beginPath();
          ctx.arc(tp[0], tp[1], 11, 0, Math.PI * 2);
          ctx.fillStyle = tItem.color.halo;
          ctx.fill();
        }
        if (tItem.state === "knocked") {
          ctx.beginPath();
          ctx.arc(tp[0], tp[1], tRad + 3.2, 0, Math.PI * 2);
          ctx.strokeStyle = "#F87171";
          ctx.lineWidth = 1.8;
          ctx.stroke();
        } else if (tItem.state === "estimated") {
          ctx.globalAlpha = 0.86;
          ctx.beginPath();
          ctx.arc(tp[0], tp[1], tRad + 3.0, 0, Math.PI * 2);
          ctx.strokeStyle = tItem.color.fill;
          ctx.lineWidth = 1.45;
          ctx.setLineDash([3, 3]);
          ctx.stroke();
          ctx.setLineDash([]);
        } else if (tItem.state === "lost_hold") {
          ctx.globalAlpha = 0.76;
          ctx.beginPath();
          ctx.arc(tp[0], tp[1], tRad + 3.2, 0, Math.PI * 2);
          ctx.strokeStyle = tItem.color.fill;
          ctx.lineWidth = 1.45;
          ctx.setLineDash([2.5, 3.5]);
          ctx.stroke();
          ctx.setLineDash([]);
        }
        ctx.fillStyle = tItem.color.fill;
        ctx.strokeStyle = tItem.color.stroke;
        ctx.lineWidth = 1.8;
        ctx.beginPath();
        ctx.arc(tp[0], tp[1], tRad, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();
        ctx.restore();
      }

      if (showSelfPlayhead) {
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
      var specOtherMates = [];
      if (spectatePose && spectatePose.xy) {
        var spp = worldToScreen(spectatePose.xy[0], spectatePose.xy[1], cssSize);
        var spHovered = state.hoverKey === "spectate";
        if (spectatePose.slot != null) {
          var spSlotNum = Number(spectatePose.slot);
          var spPal = tmPalette[Math.abs(spSlotNum) % tmPalette.length];
          var spMeta = slotMeta(spSlotNum);
          var rawSpMates = Array.isArray(spectatePose.mates) ? spectatePose.mates : [];
          for (var smIdx = 0; smIdx < rawSpMates.length; smIdx++) {
            var smRaw = rawSpMates[smIdx];
            if (!smRaw || !validXY(smRaw.xy)) continue;
            var omSlot = Number.isFinite(Number(smRaw.slot)) ? Number(smRaw.slot) : 0;
            if (omSlot === spSlotNum) continue;
            var omxy = [Number(smRaw.xy[0]), Number(smRaw.xy[1])];
            specOtherMates.push({
              slot: omSlot,
              xy: omxy,
              px: worldToScreen(omxy[0], omxy[1], cssSize),
              dist_m: (smRaw.dist_m != null && Number.isFinite(Number(smRaw.dist_m))) ? Number(smRaw.dist_m) : null,
              state: smRaw.state || "live",
              source: smRaw.source || "dart160_spectate",
              color: tmPalette[Math.abs(omSlot) % tmPalette.length],
              meta: slotMeta(omSlot)
            });
          }

          // 绘制观战队友与存活队友连线及中点距离标签
          if (specOtherMates.length) {
            ctx.save();
            ctx.strokeStyle = spPal.line;
            for (var omLi = 0; omLi < specOtherMates.length; omLi++) {
              var omLine = specOtherMates[omLi];
              var isOmLost = omLine.state === "lost_hold";
              var isOmEst = omLine.state === "estimated";
              ctx.save();
              ctx.strokeStyle = spPal.line;
              // 失联队友不绘制精确距离标签
              if (isOmLost) {
                ctx.globalAlpha = 0.42;
                ctx.setLineDash([3, 4]);
                ctx.lineWidth = 1.2;
              } else if (isOmEst) {
                ctx.setLineDash([4, 4]);
                ctx.lineWidth = 1.35;
              } else {
                ctx.setLineDash([]);
                ctx.lineWidth = 1.75;
              }
              ctx.beginPath();
              ctx.moveTo(spp[0], spp[1]);
              ctx.lineTo(omLine.px[0], omLine.px[1]);
              ctx.stroke();
              var omScreenLen = Math.hypot(omLine.px[0] - spp[0], omLine.px[1] - spp[1]);
              if (!isOmLost && sp.mapSpanMeters && omScreenLen >= 34) {
                var omDM = Math.round(Math.hypot(omLine.xy[0] - spectatePose.xy[0], omLine.xy[1] - spectatePose.xy[1]) * sp.mapSpanMeters);
                var omMidX = (spp[0] + omLine.px[0]) * 0.5;
                var omMidY = (spp[1] + omLine.px[1]) * 0.5;
                ctx.setLineDash([]);
                ctx.font = '600 9.5px "Chakra Petch", sans-serif';
                var omTxt = (isOmEst ? "~" : "") + omDM + "m";
                var omTw = ctx.measureText(omTxt).width;
                ctx.fillStyle = isLight ? "rgba(255,255,255,0.84)" : "rgba(11,14,20,0.78)";
                ctx.fillRect(omMidX - omTw * 0.5 - 3, omMidY - 6.5, omTw + 6, 12);
                ctx.fillStyle = omLine.color.pill;
                ctx.textAlign = "center";
                ctx.textBaseline = "middle";
                ctx.fillText(omTxt, omMidX, omMidY);
                ctx.textAlign = "start";
                ctx.textBaseline = "alphabetic";
              }
              ctx.restore();
            }
            ctx.restore();
          }

          // 统一绘制非视角队友状态外环与失联透明度
          for (var omDi = 0; omDi < specOtherMates.length; omDi++) {
            var om = specOtherMates[omDi];
            var omKey = "spec-tm-" + om.slot;
            var omHovered = state.hoverKey === omKey;
            var omRad = omHovered ? 6.6 : 4.8;
            var omDistVal = sp.mapSpanMeters
              ? Math.round(Math.hypot(om.xy[0] - spectatePose.xy[0], om.xy[1] - spectatePose.xy[1]) * sp.mapSpanMeters)
              : (om.dist_m != null ? Math.round(om.dist_m) : null);
            var distTxt = (om.state === "lost_hold" || omDistVal == null || !Number.isFinite(omDistVal))
              ? ""
              : (om.state === "estimated" ? (" · 约 " + omDistVal + "m") : (" · 距观战视角 " + omDistVal + "m"));
            var omStateLabel = om.state === "knocked"
              ? "倒地位置"
              : (om.state === "lost_hold"
                ? "定位消失（保留上次位置）"
                : (om.state === "estimated" ? "位置估算" : "观战反哺定位"));
            entities.push({
              key: omKey,
              kind: "teammate",
              x: om.px[0],
              y: om.px[1],
              hitR: 16,
              legendRaw: om.meta.legendRaw,
              title: om.meta.label,
              sub: (om.meta.name ? om.meta.name + " · " : "") + omStateLabel + distTxt
            });
            ctx.save();
            if (omHovered) {
              ctx.beginPath();
              ctx.arc(om.px[0], om.px[1], 11, 0, Math.PI * 2);
              ctx.fillStyle = om.color.halo;
              ctx.fill();
            }
            if (om.state === "knocked") {
              ctx.beginPath();
              ctx.arc(om.px[0], om.px[1], omRad + 3.2, 0, Math.PI * 2);
              ctx.strokeStyle = "#F87171";
              ctx.lineWidth = 1.8;
              ctx.stroke();
            } else if (om.state === "estimated") {
              ctx.globalAlpha = 0.86;
              ctx.beginPath();
              ctx.arc(om.px[0], om.px[1], omRad + 3.0, 0, Math.PI * 2);
              ctx.strokeStyle = om.color.fill;
              ctx.lineWidth = 1.45;
              ctx.setLineDash([3, 3]);
              ctx.stroke();
              ctx.setLineDash([]);
            } else if (om.state === "lost_hold") {
              ctx.globalAlpha = 0.76;
              ctx.beginPath();
              ctx.arc(om.px[0], om.px[1], omRad + 3.2, 0, Math.PI * 2);
              ctx.strokeStyle = om.color.fill;
              ctx.lineWidth = 1.45;
              ctx.setLineDash([2.5, 3.5]);
              ctx.stroke();
              ctx.setLineDash([]);
            }
            ctx.fillStyle = om.color.fill;
            ctx.strokeStyle = om.color.stroke;
            ctx.lineWidth = 1.8;
            ctx.beginPath();
            ctx.arc(om.px[0], om.px[1], omRad, 0, Math.PI * 2);
            ctx.fill();
            ctx.stroke();
            ctx.restore();
          }

          // 仅在缺失态或估算态叠加外圈虚线环
          var spRad = spHovered ? 7.6 : 6.0;
          var spIsEst = spectatePose.state === "estimated";
          var spIsLost = spectatePose.state === "lost_hold";
          if (spectatePose.heading_deg != null) {
            var spRadAngleA = ((spectatePose.heading_deg - 90) * Math.PI) / 180;
            var spConeSpreadA = (26 * Math.PI) / 180;
            var spConeLenA = 28;
            var spGradA = ctx.createRadialGradient(spp[0], spp[1], 2, spp[0], spp[1], spConeLenA);
            spGradA.addColorStop(0, "rgba(" + spPal.rgb + ", 0.44)");
            spGradA.addColorStop(1, "rgba(" + spPal.rgb + ", 0.0)");
            ctx.fillStyle = spGradA;
            ctx.beginPath();
            ctx.moveTo(spp[0], spp[1]);
            ctx.arc(spp[0], spp[1], spConeLenA, spRadAngleA - spConeSpreadA, spRadAngleA + spConeSpreadA);
            ctx.closePath();
            ctx.fill();
          }
          ctx.save();
          if (spHovered) {
            ctx.beginPath();
            ctx.arc(spp[0], spp[1], spRad + 6, 0, Math.PI * 2);
            ctx.fillStyle = spPal.halo;
            ctx.fill();
          }
          if (spIsEst || spIsLost) {
            ctx.beginPath();
            ctx.arc(spp[0], spp[1], spRad + 3.0, 0, Math.PI * 2);
            ctx.strokeStyle = spPal.fill;
            ctx.lineWidth = 1.5;
            ctx.setLineDash(spIsLost ? [2.5, 3.5] : [3, 3]);
            ctx.stroke();
            ctx.setLineDash([]);
          }
          if (spIsLost) ctx.globalAlpha = 0.80;
          ctx.fillStyle = spPal.fill;
          ctx.strokeStyle = isLight ? "#17191E" : "#0B0E14";
          ctx.lineWidth = 2.2;
          ctx.beginPath();
          ctx.arc(spp[0], spp[1], spRad, 0, Math.PI * 2);
          ctx.fill();
          ctx.stroke();
          ctx.restore();
          var spStateSub = spIsEst
            ? " · 位置估算"
            : (spIsLost ? " · 定位消失（保留上次位置）" : "");
          entities.unshift({
            key: "spectate",
            kind: "teammate",
            x: spp[0],
            y: spp[1],
            hitR: 18,
            legendRaw: spMeta.legendRaw || spectatePose.legend_zh || spectatePose.legend || "",
            title: "观战视角 · " + spMeta.label,
            sub: (spMeta.name ? spMeta.name + " · " : "") + "当前观战视角" + (spectatePose.heading_deg != null ? " · " + Math.round(spectatePose.heading_deg) + "°" : "") + spStateSub
          });
        } else {
          var spRadB = spHovered ? 8.5 : 6.8;
          if (spectatePose.heading_deg != null) {
            // 使用紫色径向渐变视野锥替代生硬朝向短棍
            var spRadAngle = ((spectatePose.heading_deg - 90) * Math.PI) / 180;
            var spConeSpread = (26 * Math.PI) / 180;
            var spConeLen = 28;
            var spGrad = ctx.createRadialGradient(spp[0], spp[1], 2, spp[0], spp[1], spConeLen);
            spGrad.addColorStop(0, "rgba(167, 139, 250, 0.40)");
            spGrad.addColorStop(1, "rgba(167, 139, 250, 0.0)");
            ctx.fillStyle = spGrad;
            ctx.beginPath();
            ctx.moveTo(spp[0], spp[1]);
            ctx.arc(spp[0], spp[1], spConeLen, spRadAngle - spConeSpread, spRadAngle + spConeSpread);
            ctx.closePath();
            ctx.fill();
          }
          ctx.save();
          if (spHovered) {
            ctx.beginPath();
            ctx.arc(spp[0], spp[1], spRadB + 5, 0, Math.PI * 2);
            ctx.fillStyle = "rgba(167, 139, 250, 0.24)";
            ctx.fill();
          }
          ctx.fillStyle = isLight ? "rgba(255, 255, 255, 0.9)" : "rgba(11, 14, 20, 0.9)";
          ctx.strokeStyle = "#A78BFA";
          ctx.lineWidth = 2.5;
          ctx.beginPath();
          ctx.arc(spp[0], spp[1], spRadB, 0, Math.PI * 2);
          ctx.fill();
          ctx.stroke();
          ctx.restore();
          entities.unshift({
            key: "spectate",
            kind: "teammate",
            x: spp[0],
            y: spp[1],
            hitR: 18,
            legendRaw: spectatePose.legend_zh || spectatePose.legend || "",
            title: "观战视角（" + (spectatePose.legend_zh || "队友") + "）",
            sub: "阵亡观战队友轨迹" + (spectatePose.heading_deg != null ? " · " + Math.round(spectatePose.heading_deg) + "°" : "")
          });
        }
      }
      state.hoverEntities = entities;
      updateHoverCard(cssSize);

      // 角落遥测 HUD 优先使用统一连续圈时表逐秒刷新
      var ringClk = evalRingClockAt ? evalRingClockAt(sp, curT) : null;
      var activeRd = null;
      var curRoundForHud = ringClk ? ringClk.round : ((pose && pose.ring_phase != null) ? Number(pose.ring_phase) : (rings.activeRound != null ? Number(rings.activeRound) : null));
      if (curRoundForHud != null && Array.isArray(sp.ringDecisions)) {
        for (var rhi = 0; rhi < sp.ringDecisions.length; rhi++) {
          if (sp.ringDecisions[rhi] && Number(sp.ringDecisions[rhi].round) === curRoundForHud) {
            activeRd = sp.ringDecisions[rhi];
            break;
          }
        }
      }
      if (tlEl) {
        var pills = [];
        if (ringClk) {
          var rcCls = ringClk.closing ? "rmap-pill rmap-pill-closing" : "rmap-pill";
          var rcPctTag = ringClk.closing ? (" " + Math.round(ringClk.closing_pct * 100) + "%") : "";
          var rcScopeTag = "";
          var rcTitleAttr = "";
          if (activeRd && activeRd.scope === "squad_spectate") {
            rcScopeTag = "（小队）";
            rcTitleAttr = ' title="阵亡观战队友视角，归属小队进圈决策，不计入个人战斗数据"';
          }
          var rcTxt = "R" + escapeHtml(ringClk.round) +
            " · " + escapeHtml(ringClk.ring_clock) +
            (ringClk.closing ? (" 缩圈中" + rcPctTag) : "") +
            (activeRd && activeRd.scope === "spectating_no_pos" ? " · 观战中" : rcScopeTag);
          pills.push('<span class="' + rcCls + '"' + rcTitleAttr + ">" + rcTxt + "</span>");
        } else if (pose && pose.ring_phase != null) {
          var isCls = Boolean(pose.ring_closing || rings.isClosing);
          var ringCls = isCls ? "rmap-pill rmap-pill-closing" : "rmap-pill";
          var pctTag = (rings.isClosing && rings.closeProgress != null) ? (" " + Math.round(rings.closeProgress * 100) + "%") : "";
          var rdScopeTag = "";
          var rdTitleAttr = "";
          if (activeRd && activeRd.scope === "squad_spectate") {
            rdScopeTag = "（小队）";
            rdTitleAttr = ' title="阵亡观战队友视角，归属小队进圈决策，不计入个人战斗数据"';
          }
          var ringTxt = "R" + escapeHtml(pose.ring_phase) +
            (activeRd && activeRd.scope === "spectating_no_pos"
              ? " · 观战中（无定位）"
              : ((pose.ring_clock ? " · " + escapeHtml(pose.ring_clock) : "") + (isCls ? (" 缩圈中" + pctTag) : "") + rdScopeTag));
          pills.push('<span class="' + ringCls + '"' + rdTitleAttr + ">" + ringTxt + "</span>");
        }
        if (pose && (pose.squads_left != null || pose.players_left != null)) {
          pills.push('<span class="rmap-pill num">' + (pose.squads_left != null ? escapeHtml(pose.squads_left) + " 队" : "—") +
            (pose.players_left != null ? " · " + escapeHtml(pose.players_left) + " 人" : "") + "</span>");
        }
        if (!inPregamePreDrop) {
          if (inPregameDropship || (!spectatePose && pose && pose.gapKind === "skydive")) {
            pills.push('<span class="rmap-pill rmap-pill-transit">跳伞中</span>');
          } else if (spectatePose && spectatePose.state === "estimated") {
            pills.push('<span class="rmap-pill rmap-pill-interp">位置估算</span>');
          } else if (spectatePose && spectatePose.state === "lost_hold") {
            pills.push('<span class="rmap-pill rmap-pill-interp">定位消失</span>');
          } else if (!spectatePose && pose && pose.gapKind === "interpolated") {
            pills.push('<span class="rmap-pill rmap-pill-interp">位置估算</span>');
          }
        }
        var nextTlHtml = pills.join("");
        if (nextTlHtml !== state.lastTlHtml) {
          state.lastTlHtml = nextTlHtml;
          tlEl.innerHTML = nextTlHtml;
        }
      }
      if (blEl) {
        var blParts = [];
        var evalZone = rings.activeZone || null;
        var evalRound = rings.activeRound != null ? rings.activeRound : (evalZone && evalZone.round != null ? evalZone.round : null);
        if (spectatePose) {
          var spLegFallback = spectatePose.slot != null ? slotMeta(spectatePose.slot).label : "队友";
          var spLegTxt = escapeHtml(spectatePose.legend_zh || spLegFallback);
          var spStateSuffix = spectatePose.state === "estimated"
            ? "（位置估算）"
            : (spectatePose.state === "lost_hold" ? "（定位消失）" : "");
          blParts.push('<span class="rmap-bl-spectate">观战视角（' + spLegTxt + "）" + spStateSuffix + "</span>");
          if (spectatePose.xy && evalZone && Number.isFinite(evalZone.r)) {
            var spEdgeNorm = evalZone.r - Math.hypot(spectatePose.xy[0] - evalZone.cx, spectatePose.xy[1] - evalZone.cy);
            var spPrefix = evalRound != null ? ("R" + evalRound + " ") : "";
            if (sp.mapSpanMeters) {
              var spEdgeM = Math.round(Math.abs(spEdgeNorm) * sp.mapSpanMeters);
              blParts.push(spEdgeNorm >= 0
                ? '<span class="rmap-bl-in">' + spPrefix + "安全区内 · 距边 " + spEdgeM + "m</span>"
                : '<span class="rmap-bl-out">' + spPrefix + "圈外 " + spEdgeM + "m</span>");
            } else {
              blParts.push(spEdgeNorm >= 0
                ? '<span class="rmap-bl-in">' + spPrefix + "安全区内</span>"
                : '<span class="rmap-bl-out">' + spPrefix + "圈外</span>");
            }
          }
          if (spectatePose.slot != null) {
            // 合并失联保持态与视野外方位避免重复提示
            var spOorBySlot = {};
            if (Array.isArray(spectatePose.oor_slots)) {
              for (var soi = 0; soi < spectatePose.oor_slots.length; soi++) {
                var soItem = spectatePose.oor_slots[soi];
                if (!soItem || !Number.isFinite(Number(soItem.slot))) continue;
                spOorBySlot[Number(soItem.slot)] = soItem;
              }
            }
            var spHandledSlots = {};
            for (var blSmIdx = 0; blSmIdx < specOtherMates.length; blSmIdx++) {
              var blSm = specOtherMates[blSmIdx];
              spHandledSlots[blSm.slot] = true;
              if (blSm.state === "lost_hold") {
                var blSmOor = spOorBySlot[blSm.slot] || null;
                if (blSmOor && blSmOor.bearing_deg != null && Number.isFinite(Number(blSmOor.bearing_deg))) {
                  blParts.push('<span class="rmap-bl-out">' + escapeHtml(blSm.meta.label) + " 定位消失 · " + compassDir(Number(blSmOor.bearing_deg)) + "方向</span>");
                } else {
                  blParts.push('<span class="rmap-bl-out">' + escapeHtml(blSm.meta.label) + " 定位消失</span>");
                }
                continue;
              }
              var blSmDistM = null;
              if (spectatePose.xy && sp.mapSpanMeters) {
                blSmDistM = Math.round(Math.hypot(blSm.xy[0] - spectatePose.xy[0], blSm.xy[1] - spectatePose.xy[1]) * sp.mapSpanMeters);
              } else if (blSm.dist_m != null && Number.isFinite(blSm.dist_m)) {
                blSmDistM = Math.round(blSm.dist_m);
              }
              if (blSm.state === "estimated") {
                if (blSmDistM != null && Number.isFinite(blSmDistM)) {
                  blParts.push("<span>" + escapeHtml(blSm.meta.label) + " ~" + blSmDistM + "m（估算）</span>");
                } else {
                  blParts.push("<span>" + escapeHtml(blSm.meta.label) + " 位置估算</span>");
                }
              } else if (blSmDistM != null && Number.isFinite(blSmDistM)) {
                blParts.push("<span>" + escapeHtml(blSm.meta.label) + " " + blSmDistM + "m</span>");
              }
            }
            if (Array.isArray(spectatePose.oor_slots) && spectatePose.oor_slots.length) {
              var spOorLim = Math.min(2, spectatePose.oor_slots.length);
              for (var blOorIdx = 0; blOorIdx < spOorLim; blOorIdx++) {
                var blOor = spectatePose.oor_slots[blOorIdx];
                var blOorSlot = Number(blOor.slot);
                if (blOorSlot === Number(spectatePose.slot) || spHandledSlots[blOorSlot]) continue;
                var blOorMeta = slotMeta(blOorSlot);
                if (blOor.bearing_deg != null && Number.isFinite(Number(blOor.bearing_deg))) {
                  blParts.push('<span class="rmap-bl-out">' + escapeHtml(blOorMeta.label) + "在" + compassDir(Number(blOor.bearing_deg)) + "方向 · 视野外</span>");
                } else {
                  blParts.push('<span class="rmap-bl-out">' + escapeHtml(blOorMeta.label) + "在视野外</span>");
                }
              }
            }
          }
          if (spectatePose.heading_deg != null) {
            blParts.push("<span>朝向 " + Math.round(spectatePose.heading_deg) + "° " + compassDir(spectatePose.heading_deg) + "</span>");
          }
        } else {
          if (pose) {
            // 仅在真正复活过或观战间隔时显示阶段提示 避免普通局全程写开局阶段
            if (pose.segment_id > 0) {
              var segTag = pose.segment_id === 1 ? "复活后" : ("第 " + pose.segment_id + " 次复活");
              blParts.push("<span>" + segTag + (pose.state === "gap" ? "（观战间隔）" : "") + "</span>");
            } else if (pose.state === "gap") {
              blParts.push("<span>观战间隔</span>");
            }
            // 实时圈内或圈外距边距离 始终绑定当前时刻所在圈次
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
            // 合并失联保持态与视野外方位避免重复提示
            var oorBySlot = {};
            if (Array.isArray(rings.oorSlots)) {
              for (var ooi = 0; ooi < rings.oorSlots.length; ooi++) {
                var ooItem = rings.oorSlots[ooi];
                if (!ooItem || !Number.isFinite(Number(ooItem.slot))) continue;
                oorBySlot[Number(ooItem.slot)] = ooItem;
              }
            }
            var handledSlots = {};
            var hasSpecialTmState = false;
            for (var hsi = 0; hsi < validTmPts.length; hsi++) {
              if (validTmPts[hsi].state === "lost_hold" || validTmPts[hsi].state === "estimated") {
                hasSpecialTmState = true;
                break;
              }
            }
            if (validTmPts.length === 1 || hasSpecialTmState) {
              for (var vti = 0; vti < validTmPts.length; vti++) {
                var vt = validTmPts[vti];
                handledSlots[vt.slot] = true;
                if (vt.state === "lost_hold") {
                  var vtOor = oorBySlot[vt.slot] || null;
                  if (vtOor && vtOor.bearing_deg != null && Number.isFinite(Number(vtOor.bearing_deg))) {
                    blParts.push('<span class="rmap-bl-out">' + escapeHtml(vt.meta.label) + " 定位消失 · " + compassDir(Number(vtOor.bearing_deg)) + "方向</span>");
                  } else {
                    blParts.push('<span class="rmap-bl-out">' + escapeHtml(vt.meta.label) + " 定位消失</span>");
                  }
                } else if (vt.state === "estimated") {
                  var estM = (pose.xy && sp.mapSpanMeters)
                    ? Math.round(Math.hypot(vt.xy[0] - pose.xy[0], vt.xy[1] - pose.xy[1]) * sp.mapSpanMeters)
                    : null;
                  if (estM != null && Number.isFinite(estM)) {
                    blParts.push("<span>" + escapeHtml(vt.meta.label) + " ~" + estM + "m（估算）</span>");
                  } else {
                    blParts.push("<span>" + escapeHtml(vt.meta.label) + " 位置估算</span>");
                  }
                } else {
                  var vtM = null;
                  if (pose.xy && sp.mapSpanMeters) {
                    vtM = Math.round(Math.hypot(vt.xy[0] - pose.xy[0], vt.xy[1] - pose.xy[1]) * sp.mapSpanMeters);
                  } else if (validTmPts.length === 1 && rings.spreadInfo && rings.spreadInfo.nearest_mate_m != null) {
                    vtM = Math.round(Number(rings.spreadInfo.nearest_mate_m));
                  }
                  if (vtM != null && Number.isFinite(vtM)) {
                    blParts.push("<span>" + escapeHtml(vt.meta.label) + " " + vtM + "m</span>");
                  }
                }
              }
            } else if (validTmPts.length >= 2) {
              var minTmM = Infinity;
              for (var hmi = 0; hmi < validTmPts.length; hmi++) handledSlots[validTmPts[hmi].slot] = true;
              if (pose.xy && sp.mapSpanMeters) {
                for (var dm = 0; dm < validTmPts.length; dm++) {
                  var distM = Math.hypot(validTmPts[dm].xy[0] - pose.xy[0], validTmPts[dm].xy[1] - pose.xy[1]) * sp.mapSpanMeters;
                  if (distM < minTmM) minTmM = distM;
                }
              } else if (rings.spreadInfo && rings.spreadInfo.nearest_mate_m != null) {
                minTmM = Number(rings.spreadInfo.nearest_mate_m);
              }
              if (Number.isFinite(minTmM)) blParts.push("<span>队友 " + Math.round(minTmM) + "m</span>");
            } else if (rings.spreadInfo && rings.spreadInfo.nearest_mate_m != null) {
              blParts.push("<span>队友 " + Math.round(Number(rings.spreadInfo.nearest_mate_m)) + "m</span>");
            }
            if (Array.isArray(rings.oorSlots) && rings.oorSlots.length) {
              var oorLim = Math.min(2, rings.oorSlots.length);
              for (var oi = 0; oi < oorLim; oi++) {
                var oItem = rings.oorSlots[oi];
                if (handledSlots[oItem.slot]) continue;
                var oMeta = slotMeta(oItem.slot);
                if (rings.recentNearSlots && rings.recentNearSlots[oItem.slot]) {
                  blParts.push("<span>" + escapeHtml(oMeta.label) + "在附近</span>");
                } else if (oItem.bearing_deg != null && Number.isFinite(Number(oItem.bearing_deg))) {
                  blParts.push('<span class="rmap-bl-out">' + escapeHtml(oMeta.label) + "在" + compassDir(Number(oItem.bearing_deg)) + "方向 · 视野外</span>");
                } else {
                  blParts.push('<span class="rmap-bl-out">' + escapeHtml(oMeta.label) + "在视野外</span>");
                }
              }
            } else if (!validTmPts.length && rings.spreadInfo && rings.spreadInfo.out_of_range_count > 0 && rings.spreadInfo.nearest_mate_m == null) {
              // 旧版无分槽位视野外字段时保持原有状态文案
              if (rings.mateNearRecently) {
                blParts.push("<span>队友在附近</span>");
              } else {
                blParts.push('<span class="rmap-bl-out">队友在视野外</span>');
              }
            }
            if (pose.heading_deg != null) {
              blParts.push("<span>朝向 " + Math.round(pose.heading_deg) + "° " + compassDir(pose.heading_deg) + "</span>");
            }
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
