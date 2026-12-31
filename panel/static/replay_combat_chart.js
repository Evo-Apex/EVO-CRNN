/* 交火节奏 累计伤害与攻防双向压力带时间轴 供复盘页与播放页共用 */
(function () {
  "use strict";

  function fmtClock(sec) {
    var s = Math.max(0, Math.floor(Number(sec) || 0));
    var m = Math.floor(s / 60);
    var r = s % 60;
    return m + ":" + (r < 10 ? "0" : "") + r;
  }

  function clamp(v, lo, hi) {
    return Math.max(lo, Math.min(hi, v));
  }

  function roundTopBar(ctx, x, y, w, h, r) {
    var rad = Math.min(r, w * 0.5, h);
    ctx.beginPath();
    ctx.moveTo(x, y + h);
    ctx.lineTo(x, y + rad);
    ctx.quadraticCurveTo(x, y, x + rad, y);
    ctx.lineTo(x + w - rad, y);
    ctx.quadraticCurveTo(x + w, y, x + w, y + rad);
    ctx.lineTo(x + w, y + h);
    ctx.closePath();
  }

  function pctStr(rate) {
    if (rate == null || !Number.isFinite(Number(rate))) return "—";
    return Math.round(Number(rate) * 100) + "%";
  }

  function formatEpisodeTip(ep) {
    if (!ep) return null;
    if (ep.side === "defense") {
      var head = ep.peak_level + " " + (ep.level_label || "防守承压") + " · " + fmtClock(ep.t_onset);
      if (ep.t_end > ep.t_onset + 0.8) head += "–" + fmtClock(ep.t_end);
      var parts = [];
      if (ep.l4_subtype === "L4_trade") parts.push("互换倒地");
      else if (ep.l4_subtype === "L4_unanswered") parts.push("无互换先倒");
      else if (ep.outcome_label) parts.push(ep.outcome_label);
      if (ep.reset_sec != null) parts.push("重整 " + ep.reset_sec + "s");
      else if (ep.ttc_sec != null) parts.push("顶压 " + ep.ttc_sec + "s");
      if (ep.armor_swap) parts.push("瞬换甲");
      if (ep.in_ring_pressure) parts.push("圈外");
      return { head: head, sub: parts.join(" · ") };
    }
    var isCounter = ep.tactic_type === "counter_relief";
    var oHead = (ep.tactic_label || "进攻施压") + "（" + ep.peak_level + "）· " + fmtClock(ep.t_onset);
    var oParts = [];
    if (ep.outcome_label) oParts.push(ep.outcome_label);
    if (ep.damage_dealt) oParts.push("伤害 +" + ep.damage_dealt);
    if (isCounter && ep.incoming_pause_sec != null) oParts.push("止血 " + ep.incoming_pause_sec + "s");
    if (ep.push_sync != null) oParts.push("前压同步 " + Math.round(Number(ep.push_sync) * 100) + "%");
    if (ep.knock_to_finish_sec != null) oParts.push("收割 " + ep.knock_to_finish_sec + "s");
    return { head: oHead, sub: oParts.join(" · ") };
  }

  function renderPressureSummary(host, replay) {
    if (!host) return;
    host.innerHTML = "";
    var p = replay && replay.pressure;
    if (!p || !Array.isArray(p.episodes) || !p.episodes.length) {
      host.hidden = true;
      return;
    }
    var sum = p.summary || {};
    var defBy = sum.defense_by_level || {};
    var offC = sum.offense_commit || {};
    var offP = sum.offense_poke || {};
    var cr = sum.counter_relief || {};
    var cards = [];

    /* 防守抗压摘要 聚合 L2 及以上有效承压回合 */
    var l2pCnt = 0, l2pReset = 0, l2pCas = 0;
    var resetSecs = [];
    var s15Num = 0, s15Den = 0;
    for (var i = 0; i < p.episodes.length; i++) {
      var ep = p.episodes[i];
      if (!ep || ep.side !== "defense") continue;
      if (ep.peak_level === "L2" || ep.peak_level === "L3" || ep.peak_level === "L4") {
        l2pCnt++;
        if (ep.outcome === "reset_success") {
          l2pReset++;
          if (ep.reset_sec != null) resetSecs.push(Number(ep.reset_sec));
        }
        if (ep.outcome === "casualty") l2pCas++;
        if (ep.survive_15s !== null && ep.survive_15s !== undefined) {
          s15Den++;
          if (ep.survive_15s) s15Num++;
        }
      }
    }
    if (l2pCnt > 0) {
      var defSub = [];
      if (l2pReset > 0) {
        resetSecs.sort(function (a, b) { return a - b; });
        var medR = resetSecs.length ? resetSecs[Math.floor(resetSecs.length / 2)] : null;
        defSub.push("重整 " + l2pReset + "/" + l2pCnt + (medR != null ? "（" + medR.toFixed(1) + "s）" : ""));
      }
      if (l2pCas > 0) defSub.push("减员 " + l2pCas + " 次");
      if (s15Den > 0) defSub.push("15s 零减员 " + Math.round((s15Num / s15Den) * 100) + "%");
      cards.push({ k: "防守抗压", v: "L2+ 承压 " + l2pCnt + " 次", sub: defSub.join(" · ") });
    } else if (defBy.L1 && defBy.L1.count) {
      cards.push({ k: "防守抗压", v: "轻度消耗 " + defBy.L1.count + " 次", sub: "未发生碎甲与减员" });
    }

    /* 主动进攻摘要 拆分团战推进与远程消耗 */
    var cTot = (Number(offC.O1_count) || 0) + (Number(offC.O2_count) || 0) + (Number(offC.O3_count) || 0);
    var pTot = (Number(offP.O1_count) || 0) + (Number(offP.O2_count) || 0) + (Number(offP.O3_count) || 0);
    if (cTot > 0 || pTot > 0) {
      var offV = cTot > 0
        ? ("团战 " + cTot + " 波" + (offC.O3_count ? " · 破点 " + offC.O3_count : (offC.O2_count ? " · 破甲 " + offC.O2_count : "")))
        : ("远程消耗 " + pTot + " 波");
      var offSub = [];
      if (offC.crack_to_knock_rate != null) offSub.push("破甲转倒 " + pctStr(offC.crack_to_knock_rate));
      if (offC.median_push_sync != null) offSub.push("前压同步 " + pctStr(offC.median_push_sync));
      if (offC.median_knock_to_finish_sec != null) offSub.push("收割 " + offC.median_knock_to_finish_sec + "s");
      if (cTot > 0 && pTot > 0) offSub.push("远程消耗 " + pTot + " 波");
      cards.push({ k: "进攻施压", v: offV, sub: offSub.join(" · ") });
    }

    /* 抗压反打化解与瞬换甲摘要 */
    var swaps = Number(sum.armor_swaps) || 0;
    if ((Number(cr.counter_count) || 0) > 0 || (Number(cr.l2plus_alive_episodes) || 0) > 0 || swaps > 0) {
      var crV = (Number(cr.counter_count) || 0) > 0
        ? ("反打 " + cr.counter_count + "/" + (cr.l2plus_alive_episodes || cr.counter_count) + " 次")
        : (swaps > 0 ? ("瞬换甲 " + swaps + " 次") : "未触发反打");
      var crSub = [];
      if (cr.success_rate != null) crSub.push("化解成功 " + pctStr(cr.success_rate));
      if (cr.reset_rate_with_counter != null && cr.reset_rate_without_counter != null) {
        crSub.push("反打重整 " + pctStr(cr.reset_rate_with_counter) + " vs 纯躲 " + pctStr(cr.reset_rate_without_counter));
      }
      if ((Number(cr.counter_count) || 0) > 0 && swaps > 0) crSub.push("瞬换甲 " + swaps + " 次");
      cards.push({ k: "抗压化解", v: crV, sub: crSub.join(" · ") });
    }

    if (!cards.length) {
      host.hidden = true;
      return;
    }

    var grid = document.createElement("div");
    grid.className = "rcpress-grid";
    var tones = { "防守抗压": "is-def", "进攻施压": "is-off", "抗压化解": "is-rel" };
    for (var ci = 0; ci < cards.length; ci++) {
      var box = document.createElement("div");
      box.className = "rcpress-card " + (tones[cards[ci].k] || "");
      var kEl = document.createElement("span");
      kEl.className = "rcpress-k";
      var dotEl = document.createElement("i");
      dotEl.className = "rcpress-dot";
      dotEl.setAttribute("aria-hidden", "true");
      kEl.appendChild(dotEl);
      kEl.appendChild(document.createTextNode(cards[ci].k));
      var vEl = document.createElement("strong");
      vEl.className = "rcpress-v num";
      vEl.textContent = cards[ci].v;
      box.appendChild(kEl);
      box.appendChild(vEl);
      if (cards[ci].sub) {
        var sEl = document.createElement("span");
        sEl.className = "rcpress-sub num";
        sEl.textContent = cards[ci].sub;
        box.appendChild(sEl);
      }
      grid.appendChild(box);
    }
    host.appendChild(grid);

    var noteParts = [];
    if (p.observability === "pov_visual") {
      if (p.squad_vitals_scope === "full_3p_shields") {
        noteParts.push("第一视角统计（已含 3 人护甲与倒地状态，不含队友独立破甲与单杀）");
      } else {
        noteParts.push("第一视角统计（不含队友独立破甲与单杀）");
      }
    }
    if (p.squad_vitals_scope === "self_shield_plus_mate_hp") noteParts.push("防守承压当前按本人护甲与队友血量评估");
    if (noteParts.length) {
      var noteEl = document.createElement("p");
      noteEl.className = "note rcpress-note";
      noteEl.textContent = noteParts.join(" · ");
      host.appendChild(noteEl);
    }
    host.hidden = false;
  }

  function mount(host, options) {
    var opts = options || {};
    host.innerHTML =
      '<div class="rcchart">' +
        '<div class="rcchart-head">' +
          '<span class="rcchart-title">交火节奏与攻防压力</span>' +
          '<div class="rcchart-leg" aria-hidden="true">' +
            '<span class="rcchart-leg-i"><i class="rcchart-sw rcchart-sw-line"></i>累计伤害</span>' +
            '<span class="rcchart-leg-i"><i class="rcchart-sw rcchart-sw-kill"></i>减员波次</span>' +
            '<span class="rcchart-leg-i"><i class="rcchart-sw rcchart-sw-trade"></i>常规交火</span>' +
            '<span class="rcchart-leg-i"><i class="rcchart-sw rcchart-sw-loss"></i>承压波次</span>' +
            '<span class="rcchart-leg-i" data-rc-press-leg hidden><i class="rcchart-sw rcchart-sw-counter"></i>抗压化解</span>' +
            '<span class="rcchart-leg-i" data-rc-crack-leg hidden><i class="rcchart-sw rcchart-sw-crack"></i>破甲</span>' +
          '</div>' +
        '</div>' +
        '<div class="rcchart-stage">' +
          '<canvas class="rcchart-canvas" height="138" aria-label="交火节奏与攻防压力时间轴 点击跳转时刻"></canvas>' +
          '<div class="rcchart-tip" hidden aria-hidden="true"></div>' +
        '</div>' +
      '</div>';

    var canvas = host.querySelector(".rcchart-canvas");
    var tipEl = host.querySelector(".rcchart-tip");
    var crackLeg = host.querySelector("[data-rc-crack-leg]");
    var pressLeg = host.querySelector("[data-rc-press-leg]");

    var state = {
      replay: null,
      duration: 0,
      curT: 0,
      hoverX: null,
      hoverY: null,
      hoverT: null,
      hoverFightIdx: -1,
      hoverEp: null,
      bars: [],
      epRects: [],
      raf: 0
    };

    function resolveDuration() {
      if (typeof opts.getDuration === "function") {
        var ext = Number(opts.getDuration());
        if (Number.isFinite(ext) && ext > 0) return ext;
      }
      if (state.duration > 0) return state.duration;
      return 0;
    }

    function fightTone(fw, events) {
      var t0 = Number(fw.t_start) || 0;
      var t1 = Math.max(t0, Number(fw.t_last) || t0);
      var kills = Number(fw.kills_gained) || 0;
      var hasKnock = false;
      var selfDown = false;
      for (var i = 0; i < events.length; i++) {
        var ev = events[i];
        var et = Number(ev.t);
        if (!Number.isFinite(et) || et < t0 - 2.0 || et > t1 + 3.0) continue;
        var tp = ev.type || ev.kind;
        if (tp === "knock") hasKnock = true;
        if (tp === "knocked" || tp === "dead") selfDown = true;
      }
      if (kills > 0 || hasKnock) return "kill";
      var dealt = Number(fw.total_damage) || 0;
      var taken = fw.damage_taken != null ? Number(fw.damage_taken) : null;
      if (selfDown || (taken != null && taken >= 40 && taken > dealt * 1.2)) return "loss";
      return "trade";
    }

    function unpackSamples(data) {
      if (Array.isArray(data.samples)) return data.samples;
      var sc = data.samples_col;
      if (!sc || !Array.isArray(sc.cols) || !Array.isArray(sc.rows)) return [];
      var out = [];
      for (var i = 0; i < sc.rows.length; i++) {
        var r = sc.rows[i];
        if (!Array.isArray(r)) continue;
        var obj = {};
        var lim = Math.min(sc.cols.length, r.length);
        for (var j = 0; j < lim; j++) {
          if (r[j] != null) obj[sc.cols[j]] = r[j];
        }
        out.push(obj);
      }
      return out;
    }

    function mergeDamageSeries(samples, microSamples) {
      var pts = [];
      for (var i = 0; i < samples.length; i++) {
        if (samples[i] && samples[i].damage != null) {
          pts.push({ t: Number(samples[i].t) || 0, damage: Number(samples[i].damage) });
        }
      }
      if (Array.isArray(microSamples) && microSamples.length) {
        for (var j = 0; j < microSamples.length; j++) {
          var m = microSamples[j];
          if (m && m.damage != null && m.t != null) {
            pts.push({ t: Number(m.t) || 0, damage: Number(m.damage) });
          }
        }
        pts.sort(function (a, b) { return a.t - b.t; });
      }
      return pts;
    }

    function bucketCurveByPixel(rawPts, plotW) {
      var maxBuckets = Math.max(120, Math.floor(plotW));
      if (rawPts.length <= maxBuckets * 2) return rawPts;
      var buckets = [];
      var curPx = -1;
      var bFirst = null, bMin = null, bMax = null, bLast = null;
      function flush() {
        if (!bFirst) return;
        buckets.push(bFirst);
        if (bMin && bMin !== bFirst && bMin !== bLast) buckets.push(bMin);
        if (bMax && bMax !== bFirst && bMax !== bLast && bMax !== bMin) buckets.push(bMax);
        if (bLast && bLast !== bFirst) buckets.push(bLast);
      }
      for (var i = 0; i < rawPts.length; i++) {
        var pt = rawPts[i];
        var px = Math.floor(pt.x);
        if (px !== curPx) {
          flush();
          curPx = px;
          bFirst = bMin = bMax = bLast = pt;
        } else {
          if (pt.y > bMin.y) bMin = pt;
          if (pt.y < bMax.y) bMax = pt;
          bLast = pt;
        }
      }
      flush();
      return buckets;
    }

    function findDamageAt(samples, t) {
      if (!samples.length) return null;
      var last = null;
      for (var i = 0; i < samples.length; i++) {
        var s = samples[i];
        if ((Number(s.t) || 0) > t) break;
        if (s.damage != null) last = Number(s.damage);
      }
      return last;
    }

    function scheduleDraw() {
      if (state.raf) return;
      state.raf = requestAnimationFrame(function () {
        state.raf = 0;
        draw();
      });
    }

    function updateTooltip(cssW) {
      if (!tipEl) return;
      if (state.hoverT == null || !state.replay) {
        tipEl.hidden = true;
        return;
      }
      var samples = unpackSamples(state.replay);
      var dmgSeries = mergeDamageSeries(samples, state.replay.micro_samples);
      var fights = state.replay.fights || [];
      var dmg = findDamageAt(dmgSeries, state.hoverT);
      var lines = [];
      if (state.hoverEp) {
        var eTip = formatEpisodeTip(state.hoverEp);
        if (eTip) {
          lines.push("<strong>" + eTip.head + "</strong>");
          if (eTip.sub) lines.push("<span>" + eTip.sub + "</span>");
        }
      } else if (state.hoverFightIdx >= 0 && state.hoverFightIdx < fights.length) {
        var fw = fights[state.hoverFightIdx];
        var head = "交火 #" + fw.fight_id + " · " + fmtClock(fw.t_start) + "–" + fmtClock(fw.t_last);
        var parts = ["伤害 +" + (fw.total_damage || 0)];
        if (fw.damage_taken != null && fw.damage_taken > 0) parts.push("换血 " + (fw.total_damage || 0) + ":" + fw.damage_taken);
        if (fw.entry_shield != null) parts.push("起手甲 " + fw.entry_shield);
        if (fw.kills_gained) parts.push("击杀 +" + fw.kills_gained);
        if (fw.assists_gained) parts.push("助攻 +" + fw.assists_gained);
        var wLbl = fw.primary_weapon_label || fw.primary_weapon;
        if (wLbl) parts.push(wLbl);
        lines.push("<strong>" + head + "</strong>");
        lines.push("<span>" + parts.join(" · ") + "</span>");
      } else {
        lines.push("<strong>" + fmtClock(state.hoverT) + "</strong>");
        lines.push("<span>累计伤害 " + (dmg != null ? dmg : "—") + "</span>");
      }
      tipEl.innerHTML = lines.join("");
      tipEl.hidden = false;
      var left = clamp(state.hoverX, 82, Math.max(82, cssW - 82));
      tipEl.style.left = left + "px";
    }

    function draw() {
      var data = state.replay;
      var dur = resolveDuration();
      if (!data || !canvas || !(dur > 0)) return;

      var samples = unpackSamples(data);
      var dmgSeries = mergeDamageSeries(samples, data.micro_samples);
      var fights = Array.isArray(data.fights) ? data.fights : [];
      var segments = Array.isArray(data.segments) ? data.segments : [];
      var events = Array.isArray(data.events) ? data.events : [];
      var audioEvs = Array.isArray(data.audio_events) ? data.audio_events : [];
      var vitals = data.vitals_summary || null;
      var selfBreaks = (vitals && Array.isArray(vitals.self_shield_breaks)) ? vitals.self_shield_breaks : [];
      var pressEps = (data.pressure && Array.isArray(data.pressure.episodes)) ? data.pressure.episodes : [];
      var hasPress = pressEps.length > 0;

      var dpr = Math.max(1, Math.min(2, window.devicePixelRatio || 1));
      var cssW = Math.max(240, canvas.clientWidth || 500);
      var bandH = hasPress ? 30 : 0;
      var customH = parseFloat(getComputedStyle(host).getPropertyValue("--rcchart-plot-h"));
      var baseH = Number.isFinite(customH) && customH >= 110 ? clamp(customH, 110, 300) : 138;
      var cssH = Math.round(baseH) + bandH;
      canvas.style.height = cssH + "px";
      if (canvas.width !== Math.round(cssW * dpr) || canvas.height !== Math.round(cssH * dpr)) {
        canvas.width = Math.round(cssW * dpr);
        canvas.height = Math.round(cssH * dpr);
      }
      var ctx = canvas.getContext("2d");
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, cssW, cssH);

      var styles = getComputedStyle(document.documentElement);
      var isLight = document.documentElement.getAttribute("data-theme") === "light";
      var cBorder = styles.getPropertyValue("--border").trim() || "rgba(148,163,184,0.22)";
      var cMuted = styles.getPropertyValue("--muted").trim() || "#8A94A6";
      var cAccent = styles.getPropertyValue("--accent").trim() || "#FF5A5A";
      var cInfo = styles.getPropertyValue("--p3-bg").trim() || "#4C9AFF";

      var padL = 6;
      var padR = 6;
      var padT = 14;
      var axisH = 16;
      var eventH = 16;
      var plotW = Math.max(40, cssW - padL - padR);
      var plotH = cssH - padT - eventH - bandH - axisH;
      var plotBottom = padT + plotH;
      var evMidY = plotBottom + eventH * 0.5;
      var pressTop = plotBottom + eventH;
      var pressMidY = pressTop + bandH * 0.5;
      var pressBottom = pressTop + bandH;
      var axisY = cssH - 3;

      function xOf(t) {
        return padL + (clamp(Number(t) || 0, 0, dur) / dur) * plotW;
      }

      // 1. 复活间隔阴影带
      if (segments.length > 1) {
        ctx.fillStyle = isLight ? "rgba(239, 68, 68, 0.08)" : "rgba(239, 68, 68, 0.14)";
        for (var si = 1; si < segments.length; si++) {
          var g0 = xOf(segments[si - 1].t_end);
          var g1 = xOf(segments[si].t_start);
          if (g1 > g0) ctx.fillRect(g0, padT, Math.max(3, g1 - g0), plotH + eventH);
        }
      }

      // 2. 水平参考线（0 / 50% / 100%）与纵轴微标
      var maxDmg = 100;
      for (var i = 0; i < dmgSeries.length; i++) {
        if ((dmgSeries[i].damage || 0) > maxDmg) maxDmg = Number(dmgSeries[i].damage);
      }
      ctx.strokeStyle = cBorder;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(padL, plotBottom); ctx.lineTo(padL + plotW, plotBottom);
      ctx.moveTo(padL, padT + plotH * 0.5); ctx.lineTo(padL + plotW, padT + plotH * 0.5);
      ctx.moveTo(padL, plotBottom + eventH); ctx.lineTo(padL + plotW, plotBottom + eventH);
      ctx.stroke();

      ctx.fillStyle = cMuted;
      ctx.font = "10px sans-serif";
      ctx.fillText(String(maxDmg), padL + 2, padT + 9);
      ctx.fillText(String(Math.round(maxDmg * 0.5)), padL + 2, padT + plotH * 0.5 - 3);

      // 3. 单波交火伤害柱（替代 3 秒峰值 DPS 竖条）
      var maxFightDmg = 100;
      for (var fi = 0; fi < fights.length; fi++) {
        var fd = Number(fights[fi].total_damage) || 0;
        if (fd > maxFightDmg) maxFightDmg = fd;
      }
      var toneColors = {
        kill: { fill: isLight ? "rgba(217, 119, 6, 0.34)" : "rgba(245, 158, 11, 0.38)", stroke: "#F59E0B" },
        loss: { fill: isLight ? "rgba(220, 38, 38, 0.28)" : "rgba(248, 113, 113, 0.34)", stroke: "#F87171" },
        trade: { fill: isLight ? "rgba(37, 99, 235, 0.22)" : "rgba(96, 165, 250, 0.28)", stroke: "#60A5FA" }
      };

      var bars = [];
      for (var bi = 0; bi < fights.length; bi++) {
        var fw = fights[bi];
        var t0 = Number(fw.t_start) || 0;
        var t1 = Math.max(t0, Number(fw.t_last) || t0);
        var x0 = xOf(t0);
        var x1 = xOf(t1);
        var rawW = x1 - x0;
        var barW = clamp(rawW, 7, 36);
        var cx = (x0 + x1) * 0.5;
        var bx = clamp(cx - barW * 0.5, padL, padL + plotW - barW);
        var frac = clamp((Number(fw.total_damage) || 0) / maxFightDmg, 0.08, 1);
        var barH = Math.max(6, frac * (plotH * 0.72));
        var by = plotBottom - barH;
        var tone = fightTone(fw, events);
        var isHover = bi === state.hoverFightIdx;
        var isNow = state.curT >= t0 - 1.5 && state.curT <= t1 + 2.0;
        bars.push({ idx: bi, x0: bx - 3, x1: bx + barW + 3, t0: t0, t1: t1 });

        var pal = toneColors[tone];
        ctx.save();
        roundTopBar(ctx, bx, by, barW, barH, 3);
        ctx.fillStyle = pal.fill;
        if (isHover || isNow) ctx.globalAlpha = 1.0;
        else ctx.globalAlpha = 0.85;
        ctx.fill();
        ctx.strokeStyle = pal.stroke;
        ctx.lineWidth = (isHover || isNow) ? 1.5 : 1.0;
        ctx.stroke();
        ctx.restore();
      }
      state.bars = bars;

      // 4. 累计伤害阶梯曲线 20Hz 微样本融合与像素级极值分桶确保 60fps 零锯齿
      var rawPts = [];
      for (var k = 0; k < dmgSeries.length; k++) {
        rawPts.push({
          x: xOf(dmgSeries[k].t),
          y: plotBottom - (Number(dmgSeries[k].damage) / maxDmg) * plotH
        });
      }
      var pts = bucketCurveByPixel(rawPts, plotW);
      if (pts.length) {
        var grad = ctx.createLinearGradient(0, padT, 0, plotBottom);
        grad.addColorStop(0, isLight ? "rgba(37, 99, 235, 0.18)" : "rgba(76, 154, 255, 0.22)");
        grad.addColorStop(1, "rgba(76, 154, 255, 0.01)");
        ctx.fillStyle = grad;
        ctx.beginPath();
        ctx.moveTo(pts[0].x, plotBottom);
        for (var p = 0; p < pts.length; p++) {
          if (p > 0) ctx.lineTo(pts[p].x, pts[p - 1].y);
          ctx.lineTo(pts[p].x, pts[p].y);
        }
        ctx.lineTo(pts[pts.length - 1].x, plotBottom);
        ctx.closePath();
        ctx.fill();

        ctx.strokeStyle = cInfo;
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.moveTo(pts[0].x, pts[0].y);
        for (var p2 = 1; p2 < pts.length; p2++) {
          ctx.lineTo(pts[p2].x, pts[p2 - 1].y);
          ctx.lineTo(pts[p2].x, pts[p2].y);
        }
        ctx.stroke();
      }

      // 5. 底部独立事件轨（敌方破甲 / 自身碎甲 / 击杀 / 击倒）
      for (var ai = 0; ai < audioEvs.length; ai++) {
        var ae = audioEvs[ai];
        if (!ae || ae.t == null) continue;
        var ax = xOf(ae.t);
        ctx.strokeStyle = ae.type === "shield_crack" ? "#38BDF8" : (ae.type === "shield_heal" ? "#A78BFA" : "#F59E0B");
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.moveTo(ax, plotBottom + 3);
        ctx.lineTo(ax, plotBottom + eventH - 3);
        ctx.stroke();
      }
      for (var sbi = 0; sbi < selfBreaks.length; sbi++) {
        var bx2 = xOf(selfBreaks[sbi]);
        ctx.strokeStyle = "#FB7185";
        ctx.lineWidth = 1.6;
        ctx.beginPath();
        ctx.moveTo(bx2, plotBottom + 4);
        ctx.lineTo(bx2, plotBottom + eventH - 4);
        ctx.stroke();
      }
      for (var ei = 0; ei < events.length; ei++) {
        var ev = events[ei];
        if (!ev || ev.t == null) continue;
        var tp = ev.type || ev.kind;
        var ex = xOf(ev.t);
        if (tp === "kill") {
          ctx.fillStyle = "#FF5A5A";
          ctx.beginPath();
          ctx.arc(ex, evMidY, 3.6, 0, Math.PI * 2);
          ctx.fill();
        } else if (tp === "knock") {
          ctx.fillStyle = "#F59E0B";
          ctx.beginPath();
          ctx.moveTo(ex, evMidY - 3.8);
          ctx.lineTo(ex + 3.8, evMidY);
          ctx.lineTo(ex, evMidY + 3.8);
          ctx.lineTo(ex - 3.8, evMidY);
          ctx.closePath();
          ctx.fill();
        }
      }

      /* 5.5 攻防双向压力带 向上进攻与抗压反打 向下防守承压 */
      var epRects = [];
      if (hasPress) {
        ctx.strokeStyle = cBorder;
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(padL, pressMidY); ctx.lineTo(padL + plotW, pressMidY);
        ctx.moveTo(padL, pressBottom); ctx.lineTo(padL + plotW, pressBottom);
        ctx.stroke();

        var defCols = {
          L1: "#FCA5A5",
          L2: "#FB923C",
          L3: "#EF4444",
          L4: "#E11D48"
        };
        var defHeights = { L1: 4, L2: 7, L3: 10, L4: 12 };
        var offCols = {
          poke_pressure: "#60A5FA",
          crack_pressure: "#38BDF8",
          knock_push: "#F59E0B",
          counter_relief: "#2DD4BF"
        };
        var offHeights = { O1: 5, O2: 8, O3: 11 };

        for (var pi = 0; pi < pressEps.length; pi++) {
          var pep = pressEps[pi];
          if (!pep || pep.t_onset == null) continue;
          var px0 = xOf(pep.t_onset);
          var px1 = xOf(Math.max(Number(pep.t_onset) || 0, Number(pep.t_end) || Number(pep.t_onset) || 0));
          var pw = clamp(px1 - px0, 5, 42);
          var isEpHover = state.hoverEp === pep;
          if (pep.side === "defense") {
            var dh = defHeights[pep.peak_level] || 6;
            var dCol = pep.l4_subtype === "L4_trade" ? "#C084FC" : (defCols[pep.peak_level] || "#FB923C");
            var dy = pressMidY + 1;
            ctx.save();
            ctx.fillStyle = dCol;
            ctx.globalAlpha = isEpHover ? 1.0 : 0.82;
            ctx.fillRect(px0, dy, pw, dh);
            if (pep.outcome === "reset_success") {
              ctx.fillStyle = "#34D399";
              ctx.beginPath();
              ctx.arc(px0 + pw, dy + dh - 1.5, 2.3, 0, Math.PI * 2);
              ctx.fill();
            }
            ctx.restore();
            epRects.push({ ep: pep, x0: px0 - 3, x1: px0 + pw + 3, y0: pressMidY, y1: pressBottom });
          } else {
            var oh = offHeights[pep.peak_level] || 6;
            var oCol = offCols[pep.tactic_type] || "#38BDF8";
            var oy = pressMidY - 1 - oh;
            ctx.save();
            ctx.fillStyle = oCol;
            ctx.globalAlpha = isEpHover ? 1.0 : 0.88;
            ctx.fillRect(px0, oy, pw, oh);
            ctx.restore();
            epRects.push({ ep: pep, x0: px0 - 3, x1: px0 + pw + 3, y0: pressTop, y1: pressMidY });
          }
        }
      }
      state.epRects = epRects;

      /* 6 底部时间刻度 */
      ctx.fillStyle = cMuted;
      ctx.font = "10px sans-serif";
      var ticks = 4;
      for (var ti = 0; ti <= ticks; ti++) {
        var fracT = ti / ticks;
        var tx = padL + fracT * plotW;
        var lbl = fmtClock(fracT * dur);
        if (ti === 0) ctx.textAlign = "left";
        else if (ti === ticks) ctx.textAlign = "right";
        else ctx.textAlign = "center";
        ctx.fillText(lbl, tx, axisY);
      }
      ctx.textAlign = "left";

      /* 7 悬停准星与播放头竖线 */
      var guideBottom = hasPress ? pressBottom : (plotBottom + eventH);
      if (state.hoverX != null) {
        ctx.save();
        ctx.strokeStyle = isLight ? "rgba(15, 23, 42, 0.25)" : "rgba(255, 255, 255, 0.28)";
        ctx.setLineDash([3, 3]);
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(state.hoverX, padT);
        ctx.lineTo(state.hoverX, guideBottom);
        ctx.stroke();
        ctx.restore();
      }
      var curX = xOf(state.curT);
      ctx.strokeStyle = cAccent;
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      ctx.moveTo(curX, padT - 4);
      ctx.lineTo(curX, guideBottom);
      ctx.stroke();

      updateTooltip(cssW);
    }

    canvas.addEventListener("pointermove", function (e) {
      var dur = resolveDuration();
      if (!dur || !state.replay) return;
      var rect = canvas.getBoundingClientRect();
      var sx = clamp(e.clientX - rect.left, 0, rect.width);
      var sy = clamp(e.clientY - rect.top, 0, rect.height);
      var plotW = Math.max(40, rect.width - 12);
      var t = clamp((sx - 6) / plotW, 0, 1) * dur;
      state.hoverX = sx;
      state.hoverY = sy;
      state.hoverT = t;
      var hitEp = null;
      for (var ei2 = 0; ei2 < state.epRects.length; ei2++) {
        var r = state.epRects[ei2];
        if (sx >= r.x0 && sx <= r.x1 && sy >= r.y0 && sy <= r.y1) {
          hitEp = r.ep;
          break;
        }
      }
      state.hoverEp = hitEp;
      var hit = -1;
      if (!hitEp) {
        for (var i = 0; i < state.bars.length; i++) {
          if (sx >= state.bars[i].x0 && sx <= state.bars[i].x1) {
            hit = state.bars[i].idx;
            break;
          }
        }
      }
      state.hoverFightIdx = hit;
      scheduleDraw();
    });

    canvas.addEventListener("pointerleave", function () {
      state.hoverX = null;
      state.hoverY = null;
      state.hoverT = null;
      state.hoverFightIdx = -1;
      state.hoverEp = null;
      if (tipEl) tipEl.hidden = true;
      scheduleDraw();
    });

    canvas.addEventListener("click", function (e) {
      var dur = resolveDuration();
      if (!dur || typeof opts.onSeek !== "function") return;
      if (state.hoverEp && state.hoverEp.t_onset != null) {
        opts.onSeek(Math.max(0, Number(state.hoverEp.t_onset) - 1.5));
        return;
      }
      var rect = canvas.getBoundingClientRect();
      var sx = clamp(e.clientX - rect.left, 0, rect.width);
      var plotW = Math.max(40, rect.width - 12);
      var t = clamp((sx - 6) / plotW, 0, 1) * dur;
      opts.onSeek(t);
    });

    var ro = typeof ResizeObserver === "function" ? new ResizeObserver(scheduleDraw) : null;
    if (ro) {
      ro.observe(canvas);
      ro.observe(host);
    }
    else window.addEventListener("resize", scheduleDraw);

    var mo = typeof MutationObserver === "function" ? new MutationObserver(scheduleDraw) : null;
    if (mo) mo.observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });

    return {
      setReplay: function (data) {
        state.replay = data;
        var dur = data ? Number(data.duration) || 0 : 0;
        if (!dur && data && data.samples && data.samples.length) {
          dur = Number(data.samples[data.samples.length - 1].t) || 0;
        }
        state.duration = dur;
        state.hoverX = null;
        state.hoverY = null;
        state.hoverT = null;
        state.hoverFightIdx = -1;
        state.hoverEp = null;
        if (crackLeg) {
          var hasCrack = Boolean(data && Array.isArray(data.audio_events) && data.audio_events.some(function (a) { return a && a.type === "shield_crack"; }));
          crackLeg.hidden = !hasCrack;
        }
        if (pressLeg) {
          var hasCounter = Boolean(data && data.pressure && Array.isArray(data.pressure.episodes) && data.pressure.episodes.some(function (ep) { return ep && ep.tactic_type === "counter_relief"; }));
          pressLeg.hidden = !hasCounter;
        }
        scheduleDraw();
      },
      setTime: function (t) {
        state.curT = Math.max(0, Number(t) || 0);
        scheduleDraw();
      },
      redraw: function () {
        scheduleDraw();
      },
      destroy: function () {
        if (state.raf) cancelAnimationFrame(state.raf);
        if (ro) ro.disconnect();
        if (mo) mo.disconnect();
      }
    };
  }

  window.EvoReplayCombatChart = { mount: mount, fmtClock: fmtClock, renderPressureSummary: renderPressureSummary };
})();
