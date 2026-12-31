/* 录像播放页战斗回顾（recording_combat_timeline.js）：与播放器双向同步的新版 Apex 交火节奏图、地图轨迹与异步离线分析 */
(function () {
  "use strict";
  var root = document.getElementById("rec-combat");
  var video = document.getElementById("rec-video");
  if (!root || !video) return;

  var bodyEl = document.getElementById("rec-combat-body");
  var emptyEl = document.getElementById("rec-combat-empty");
  var runBtn = document.getElementById("rec-combat-run");
  var dockBtn = document.getElementById("rec-combat-dock");
  var resetLayoutBtn = document.getElementById("rec-combat-reset-layout");
  var watchSec = root.closest(".rec-watch");
  var openPageEl = document.getElementById("rec-combat-open-page");
  var progWrap = document.getElementById("rec-combat-progress");
  var progBar = document.getElementById("rec-combat-bar");
  var progText = document.getElementById("rec-combat-progress-text");
  var metaEl = document.getElementById("rec-combat-meta");
  var gridEl = document.getElementById("rec-combat-grid");
  var paneMapEl = document.getElementById("rec-combat-pane-map");
  var paneDataEl = document.getElementById("rec-combat-pane-data");
  var splitVEl = document.getElementById("rec-combat-split-v");
  var dockResizeEl = document.getElementById("rec-combat-dock-resize");
  var chartResizeEl = document.getElementById("rec-combat-chart-resize");
  var fightsPaneEl = document.getElementById("rec-combat-fights-pane");
  var fightsResizeEl = document.getElementById("rec-combat-fights-resize");
  var tabFightsN = document.getElementById("rec-tab-fights-n");
  var pressEmptyEl = document.getElementById("rec-combat-press-empty");
  var statsEl = document.getElementById("rec-combat-stats");
  var pressureEl = document.getElementById("rec-combat-pressure");
  var mapHost = document.getElementById("rec-combat-map");
  var ringsEl = document.getElementById("rec-combat-rings");
  var chartWrap = document.getElementById("rec-combat-chart-wrap");
  var tagsEl = document.getElementById("rec-combat-tags");
  var fightsEl = document.getElementById("rec-combat-fights");

  var replay = null;
  var mapWidget = null;
  var chartWidget = null;
  var pollTimer = 0;
  var lead = Math.max(0, Number(root.dataset.lead) || 3);
  var fallbackDuration = Math.max(0, Number(root.dataset.duration) || 0);
  var DOCK_KEY = "evo-watch-combat-dock";
  var dockPref = "side";
  try {
    var savedDock = localStorage.getItem(DOCK_KEY);
    if (savedDock === "bottom" || savedDock === "side") dockPref = savedDock;
  } catch (e) {}

  function applyDockLayout(hasData) {
    if (!watchSec) return;
    var sideOn = Boolean(hasData) && dockPref === "side";
    watchSec.classList.toggle("is-combat-side", sideOn);
    if (dockBtn) {
      dockBtn.hidden = !hasData;
      dockBtn.textContent = sideOn ? "放回下方" : "右侧并排";
      dockBtn.setAttribute("aria-pressed", sideOn ? "true" : "false");
    }
  }
  if (dockBtn) {
    dockBtn.addEventListener("click", function () {
      dockPref = dockPref === "side" ? "bottom" : "side";
      try { localStorage.setItem(DOCK_KEY, dockPref); } catch (e) {}
      applyDockLayout(Boolean(replay));
      if (chartWidget && chartWidget.redraw) chartWidget.redraw();
    });
  }

  /* 绑定战斗回顾内部选项卡 长按换位与边缘缩放 仅作用于新模块 */
  if (window.EvoReplayLayout) {
    window.EvoReplayLayout.initTabs(paneDataEl, {
      onChange: function (tabKey) {
        if (tabKey === "overview" && chartWidget && chartWidget.redraw) {
          requestAnimationFrame(function () { chartWidget.redraw(); });
        }
      }
    });
    window.EvoReplayLayout.initCustomizer({
      storageKey: "evo-watch-combat-layout-v1",
      scopeEl: root,
      resetBtn: resetLayoutBtn,
      groups: [
        {
          id: "watch_panes",
          container: gridEl,
          getAxis: function () {
            var sideMode = watchSec && watchSec.classList.contains("is-combat-side");
            if (sideMode) return "y";
            return root.getBoundingClientRect().width >= 820 ? "x" : "y";
          },
          swapClass: "is-watch-swapped",
          preserveSplitters: true
        }
      ],
      resizers: [
        {
          id: "dockW",
          handle: dockResizeEl,
          axis: "x",
          targetEl: watchSec,
          targetVar: "--rwatch-dock-w",
          min: 350,
          max: 660,
          defaultVal: 430,
          invert: true,
          enabled: function () { return Boolean(watchSec && watchSec.classList.contains("is-combat-side")); },
          measure: function () { return root.getBoundingClientRect().width || 430; },
          onResize: function () { if (chartWidget && chartWidget.redraw) chartWidget.redraw(); }
        },
        {
          id: "bottomSplitV",
          handle: splitVEl,
          axis: "x",
          targetEl: root,
          targetVar: "--rwatch-bottom-left-w",
          min: 280,
          max: 560,
          defaultVal: 390,
          isInverted: function () { return root.classList.contains("is-watch-swapped"); },
          enabled: function () { return Boolean(!watchSec || !watchSec.classList.contains("is-combat-side")); },
          measure: function () { return paneMapEl ? paneMapEl.getBoundingClientRect().width : 390; },
          onResize: function () { if (chartWidget && chartWidget.redraw) chartWidget.redraw(); }
        },
        {
          id: "chartH",
          handle: chartResizeEl,
          axis: "y",
          targetEl: chartWrap,
          targetVar: "--rcchart-plot-h",
          min: 112,
          max: 260,
          defaultVal: 138,
          measure: function () { return chartWrap ? Math.max(112, chartWrap.getBoundingClientRect().height - 46) : 138; },
          onResize: function () { if (chartWidget && chartWidget.redraw) chartWidget.redraw(); }
        },
        {
          id: "fightsH",
          handle: fightsResizeEl,
          axis: "y",
          targetEl: fightsPaneEl,
          targetVar: "--rwatch-fights-h",
          min: 160,
          max: 560,
          defaultVal: 340,
          measure: function () { return fightsEl ? Math.max(160, fightsEl.getBoundingClientRect().height) : 340; }
        }
      ]
    });
  }

  function fmtClock(sec) {
    var s = Math.max(0, Math.floor(Number(sec) || 0));
    var m = Math.floor(s / 60);
    var r = s % 60;
    return m + ":" + (r < 10 ? "0" : "") + r;
  }

  function totalDuration() {
    if (Number.isFinite(video.duration) && video.duration > 0) return video.duration;
    if (replay && replay.duration > 0) return replay.duration;
    return fallbackDuration;
  }

  function jumpTo(t) {
    var target = Math.max(0, Number(t) || 0);
    video.currentTime = target;
    video.play().catch(function () {});
  }

  function stopPoll() {
    if (pollTimer) {
      clearTimeout(pollTimer);
      pollTimer = 0;
    }
  }

  function makeChip(text, cls) {
    var span = document.createElement("span");
    span.className = "rec-fchip" + (cls ? " " + cls : "");
    span.textContent = text;
    return span;
  }

  function buildApexMetrics(data) {
    var s = data.summary || {};
    var dmgSub = "";
    if (s.total_damage_taken != null && s.total_damage_taken > 0) {
      dmgSub = "承伤 " + s.total_damage_taken + (s.overall_trade_ratio != null ? " · 换血 " + s.overall_trade_ratio + "×" : "");
    }
    var fightSub = s.avg_fight_damage != null ? "均伤 " + s.avg_fight_damage : "";
    var kaSub = s.knocks_count ? "击倒 " + s.knocks_count + " 次" : "";
    var metrics = [
      { k: "总伤害", v: s.final_damage != null ? String(s.final_damage) : "—", sub: dmgSub },
      { k: "交火波次", v: String(s.fights_count || 0) + " 波", sub: fightSub },
      { k: "单波最高", v: s.max_fight_damage ? String(s.max_fight_damage) : "—", sub: "" },
      { k: "击杀 / 助攻", v: (s.final_kills != null ? s.final_kills : "—") + " / " + (s.final_assists != null ? s.final_assists : "—"), sub: kaSub }
    ];
    var cracks = Number(s.enemy_shield_cracks) || 0;
    var breaks = s.self_shield_breaks != null ? Number(s.self_shield_breaks) : null;
    if (cracks > 0 || (breaks !== null && breaks > 0)) {
      metrics.push({
        k: "敌方破甲 / 自身碎甲",
        v: String(cracks) + " / " + (breaks !== null ? String(breaks) : "—"),
        sub: ""
      });
    }
    if (data.squad_spread && data.squad_spread.median_nearest_m != null) {
      metrics.push({ k: "最近队友距离", v: String(data.squad_spread.median_nearest_m) + " m", sub: "中位值" });
    }
    return metrics;
  }

  function renderReplay(data) {
    replay = data;
    stopPoll();
    if (progWrap) progWrap.hidden = true;
    emptyEl.hidden = true;
    bodyEl.hidden = false;
    runBtn.hidden = false;
    runBtn.textContent = "重新分析";
    runBtn.disabled = false;
    if (openPageEl) openPageEl.hidden = false;
    applyDockLayout(true);

    var s = data.summary || {};
    var metaParts = [];
    if (data.map_label) metaParts.push(data.map_label);
    if (s.fights_count) metaParts.push(String(s.fights_count) + " 波交火");
    if (s.has_trajectory) metaParts.push("含地图轨迹");
    metaEl.textContent = metaParts.length ? metaParts.join(" · ") : "已生成本局战斗数据";

    statsEl.innerHTML = "";
    var metrics = buildApexMetrics(data);
    statsEl.dataset.count = String(metrics.length);
    for (var i = 0; i < metrics.length; i++) {
      var box = document.createElement("div");
      box.className = "rec-combat-stat";
      var k = document.createElement("span");
      k.className = "rec-combat-k";
      k.textContent = metrics[i].k;
      var v = document.createElement("strong");
      v.className = "rec-combat-v num";
      v.textContent = metrics[i].v;
      box.appendChild(k);
      box.appendChild(v);
      if (metrics[i].sub) {
        var sub = document.createElement("span");
        sub.className = "rec-combat-sub num";
        sub.textContent = metrics[i].sub;
        box.appendChild(sub);
      }
      statsEl.appendChild(box);
    }

    if (chartWrap && window.EvoReplayCombatChart) {
      if (!chartWidget) {
        chartWidget = window.EvoReplayCombatChart.mount(chartWrap, {
          getDuration: totalDuration,
          onSeek: function (t) { jumpTo(t); }
        });
      }
      chartWidget.setReplay(data);
      chartWidget.setTime(video.currentTime || 0);
    }
    if (pressureEl && window.EvoReplayCombatChart && window.EvoReplayCombatChart.renderPressureSummary) {
      window.EvoReplayCombatChart.renderPressureSummary(pressureEl, data);
      if (pressEmptyEl) pressEmptyEl.hidden = !pressureEl.hidden;
    }

    tagsEl.innerHTML = "";
    var tags = data.combat_tags || [];
    for (var ti = 0; ti < tags.length; ti++) {
      (function (tag) {
        var btn = document.createElement("button");
        btn.type = "button";
        btn.className = "rec-combat-tag";
        btn.textContent = tag.label + " · " + fmtClock(tag.t) + "（" + tag.detail + "）";
        btn.addEventListener("click", function () { jumpTo(Math.max(0, tag.t - lead)); });
        tagsEl.appendChild(btn);
      })(tags[ti]);
    }

    fightsEl.innerHTML = "";
    var fights = data.fights || [];
    if (tabFightsN) tabFightsN.textContent = String(fights.length);
    if (!fights.length) {
      var liEmpty = document.createElement("li");
      liEmpty.className = "note";
      liEmpty.textContent = "本局未检测到明显交火伤害变化。";
      fightsEl.appendChild(liEmpty);
    } else {
      for (var fi = 0; fi < fights.length; fi++) {
        (function (fw) {
          var li = document.createElement("li");
          var btn = document.createElement("button");
          btn.type = "button";
          btn.className = "rec-combat-fight";

          var top = document.createElement("div");
          top.className = "rec-combat-fight-top";
          var title = document.createElement("span");
          title.className = "num rec-combat-fight-t";
          title.textContent = "交火 #" + fw.fight_id + " · " + fmtClock(fw.t_start) + "–" + fmtClock(fw.t_last);
          top.appendChild(title);
          if (fw.kills_gained) top.appendChild(makeChip("击杀 +" + fw.kills_gained, "is-kill"));
          btn.appendChild(top);

          var chips = document.createElement("div");
          chips.className = "rec-combat-fight-chips num";
          chips.appendChild(makeChip("伤害 +" + (fw.total_damage || 0)));
          if (fw.damage_taken != null && fw.damage_taken > 0) {
            var tradeCls = (fw.total_damage || 0) >= fw.damage_taken ? "is-good" : "is-bad";
            chips.appendChild(makeChip("换血 " + (fw.total_damage || 0) + ":" + fw.damage_taken, tradeCls));
          }
          if (fw.entry_shield != null) chips.appendChild(makeChip("起手甲 " + fw.entry_shield));
          if (fw.formation && fw.formation.label) {
            var fForm = fw.formation;
            var formCls = fForm.kind === "tight" ? "is-good" : (fForm.kind === "spread" ? "is-bad" : "is-info");
            var formTxt = fForm.label + (fForm.nearest_m != null ? " " + Math.round(Number(fForm.nearest_m)) + "m" : "");
            chips.appendChild(makeChip(formTxt, formCls));
          }
          if (fw.defense_pressure && fw.defense_pressure.level) {
            var dp = fw.defense_pressure;
            var dpTxt = dp.level;
            if (dp.l4_subtype === "L4_trade") dpTxt = "L4 互换";
            else if (dp.l4_subtype === "L4_unanswered") dpTxt = "L4 先减员";
            else if (dp.reset_sec != null) dpTxt = dp.level + " " + dp.reset_sec + "s 重整";
            chips.appendChild(makeChip(dpTxt, dp.outcome === "reset_success" ? "is-good" : "is-bad"));
            if (dp.armor_swap) chips.appendChild(makeChip("瞬换甲", "is-good"));
          }
          if (fw.offense_pressure && fw.offense_pressure.tactic_type === "counter_relief") {
            var op = fw.offense_pressure;
            var opLabel = op.outcome === "counter_reversal" ? "反打翻盘" : (op.outcome === "failed_dying_spray" ? "反打未化解" : "抗压化解");
            chips.appendChild(makeChip(opLabel, op.outcome === "failed_dying_spray" ? "is-bad" : "is-teal"));
          } else if (fw.offense_pressure && fw.offense_pressure.push_sync != null) {
            chips.appendChild(makeChip("前压同步 " + Math.round(Number(fw.offense_pressure.push_sync) * 100) + "%", "is-info"));
          }
          if (fw.assists_gained) chips.appendChild(makeChip("助攻 +" + fw.assists_gained));
          var wLabel = fw.primary_weapon_label || fw.primary_weapon;
          if (wLabel) chips.appendChild(makeChip(wLabel));
          btn.appendChild(chips);

          btn.addEventListener("click", function () {
            jumpTo(Math.max(0, fw.t_start - lead));
            if (mapWidget) mapWidget.focusFight(fw.fight_id);
          });
          li.appendChild(btn);
          fightsEl.appendChild(li);
        })(fights[fi]);
      }
    }

    if (mapHost && window.EvoReplayMap) {
      var hasTraj = Boolean(s.has_trajectory);
      mapHost.hidden = !hasTraj;
      if (paneMapEl) paneMapEl.hidden = !hasTraj;
      if (splitVEl) splitVEl.hidden = !hasTraj;
      root.classList.toggle("has-no-map", !hasTraj);
      if (hasTraj) {
        if (!mapWidget) {
          var legCat = {};
          try { legCat = JSON.parse(root.dataset.legendCatalog || "{}"); } catch (e) {}
          mapWidget = window.EvoReplayMap.mount(mapHost, {
            mapImageUrlTemplate: root.dataset.mapImageUrl || "",
            legendCatalog: legCat,
            onSeek: function (t) { jumpTo(t); }
          });
        }
        mapWidget.setReplay(data);
        mapWidget.setTime(video.currentTime || 0);
      }
    }

    if (ringsEl) {
      ringsEl.innerHTML = "";
      var rDecs = Array.isArray(data.ring_decisions) ? data.ring_decisions : [];
      var hasObsR = rDecs.some(function (x) { return x && x.observed; });
      ringsEl.hidden = !rDecs.length || !hasObsR;
      var wRingBtns = [];
      rDecs.forEach(function (rd) {
        if (!rd) return;
        if (!rd.observed) {
          var divU = document.createElement("span");
          divU.className = "rec-ring-unobs";
          divU.title = rd.reason || "缺少大地图或圈边画面";
          divU.textContent = "R" + rd.round + " 未观测";
          ringsEl.appendChild(divU);
          return;
        }
        var bR = document.createElement("button");
        bR.type = "button";
        bR.className = "rec-ring-pill " + (rd.tier === "macro" ? "is-macro" : "is-micro");
        bR.setAttribute("aria-pressed", "false");
        bR.dataset.round = String(rd.round);
        var txt = "R" + rd.round + " " + (rd.tier_label || "") + (rd.enter_timing ? " · " + rd.enter_timing : "");
        if (rd.inside_ratio != null) txt += "（" + Math.round(Number(rd.inside_ratio) * 100) + "%）";
        bR.textContent = txt;
        bR.title = "点击高亮第 " + rd.round + " 圈安全区与该阶段轨迹（再点取消）";
        bR.addEventListener("click", function () {
          var activeR = mapWidget ? mapWidget.focusRound(rd.round) : null;
          wRingBtns.forEach(function (b) {
            b.setAttribute("aria-pressed", activeR === Number(b.dataset.round) ? "true" : "false");
          });
          if (activeR != null) {
            jumpTo(rd.enter_t != null ? Math.max(0, Number(rd.enter_t) - lead) : Math.max(0, Number(rd.t_start) || 0));
          }
        });
        wRingBtns.push(bR);
        ringsEl.appendChild(bR);
      });
    }
  }

  function showProgress(pct, label, elapsed, powerLabel) {
    if (!progWrap) return;
    progWrap.hidden = false;
    if (progBar) progBar.value = Math.max(0, Math.min(100, Number(pct) || 0));
    if (progText) {
      var pTag = powerLabel ? ("[" + powerLabel + "] ") : "";
      progText.textContent = pTag + (label || "正在分析…") + (elapsed != null ? "（已用 " + Math.round(elapsed) + " 秒）" : "");
    }
  }

  function pollStatus() {
    stopPoll();
    var statusUrl = root.dataset.analyzeStatusUrl;
    if (!statusUrl) return;
    fetch(statusUrl + "&v=" + encodeURIComponent(root.dataset.v || ""), { credentials: "same-origin" })
      .then(function (r) { return r.json(); })
      .then(function (res) {
        if (!res || !res.ok) return;
        if (res.state === "running") {
          runBtn.disabled = true;
          runBtn.textContent = "分析中…";
          showProgress(res.pct, res.label, res.elapsed_s, res.power_label);
          pollTimer = setTimeout(pollStatus, 1200);
        } else if (res.state === "done") {
          if (res.replay) {
            renderReplay(res.replay);
          } else {
            fetch(root.dataset.replayUrl, { credentials: "same-origin" })
              .then(function (r) { return r.json(); })
              .then(function (d) { if (d && d.ok && d.replay) renderReplay(d.replay); })
              .catch(function () {});
          }
        } else if (res.state === "error") {
          if (progWrap) progWrap.hidden = true;
          runBtn.disabled = false;
          runBtn.textContent = replay ? "重新分析" : "生成复盘";
          emptyEl.hidden = false;
          emptyEl.textContent = res.error || "离线分析失败，请稍后重试。";
        }
      })
      .catch(function () {
        pollTimer = setTimeout(pollStatus, 2500);
      });
  }

  var syncRaf = 0;
  function syncMediaTime() {
    var cur = video.currentTime || 0;
    if (chartWidget) chartWidget.setTime(cur);
    if (mapWidget) mapWidget.setTime(cur);
  }
  function stopSyncLoop() {
    if (syncRaf) {
      cancelAnimationFrame(syncRaf);
      syncRaf = 0;
    }
  }
  function tickSyncLoop() {
    syncRaf = 0;
    syncMediaTime();
    if (!video.paused && !video.ended) {
      syncRaf = requestAnimationFrame(tickSyncLoop);
    }
  }
  function startSyncLoop() {
    if (syncRaf || video.paused || video.ended) return;
    syncRaf = requestAnimationFrame(tickSyncLoop);
  }

  video.addEventListener("play", startSyncLoop);
  video.addEventListener("pause", function () {
    stopSyncLoop();
    syncMediaTime();
  });
  video.addEventListener("ended", function () {
    stopSyncLoop();
    syncMediaTime();
  });
  video.addEventListener("seeked", syncMediaTime);
  video.addEventListener("timeupdate", function () {
    if (video.paused || video.ended) syncMediaTime();
  });

  runBtn.addEventListener("click", function () {
    var guard = window.EvoReplayLayout && window.EvoReplayLayout.confirmIfApexRunning
      ? window.EvoReplayLayout.confirmIfApexRunning({ statusUrl: root.dataset.analyzeStatusUrl })
      : Promise.resolve(true);
    guard.then(function (ok) {
      if (!ok) return;
      var startUrl = root.dataset.analyzeStartUrl || root.dataset.analyzeUrl;
      runBtn.disabled = true;
      runBtn.textContent = "分析中…";
      emptyEl.hidden = true;
      showProgress(5, "正在准备离线全景分析…", 0);
      var form = new FormData();
      form.append("token", root.dataset.token || "");
      form.append("v", root.dataset.v || "");
      fetch(startUrl, { method: "POST", body: form, credentials: "same-origin" })
        .then(function (r) { return r.json(); })
        .then(function (res) {
          if (res && res.ok && res.replay) {
            renderReplay(res.replay);
          } else if (res && res.ok && res.state === "running") {
            showProgress(res.pct, res.label, 0, res.power_label);
            pollTimer = setTimeout(pollStatus, 1200);
          } else {
            if (progWrap) progWrap.hidden = true;
            runBtn.disabled = false;
            runBtn.textContent = replay ? "重新分析" : "生成复盘";
            emptyEl.hidden = false;
            emptyEl.textContent = (res && res.error) || "离线分析未能启动。";
          }
        })
        .catch(function () {
          if (progWrap) progWrap.hidden = true;
          runBtn.disabled = false;
          runBtn.textContent = replay ? "重新分析" : "生成复盘";
          emptyEl.hidden = false;
          emptyEl.textContent = "离线分析请求失败，请稍后重试。";
        });
    });
  });

  window.addEventListener("pagehide", function () {
    stopPoll();
    stopSyncLoop();
  });

  fetch(root.dataset.replayUrl, { credentials: "same-origin" })
    .then(function (r) { return r.json(); })
    .then(function (res) {
      if (res && res.ok && res.replay) {
        renderReplay(res.replay);
      } else {
        bodyEl.hidden = true;
        emptyEl.hidden = false;
        if (res && res.has_model) {
          runBtn.hidden = false;
          emptyEl.textContent = "这段录像还没有分析数据，点击右上角「生成复盘」即可离线生成伤害、交火与移动轨迹。";
        } else {
          runBtn.hidden = true;
          emptyEl.textContent = "未检测到识别模型，暂时无法离线分析录像。";
        }
      }
      pollStatus();
    })
    .catch(function () {});
})();
