/* 赛后战斗显微镜（recording_combat_timeline.js）：与播放器双向同步的伤害/DPS 曲线与交火波次列表 */
(function () {
  var root = document.getElementById("rec-combat");
  var video = document.getElementById("rec-video");
  if (!root || !video) return;

  var bodyEl = document.getElementById("rec-combat-body");
  var emptyEl = document.getElementById("rec-combat-empty");
  var runBtn = document.getElementById("rec-combat-run");
  var metaEl = document.getElementById("rec-combat-meta");
  var statsEl = document.getElementById("rec-combat-stats");
  var canvas = document.getElementById("rec-combat-canvas");
  var tagsEl = document.getElementById("rec-combat-tags");
  var fightsEl = document.getElementById("rec-combat-fights");

  var replay = null;
  var lead = Math.max(0, Number(root.dataset.lead) || 3);
  var fallbackDuration = Math.max(0, Number(root.dataset.duration) || 0);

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

  function drawChart() {
    if (!replay || !canvas) return;
    var samples = replay.samples || [];
    var fights = replay.fights || [];
    var dur = totalDuration();
    if (!dur || !samples.length) return;

    var dpr = Math.max(1, Math.min(2, window.devicePixelRatio || 1));
    var cssW = Math.max(240, canvas.clientWidth || 640);
    var cssH = 112;
    if (canvas.width !== Math.round(cssW * dpr) || canvas.height !== Math.round(cssH * dpr)) {
      canvas.width = Math.round(cssW * dpr);
      canvas.height = Math.round(cssH * dpr);
    }
    var ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, cssW, cssH);

    var styles = getComputedStyle(document.documentElement);
    var cLine = styles.getPropertyValue("--border").trim() || "rgba(128,128,128,0.25)";
    var cAccent = styles.getPropertyValue("--accent").trim() || "#e11d48";
    var cInfo = styles.getPropertyValue("--p3-bg").trim() || "#2563eb";
    var cText = styles.getPropertyValue("--text").trim() || "#111";

    var padT = 14, padB = 18, plotH = cssH - padT - padB;
    var maxDmg = 100;
    for (var i = 0; i < samples.length; i++) {
      if (samples[i].damage > maxDmg) maxDmg = samples[i].damage;
    }

    // 交火波次浅色区间带
    ctx.fillStyle = "rgba(59, 130, 246, 0.10)";
    for (var f = 0; f < fights.length; f++) {
      var x0 = (Math.max(0, fights[f].t_start) / dur) * cssW;
      var x1 = (Math.min(dur, Math.max(fights[f].t_last, fights[f].t_start + 3.0)) / dur) * cssW;
      ctx.fillRect(x0, padT, Math.max(4, x1 - x0), plotH);
    }

    // 轻参考网格与底线
    ctx.strokeStyle = cLine;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, padT + plotH);
    ctx.lineTo(cssW, padT + plotH);
    ctx.moveTo(0, padT + plotH * 0.5);
    ctx.lineTo(cssW, padT + plotH * 0.5);
    ctx.stroke();

    // 累计伤害阶梯面积填充 + 清晰主曲线
    var pts = [];
    for (var k = 0; k < samples.length; k++) {
      if (samples[k].damage == null) continue;
      pts.push({
        x: (samples[k].t / dur) * cssW,
        y: padT + plotH - (samples[k].damage / maxDmg) * plotH
      });
    }
    if (pts.length) {
      var grad = ctx.createLinearGradient(0, padT, 0, padT + plotH);
      grad.addColorStop(0, "rgba(59, 130, 246, 0.26)");
      grad.addColorStop(1, "rgba(59, 130, 246, 0.02)");
      ctx.fillStyle = grad;
      ctx.beginPath();
      ctx.moveTo(pts[0].x, padT + plotH);
      for (var p = 0; p < pts.length; p++) {
        if (p > 0) ctx.lineTo(pts[p].x, pts[p - 1].y);
        ctx.lineTo(pts[p].x, pts[p].y);
      }
      ctx.lineTo(pts[pts.length - 1].x, padT + plotH);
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

    // 当前播放头竖线
    var curX = (Math.max(0, Math.min(dur, video.currentTime || 0)) / dur) * cssW;
    ctx.strokeStyle = cAccent;
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(curX, 0);
    ctx.lineTo(curX, cssH);
    ctx.stroke();

    ctx.fillStyle = cText;
    ctx.font = "11px sans-serif";
    ctx.fillText("累计伤害 " + maxDmg + " · 点击任意位置或下方波次跳转", 6, 12);
  }

  function renderReplay(data) {
    replay = data;
    emptyEl.hidden = true;
    bodyEl.hidden = false;
    runBtn.hidden = false;
    runBtn.textContent = "重新分析";
    runBtn.disabled = false;

    var s = data.summary || {};
    var m = data.model_meta || {};
    metaEl.textContent = "已封存赛后复盘 · 模型 " + (m.release_version || "EVO-CRNN") + " (" + (m.backend || "cv2") + ")";

    statsEl.innerHTML = "";
    var maxFightDmg = s.max_fight_damage || 0;
    if (!maxFightDmg && data.fights && data.fights.length) {
      for (var mi = 0; mi < data.fights.length; mi++) {
        if (data.fights[mi].total_damage > maxFightDmg) maxFightDmg = data.fights[mi].total_damage;
      }
    }
    var metrics = [
      ["识别伤害", s.final_damage != null ? String(s.final_damage) : "—"],
      ["交火波次", String(s.fights_count || 0) + " 波"],
      ["单波最高伤害", maxFightDmg ? String(maxFightDmg) : "—"],
      ["击杀 / 助攻", (s.final_kills != null ? s.final_kills : "—") + " / " + (s.final_assists != null ? s.final_assists : "—")]
    ];
    for (var i = 0; i < metrics.length; i++) {
      var box = document.createElement("div");
      box.className = "rec-combat-stat";
      var k = document.createElement("span");
      k.className = "rec-combat-k";
      k.textContent = metrics[i][0];
      var v = document.createElement("strong");
      v.className = "rec-combat-v num";
      v.textContent = metrics[i][1];
      box.appendChild(k);
      box.appendChild(v);
      statsEl.appendChild(box);
    }

    tagsEl.innerHTML = "";
    var tags = data.combat_tags || [];
    for (var ti = 0; ti < tags.length; ti++) {
      (function (tag) {
        var btn = document.createElement("button");
        btn.type = "button";
        btn.className = "rec-combat-tag";
        btn.textContent = tag.label + " · " + fmtClock(tag.t) + " (" + tag.detail + ")";
        btn.addEventListener("click", function () { jumpTo(Math.max(0, tag.t - lead)); });
        tagsEl.appendChild(btn);
      })(tags[ti]);
    }

    fightsEl.innerHTML = "";
    var fights = data.fights || [];
    if (!fights.length) {
      var liEmpty = document.createElement("li");
      liEmpty.className = "note";
      liEmpty.textContent = "本局未检测到明显交火伤害增量。";
      fightsEl.appendChild(liEmpty);
    } else {
      for (var fi = 0; fi < fights.length; fi++) {
        (function (fw) {
          var li = document.createElement("li");
          var btn = document.createElement("button");
          btn.type = "button";
          btn.className = "rec-combat-fight";
          var title = "交火 #" + fw.fight_id + " · " + fmtClock(fw.t_start) + "–" + fmtClock(fw.t_last);
          var detail = "伤害 +" + fw.total_damage;
          if (fw.kills_gained) detail += " · 击杀 +" + fw.kills_gained;
          if (fw.assists_gained) detail += " · 助攻 +" + fw.assists_gained;
          var wLabel = fw.primary_weapon_label || fw.primary_weapon;
          if (wLabel) detail += " · " + wLabel;
          btn.innerHTML = '<span class="num rec-combat-fight-t"></span><span class="rec-combat-fight-d"></span>';
          btn.querySelector(".rec-combat-fight-t").textContent = title;
          btn.querySelector(".rec-combat-fight-d").textContent = detail;
          btn.addEventListener("click", function () { jumpTo(Math.max(0, fw.t_start - lead)); });
          li.appendChild(btn);
          fightsEl.appendChild(li);
        })(fights[fi]);
      }
    }
    drawChart();
  }

  canvas.addEventListener("click", function (e) {
    var dur = totalDuration();
    if (!dur) return;
    var rect = canvas.getBoundingClientRect();
    var ratio = Math.max(0, Math.min(1, (e.clientX - rect.left) / Math.max(1, rect.width)));
    jumpTo(ratio * dur);
  });

  video.addEventListener("timeupdate", drawChart);
  window.addEventListener("resize", drawChart);

  runBtn.addEventListener("click", function () {
    runBtn.disabled = true;
    runBtn.textContent = "分析中…";
    emptyEl.hidden = false;
    emptyEl.textContent = "正在离线回扫本局 HUD 伤害流，请稍候数秒…";
    var form = new FormData();
    form.append("token", root.dataset.token || "");
    form.append("v", root.dataset.v || "");
    fetch(root.dataset.analyzeUrl, { method: "POST", body: form, credentials: "same-origin" })
      .then(function (r) { return r.json(); })
      .then(function (res) {
        if (res && res.ok && res.replay) {
          renderReplay(res.replay);
        } else {
          runBtn.disabled = false;
          runBtn.textContent = "生成战斗复盘";
          emptyEl.hidden = false;
          emptyEl.textContent = (res && res.error) || "离线分析未能生成复盘数据。";
        }
      })
      .catch(function () {
        runBtn.disabled = false;
        runBtn.textContent = "生成战斗复盘";
        emptyEl.hidden = false;
        emptyEl.textContent = "离线分析请求失败，请稍后重试。";
      });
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
          emptyEl.textContent = "这段历史录像尚未生成战斗显微镜复盘，点击右上角「生成战斗复盘」即可离线秒扫。";
        } else {
          runBtn.hidden = true;
          emptyEl.textContent = "尚未检测到热插拔 EVO-CRNN 模型权重（请设置 EVO_CRNN_MODEL_DIR 或放入 models/evo_crnn/）。";
        }
      }
    })
    .catch(function () {});
})();
