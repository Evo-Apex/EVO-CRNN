/* 赛后全景 2D 战术地图交互控制器 依赖 replay_spatial_model.js 与 replay_map_renderer.js */
(function () {
  "use strict";

  function isSafeIconUrl(url) {
    if (!url || typeof url !== "string") return false;
    var u = url.trim();
    return Boolean(u) && ((u.indexOf("/") === 0 && u.indexOf("//") !== 0) || /^https?:\/\//i.test(u) || /^data:image\//i.test(u));
  }

  function _M() { return window.EvoReplaySpatialModel; }
  function _R() { return window.EvoReplayMapRenderer; }
  function clamp(v, lo, hi) { return _M().clamp(v, lo, hi); }
  function clampCamera(px, py, z) { return _M().clampCamera(px, py, z); }
  function resolvePregameWindow(r, sp) { return _M().resolvePregameWindow(r, sp); }
  function fmtClock(sec) { return _M().fmtClock(sec); }
  function installRovingToolbar(bar) { return _M().installRovingToolbar(bar); }
  function prepareSpatialData(replay) { return _M().prepareSpatialData(replay); }
  function interpolatePose(pts, t, micro) { return _M().interpolatePose(pts, t, micro); }
  function findSpectatePoseAt(sp, t) { return _M().findSpectatePoseAt(sp, t); }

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
          '<button type="button" class="rmap-pregame-toggle" data-rmap-pregame-toggle hidden aria-expanded="true">收起选角信息</button>' +
          '<div class="rmap-pregame-overlay" data-rmap-pregame hidden></div>' +
          '<div class="rmap-hover-card" data-rmap-hover hidden aria-hidden="true"></div>' +
        '</div>' +
        '<div class="rmap-legend" aria-label="图例">' +
          '<span class="rmap-leg-item"><i class="rmap-dot rmap-dot-seg0"></i>移动轨迹</span>' +
          '<span class="rmap-leg-item"><i class="rmap-dash"></i>跳伞 / 估算</span>' +
          '<span class="rmap-leg-item" data-leg-respawn hidden><i class="rmap-dot rmap-dot-seg1"></i>复活后</span>' +
          '<span class="rmap-leg-item" data-leg-spectate hidden><i class="rmap-dash" style="background:transparent;border-top:2px dashed #A78BFA;height:0;"></i>观战轨迹</span>' +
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
    var pregameToggleBtn = host.querySelector("[data-rmap-pregame-toggle]");
    var pregameOverlayEl = host.querySelector("[data-rmap-pregame]");
    var respawnLeg = host.querySelector("[data-leg-respawn]");
    var spectateLeg = host.querySelector("[data-leg-spectate]");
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
      lastHoverKey: "",
      userAdjustedCamera: false,
      autoZoomedAfterLanding: true,
      pregameCollapsed: false,
      lastPregameSig: "",
      pregameDom: null,
      poppedSlots: {}
    };

    function applyCamera(panX, panY, zoom) {
      var cam = clampCamera(panX, panY, zoom);
      state.panX = cam.panX;
      state.panY = cam.panY;
      state.zoom = cam.zoom;
      return cam;
    }

    function getPregameMeta(replay) {
      var pgInfo = resolvePregameWindow(replay, state.spatial);
      return (pgInfo && pgInfo.tDropship !== null) ? pgInfo : null;
    }

    function makeEl(tag, cls, txt) {
      var el = document.createElement(tag);
      if (cls) el.className = cls;
      if (txt != null) el.textContent = txt;
      return el;
    }

    function setPregameAvatar(slotObj, iconUrl, ch) {
      var nextIcon = iconUrl || "";
      var nextCh = ch || "队";
      if (slotObj.lastIcon === nextIcon && slotObj.lastChar === nextCh) return;
      slotObj.lastIcon = nextIcon;
      slotObj.lastChar = nextCh;
      var oldEl = slotObj.avatarEl;
      var nextEl;
      if (nextIcon) {
        nextEl = makeEl("img", "rmap-pregame-avatar");
        nextEl.src = nextIcon;
        nextEl.alt = "";
        nextEl.addEventListener("error", function () {
          var badge = makeEl("span", "rmap-pregame-avatar", nextCh);
          badge.setAttribute("aria-hidden", "true");
          if (nextEl.parentNode === slotObj.el) {
            slotObj.el.replaceChild(badge, nextEl);
            slotObj.avatarEl = badge;
            slotObj.lastIcon = "";
          }
        });
      } else {
        nextEl = makeEl("span", "rmap-pregame-avatar", nextCh);
        nextEl.setAttribute("aria-hidden", "true");
      }
      if (oldEl && oldEl.parentNode === slotObj.el) {
        slotObj.el.replaceChild(nextEl, oldEl);
      } else {
        slotObj.el.insertBefore(nextEl, slotObj.legendEl || null);
      }
      slotObj.avatarEl = nextEl;
    }

    function updatePregameOverlay() {
      if (!pregameOverlayEl || !pregameToggleBtn) return;
      var pgMeta = getPregameMeta(state.replay);
      if (!pgMeta || state.t >= pgMeta.tDropship) {
        pregameOverlayEl.hidden = true;
        pregameToggleBtn.hidden = true;
        state.lastPregameSig = "";
        state.poppedSlots = {};
        return;
      }
      pregameToggleBtn.hidden = false;
      pregameToggleBtn.textContent = state.pregameCollapsed ? "显示选角信息" : "收起选角信息";
      pregameToggleBtn.setAttribute("aria-expanded", state.pregameCollapsed ? "false" : "true");
      pregameOverlayEl.hidden = state.pregameCollapsed;
      if (state.pregameCollapsed) return;

      // 仅渲染实际观测到的赛前阶段 不硬编码固定四步
      var phases = Array.isArray(pgMeta.raw.phases) ? pgMeta.raw.phases.filter(Boolean) : [];
      var curPh = phases.find(function (ph) { return state.t >= Number(ph.t_start) && state.t < Number(ph.t_end); }) || null;
      var legendPh = phases.find(function (ph) { return (ph.phase || ph.key) === "legend_select"; }) || null;
      var isWaitingPhase = Boolean(
        (curPh && (curPh.phase || curPh.key) === "waiting") ||
        (legendPh && Number.isFinite(Number(legendPh.t_start)) && state.t < Number(legendPh.t_start))
      );

      var match = (state.replay && state.replay.match) || {};
      var pickOrder = Array.isArray(pgMeta.raw.pick_order) ? pgMeta.raw.pick_order : [];
      var hasPickTimes = pickOrder.some(function (p) {
        return p && Number.isFinite(Number(p.t_start)) && Number.isFinite(Number(p.t_end));
      });
      var slotWindows = Array.isArray(pgMeta.raw.slot_windows) ? pgMeta.raw.slot_windows : [];
      var rawMembers = pickOrder.length
        ? pickOrder.slice(0, 3)
        : [{ is_self: true, legend_zh: match.legend_zh || match.legend, name: match.player_name, icon: match.icon }].concat(
            Array.isArray(match.teammates) && match.teammates.length
              ? match.teammates.slice(0, 2)
              : (match.teammates_legend_zh || match.teammates_legend || []).slice(0, 2).map(function (lz, idx) {
                  return { legend_zh: lz, _fallbackIdx: idx + 1 };
                })
          );
      var members = rawMembers.filter(Boolean).map(function (p, i) {
        var legRaw = p.legend_zh || p.legend || "";
        var leg = resolveLegend(legRaw);
        var isSelf = Boolean(p.is_self);
        var isWaiting = false;
        var isActive = false;
        var isPicked = false;
        if (isWaitingPhase) {
          isWaiting = true;
          delete state.poppedSlots[i];
        } else if (hasPickTimes && Number.isFinite(Number(p.t_start)) && Number.isFinite(Number(p.t_end))) {
          var pt0 = Number(p.t_start);
          var pt1 = Number(p.t_end);
          if (state.t < pt0) {
            isWaiting = true;
            delete state.poppedSlots[i];
          } else if (state.t < pt1) {
            isActive = true;
            state.poppedSlots[i] = true;
          } else {
            isPicked = true;
            state.poppedSlots[i] = true;
          }
        } else if (slotWindows[i] && Array.isArray(slotWindows[i]) && slotWindows[i].length >= 2) {
          var wt0 = Number(slotWindows[i][0]);
          var wt1 = Number(slotWindows[i][1]);
          if (Number.isFinite(wt0) && Number.isFinite(wt1)) {
            if (state.t < wt0) {
              isWaiting = true;
              delete state.poppedSlots[i];
            } else if (state.t < wt1) {
              isActive = true;
              state.poppedSlots[i] = true;
            } else {
              isPicked = true;
              state.poppedSlots[i] = true;
            }
          } else {
            isWaiting = !legRaw;
            isPicked = Boolean(legRaw);
            if (isPicked) state.poppedSlots[i] = true;
          }
        } else {
          isWaiting = !legRaw;
          isPicked = Boolean(legRaw);
          if (isPicked) state.poppedSlots[i] = true;
        }
        var displayName = (typeof p.name === "string" && p.name.trim())
          ? p.name.trim()
          : (isSelf ? (match.player_name || "本人") : (p.slot != null ? ("队友 " + p.slot) : ("队友 " + (p._fallbackIdx || i))));
        return {
          isSelf: isSelf,
          isWaiting: isWaiting,
          isActive: isActive,
          isPicked: isPicked,
          isPop: Boolean(state.poppedSlots[i]),
          legend: isWaiting ? "待选角" : (leg ? leg.name : (legRaw || "待选角")),
          name: displayName,
          icon: isWaiting ? "" : (isSafeIconUrl(p.icon) ? p.icon : ((leg && isSafeIconUrl(leg.url)) ? leg.url : ""))
        };
      });

      // 仅在阶段结构或人数变化时重建节点 帧间仅切换状态类保留弹簧动画
      var phaseSig = phases.map(function (ph) {
        return (ph.phase || ph.key || "") + ":" + (ph.label || "");
      }).join(",");
      var orderSig = rawMembers.filter(Boolean).map(function (p) {
        return (p.is_self ? "1" : "0") + ":" + (p.slot != null ? p.slot : "") + ":" + (p.legend_zh || p.legend || "") + ":" + (p.name || "");
      }).join(",");
      var structSig = phaseSig + "|" + members.length + "|" + orderSig;
      if (!state.pregameDom || state.lastPregameSig !== structSig) {
        state.lastPregameSig = structSig;
        var card = makeEl("div", "rmap-pregame-card");
        var stepsWrap = makeEl("div", "rmap-pregame-steps");
        var stepEls = phases.map(function (ph) {
          var lbl = (typeof ph.label === "string" && ph.label.trim()) ? ph.label.trim() : (ph.phase || ph.key || "");
          var displayLbl = lbl === "小队与捍卫者展示" ? "小队与捍卫者" : lbl;
          var stEl = makeEl("span", "rmap-pregame-step", displayLbl);
          stEl.title = lbl;
          stepsWrap.appendChild(stEl);
          return stEl;
        });
        card.appendChild(stepsWrap);

        var statusEl = makeEl("p", "rmap-pregame-sub note", "");
        statusEl.hidden = true;
        card.appendChild(statusEl);

        var rosterWrap = makeEl("div", "rmap-pregame-roster");
        var memberEls = members.map(function () {
          var mEl = makeEl("div", "rmap-pregame-member");
          var av = makeEl("span", "rmap-pregame-avatar", "队");
          av.setAttribute("aria-hidden", "true");
          var legEl = makeEl("span", "rmap-pregame-legend", "待选角");
          var nameEl = makeEl("span", "rmap-pregame-name", "");
          mEl.appendChild(av);
          mEl.appendChild(legEl);
          mEl.appendChild(nameEl);
          rosterWrap.appendChild(mEl);
          return { el: mEl, avatarEl: av, legendEl: legEl, nameEl: nameEl, lastIcon: "", lastChar: "队", lastLegend: "待选角", lastName: "" };
        });
        card.appendChild(rosterWrap);
        pregameOverlayEl.textContent = "";
        pregameOverlayEl.appendChild(card);
        state.pregameDom = { stepEls: stepEls, statusEl: statusEl, memberEls: memberEls };
      }

      var dom = state.pregameDom;
      for (var si = 0; si < phases.length && si < dom.stepEls.length; si++) {
        var phItem = phases[si];
        var phS = Number(phItem.t_start);
        var phE = Number(phItem.t_end);
        var stNode = dom.stepEls[si];
        stNode.classList.toggle("is-done", Number.isFinite(phE) && state.t >= phE);
        stNode.classList.toggle("is-current", Number.isFinite(phS) && Number.isFinite(phE) && state.t >= phS && state.t < phE);
      }
      if (dom.statusEl) {
        dom.statusEl.hidden = !isWaitingPhase;
        if (isWaitingPhase && dom.statusEl.textContent !== "等待玩家加入对局") {
          dom.statusEl.textContent = "等待玩家加入对局";
        }
      }
      for (var mi = 0; mi < members.length && mi < dom.memberEls.length; mi++) {
        var mem = members[mi];
        var slot = dom.memberEls[mi];
        slot.el.classList.toggle("is-self", mem.isSelf);
        slot.el.classList.toggle("is-waiting", mem.isWaiting);
        slot.el.classList.toggle("is-active", mem.isActive);
        slot.el.classList.toggle("is-picked", mem.isPicked);
        slot.el.classList.toggle("is-pop", mem.isPop);
        var avCh = mem.isWaiting ? (mem.isSelf ? "我" : "队") : (mem.legend ? mem.legend.slice(0, 1) : (mem.isSelf ? "我" : "队"));
        setPregameAvatar(slot, mem.icon, avCh);
        if (slot.lastLegend !== mem.legend) {
          slot.lastLegend = mem.legend;
          slot.legendEl.textContent = mem.legend;
        }
        if (slot.lastName !== mem.name) {
          slot.lastName = mem.name;
          slot.nameEl.textContent = mem.name;
        }
      }
    }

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
        var pgMeta = getPregameMeta(state.replay);
        if (!pgMeta || state.t >= (pgMeta.tLanding !== null ? pgMeta.tLanding : pgMeta.tDropship)) {
          var p = interpolatePose(state.spatial.pts, state.t, state.spatial.microSamples);
          var spPose = (!p || !p.xy || p.state !== "locked") ? findSpectatePoseAt(state.spatial, state.t) : null;
          var targetXY = (p && p.xy && p.state === "locked") ? p.xy : (spPose && spPose.xy ? spPose.xy : (p && p.xy ? p.xy : null));
          if (targetXY) {
            applyCamera(targetXY[0], targetXY[1], state.zoom < 1.8 ? 2.4 : state.zoom);
          }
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
        applyCamera(0.5, 0.5, 1.0);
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
        applyCamera(0.5, 0.5, 1.0);
        return;
      }
      var span = Math.max(0.18, maxX - minX, maxY - minY);
      applyCamera((minX + maxX) * 0.5, (minY + maxY) * 0.5, clamp(0.78 / span, _M().MIN_ZOOM, 4.5));
    }

    function resetFullView() {
      applyCamera(0.5, 0.5, 1.0);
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
      updatePregameOverlay();
      var R = _R();
      if (!R) return;
      R.drawMapCanvas({
        canvas: canvas,
        state: state,
        worldToScreen: worldToScreen,
        scheduleDraw: scheduleDraw,
        updateHoverCard: updateHoverCard,
        tlEl: tlEl,
        blEl: blEl
      });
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
    if (pregameToggleBtn) {
      pregameToggleBtn.addEventListener("click", function () {
        state.pregameCollapsed = !state.pregameCollapsed;
        updatePregameOverlay();
      });
    }
    host.querySelectorAll("button[data-zoom]").forEach(function (btn) {
      btn.addEventListener("click", function () {
        var act = btn.dataset.zoom;
        if (act === "in") {
          state.userAdjustedCamera = true;
          applyCamera(state.panX, state.panY, state.zoom * 1.35);
        } else if (act === "out") {
          state.userAdjustedCamera = true;
          applyCamera(state.panX, state.panY, state.zoom / 1.35);
        } else {
          state.userAdjustedCamera = true;
          setFollow(false);
          resetFullView();
        }
        scheduleDraw();
      });
    });

    // 画布交互：滚轮缩放、拖拽平移、单击交火区跳转
    canvas.addEventListener("wheel", function (e) {
      e.preventDefault();
      state.userAdjustedCamera = true;
      var rect = canvas.getBoundingClientRect();
      var size = Math.max(1, rect.width);
      var sx = e.clientX - rect.left;
      var sy = e.clientY - rect.top;
      var before = screenToWorld(sx, sy, size);
      var factor = e.deltaY < 0 ? 1.18 : 1 / 1.18;
      var nextZoom = clamp(state.zoom * factor, _M().MIN_ZOOM, _M().MAX_ZOOM);
      state.zoom = nextZoom;
      var after = screenToWorld(sx, sy, size);
      applyCamera(state.panX + (before[0] - after[0]), state.panY + (before[1] - after[1]), nextZoom);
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
          state.userAdjustedCamera = true;
          if (state.follow) setFollow(false);
        }
        if (!state.drag.moved) return;
        var size = Math.max(1, canvas.clientWidth);
        applyCamera(state.drag.panX - dx / (state.zoom * size), state.drag.panY - dy / (state.zoom * size), state.zoom);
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
        state.userAdjustedCamera = false;
        state.pregameCollapsed = false;
        state.lastPregameSig = "";
        state.pregameDom = null;
        state.poppedSlots = {};
        var pgMeta = getPregameMeta(replay);
        state.autoZoomedAfterLanding = !pgMeta;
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
          var specCnt = (state.spatial && state.spatial.spectateChains) ? state.spatial.spectateChains.length : 0;
          var subParts = [];
          if (segCnt > 1) subParts.push("有复活");
          if (state.spatial && state.spatial.hasVo) subParts.push("相对位置");
          subEl.textContent = subParts.join(" · ");
          if (respawnLeg) respawnLeg.hidden = segCnt <= 1;
          if (spectateLeg) spectateLeg.hidden = specCnt === 0;
          if (anchorsLeg) anchorsLeg.hidden = ancCnt === 0;
          renderSquadBadges(replay);
          loadBackdrop(replay.map_slug || null);
          if (pgMeta && state.t < (pgMeta.tLanding !== null ? pgMeta.tLanding : pgMeta.tDropship)) {
            resetFullView();
          } else if (state.mode === "full") {
            resetFullView();
          } else if (state.follow && state.spatial && state.spatial.pts && state.spatial.pts.length) {
            var fp = interpolatePose(state.spatial.pts, state.t, state.spatial.microSamples);
            if (!fp || !fp.xy) {
              for (var ip = 0; ip < state.spatial.pts.length; ip++) {
                if (state.spatial.pts[ip].xy) { fp = state.spatial.pts[ip]; break; }
              }
            }
            if (fp && fp.xy) {
              applyCamera(fp.xy[0], fp.xy[1], 2.4);
              state.autoZoomedAfterLanding = true;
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
        state.userAdjustedCamera = true;
        if (state.spatial) {
          var fz = state.spatial.fights.find(function (x) { return x.fight_id === fightId; });
          if (fz) {
            applyCamera(fz.cx, fz.cy, Math.max(state.zoom, 2.4));
          }
        }
        scheduleDraw();
      },
      focusRound: function (roundNum) {
        var nextR = (roundNum == null || state.focusRound === Number(roundNum)) ? null : Number(roundNum);
        state.focusRound = nextR;
        if (nextR != null && state.spatial) {
          state.userAdjustedCamera = true;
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
            applyCamera((minX + maxX) * 0.5, (minY + maxY) * 0.5, clamp(0.80 / span, _M().MIN_ZOOM, 4.5));
          }
          var rdFocus = null;
          if (Array.isArray(state.spatial.ringDecisions)) {
            for (var rfi = 0; rfi < state.spatial.ringDecisions.length; rfi++) {
              if (state.spatial.ringDecisions[rfi] && Number(state.spatial.ringDecisions[rfi].round) === nextR) {
                rdFocus = state.spatial.ringDecisions[rfi];
                break;
              }
            }
          }
          if (liveEl) {
            var scopeTxt = (rdFocus && rdFocus.scope === "squad_spectate") ? "（小队视角）" : "";
            liveEl.textContent = "已高亮第 " + nextR + " 圈安全区与该阶段轨迹" + scopeTxt;
          }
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
