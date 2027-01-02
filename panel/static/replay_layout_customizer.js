/* 新复盘模块专属自由排版引擎 支持长按拖拽换位 边缘缩放 持久化与一键重置 仅作用于新模块 */
(function () {
  "use strict";

  var LONG_PRESS_MS = 260;
  var MOVE_CANCEL_PX = 6;
  var GRIP_START_PX = 4;

  function clamp(v, lo, hi) {
    return Math.max(lo, Math.min(hi, v));
  }

  function loadStore(key) {
    if (!key) return {};
    try {
      var raw = localStorage.getItem(key);
      if (!raw) return {};
      var parsed = JSON.parse(raw);
      return parsed && typeof parsed === "object" ? parsed : {};
    } catch (e) {
      return {};
    }
  }

  function saveStore(key, state) {
    if (!key) return;
    try {
      var hasOrder = state.orders && Object.keys(state.orders).length > 0;
      var hasSizes = state.sizes && Object.keys(state.sizes).length > 0;
      if (!hasOrder && !hasSizes) localStorage.removeItem(key);
      else localStorage.setItem(key, JSON.stringify(state));
    } catch (e) {}
  }

  function isInteractiveTarget(el) {
    if (!el || !el.closest) return false;
    return Boolean(el.closest("button, a, input, select, textarea, label, [role='tab'], [data-rlay-no-drag]"));
  }

  /* 无障碍选项卡切换 支持左右键导航与浏览器页内查找自动展开 */
  function initTabs(root, opts) {
    if (!root) return null;
    var options = opts || {};
    var tablist = root.querySelector("[role='tablist']");
    if (!tablist) return null;
    var tabs = Array.prototype.slice.call(tablist.querySelectorAll("[role='tab']"));
    if (!tabs.length) return null;

    var panelByTab = new Map();
    tabs.forEach(function (tab) {
      var key = tab.dataset.tab;
      var panel = key ? root.querySelector("[role='tabpanel'][data-tab-panel='" + key + "']") : null;
      if (panel) panelByTab.set(tab, panel);
    });

    function selectTab(targetTab, focusIt) {
      if (!targetTab || tabs.indexOf(targetTab) === -1) return;
      tabs.forEach(function (t) {
        var on = t === targetTab;
        t.setAttribute("aria-selected", on ? "true" : "false");
        t.tabIndex = on ? 0 : -1;
        if (on) t.setAttribute("focusgroupstart", "");
        else t.removeAttribute("focusgroupstart");
        var p = panelByTab.get(t);
        if (p) {
          if (on) {
            p.removeAttribute("hidden");
            p.classList.add("is-active");
          } else {
            p.setAttribute("hidden", "until-found");
            p.classList.remove("is-active");
          }
        }
      });
      if (focusIt && typeof targetTab.focus === "function") targetTab.focus();
      if (typeof targetTab.scrollIntoView === "function") {
        try {
          targetTab.scrollIntoView({ block: "nearest", inline: "nearest" });
        } catch (e) {}
      }
      if (typeof options.onChange === "function") {
        options.onChange(targetTab.dataset.tab || "");
      }
    }

    tabs.forEach(function (tab) {
      tab.addEventListener("click", function () { selectTab(tab, false); });
      var panel = panelByTab.get(tab);
      if (panel) {
        panel.addEventListener("beforematch", function () { selectTab(tab, false); });
      }
    });

    tablist.addEventListener("keydown", function (e) {
      var idx = tabs.indexOf(document.activeElement);
      if (idx === -1) return;
      var next = -1;
      if (e.key === "ArrowRight") next = (idx + 1) % tabs.length;
      else if (e.key === "ArrowLeft") next = (idx - 1 + tabs.length) % tabs.length;
      else if (e.key === "Home") next = 0;
      else if (e.key === "End") next = tabs.length - 1;
      if (next !== -1) {
        e.preventDefault();
        selectTab(tabs[next], true);
      }
    });

    var initial = tabs.find(function (t) { return t.getAttribute("aria-selected") === "true"; }) || tabs[0];
    selectTab(initial, false);

    return {
      select: function (tabKey) {
        var found = tabs.find(function (t) { return t.dataset.tab === tabKey; });
        if (found) selectTab(found, false);
      },
      active: function () {
        var cur = tabs.find(function (t) { return t.getAttribute("aria-selected") === "true"; });
        return cur ? (cur.dataset.tab || "") : "";
      }
    };
  }

  /* 新模块长按拖拽换位与边缘缩放控制器 */
  function initCustomizer(config) {
    if (!config || !config.scopeEl) return null;
    var scopeEl = config.scopeEl;
    var storageKey = config.storageKey || "";
    var resetBtn = config.resetBtn || null;
    var groups = Array.isArray(config.groups) ? config.groups : [];
    var resizers = Array.isArray(config.resizers) ? config.resizers : [];

    var state = loadStore(storageKey);
    if (!state.orders || typeof state.orders !== "object") state.orders = {};
    if (!state.sizes || typeof state.sizes !== "object") state.sizes = {};

    var defaultOrders = {};
    groups.forEach(function (g) {
      if (!g || !g.container) return;
      var items = getGroupItems(g);
      defaultOrders[g.id] = items.map(function (el) { return el.dataset.rlayId; }).filter(Boolean);
    });

    function getGroupItems(g) {
      if (!g || !g.container) return [];
      var all = Array.prototype.slice.call(g.container.children);
      return all.filter(function (el) { return el.hasAttribute("data-rlay-id"); });
    }

    function hasCustomLayout() {
      var orderKeys = Object.keys(state.orders || {});
      for (var i = 0; i < orderKeys.length; i++) {
        var k = orderKeys[i];
        var cur = state.orders[k];
        var def = defaultOrders[k];
        if (Array.isArray(cur) && Array.isArray(def) && cur.join(",") !== def.join(",")) return true;
      }
      var sizeKeys = Object.keys(state.sizes || {});
      for (var j = 0; j < sizeKeys.length; j++) {
        if (state.sizes[sizeKeys[j]] != null) return true;
      }
      return false;
    }

    function syncResetBtn() {
      if (!resetBtn) return;
      resetBtn.hidden = !hasCustomLayout();
    }

    function persist() {
      saveStore(storageKey, state);
      syncResetBtn();
    }

    function applyGroupOrder(g, orderIds) {
      if (!g || !g.container || !Array.isArray(orderIds) || !orderIds.length) return;
      var items = getGroupItems(g);
      var byId = {};
      items.forEach(function (el) { byId[el.dataset.rlayId] = el; });
      if (g.swapClass && orderIds.length === 2 && defaultOrders[g.id] && defaultOrders[g.id].length === 2) {
        var swapped = orderIds[0] !== defaultOrders[g.id][0];
        scopeEl.classList.toggle(g.swapClass, swapped);
        if (g.container !== scopeEl) g.container.classList.toggle(g.swapClass, swapped);
      }
      if (g.preserveSplitters) {
        var splitters = Array.prototype.slice.call(g.container.children).filter(function (el) {
          return el.hasAttribute("data-rlay-splitter");
        });
        var ordered = [];
        orderIds.forEach(function (id) {
          if (byId[id]) {
            ordered.push(byId[id]);
            delete byId[id];
          }
        });
        items.forEach(function (el) {
          if (byId[el.dataset.rlayId]) ordered.push(el);
        });
        ordered.forEach(function (el, idx) {
          g.container.appendChild(el);
          if (idx === 0 && splitters[0]) g.container.appendChild(splitters[0]);
        });
        return;
      }
      orderIds.forEach(function (id) {
        if (byId[id]) g.container.appendChild(byId[id]);
      });
    }

    function recordGroupOrder(g) {
      var cur = getGroupItems(g).map(function (el) { return el.dataset.rlayId; }).filter(Boolean);
      var def = defaultOrders[g.id] || [];
      if (cur.join(",") === def.join(",")) delete state.orders[g.id];
      else state.orders[g.id] = cur;
      if (g.swapClass && def.length === 2 && cur.length === 2) {
        var swapped = cur[0] !== def[0];
        scopeEl.classList.toggle(g.swapClass, swapped);
        if (g.container !== scopeEl) g.container.classList.toggle(g.swapClass, swapped);
      }
      persist();
      if (typeof g.onReorder === "function") g.onReorder(cur);
    }

    function applySize(r, val) {
      var host = r.targetEl || scopeEl;
      if (!host || !r.targetVar) return;
      if (val == null || !Number.isFinite(Number(val))) {
        host.style.removeProperty(r.targetVar);
      } else {
        var clamped = Math.round(clamp(Number(val), r.min, r.max));
        host.style.setProperty(r.targetVar, clamped + "px");
      }
      if (typeof r.onResize === "function") r.onResize(val);
    }

    /* 应用持久化的顺序与尺寸 */
    groups.forEach(function (g) {
      if (state.orders[g.id]) applyGroupOrder(g, state.orders[g.id]);
    });
    resizers.forEach(function (r) {
      if (state.sizes[r.id] != null) applySize(r, state.sizes[r.id]);
    });
    syncResetBtn();

    /* 为每个可排序分组绑定长按拖拽 抓手直拖与键盘换位 */
    groups.forEach(function (g) {
      if (!g || !g.container) return;
      var axis = g.axis === "x" ? "x" : "y";

      function moveItemByDelta(item, delta) {
        var items = getGroupItems(g);
        var idx = items.indexOf(item);
        if (idx === -1) return;
        var nextIdx = clamp(idx + delta, 0, items.length - 1);
        if (nextIdx === idx) return;
        var ids = items.map(function (el) { return el.dataset.rlayId; });
        var moved = ids.splice(idx, 1)[0];
        ids.splice(nextIdx, 0, moved);
        applyGroupOrder(g, ids);
        recordGroupOrder(g);
        var grip = item.querySelector("[data-rlay-grip='" + g.id + "']") || item.querySelector("[data-rlay-grip]");
        if (grip && typeof grip.focus === "function") grip.focus();
      }

      var drag = null;
      var dropLine = document.createElement("div");
      dropLine.className = "rlay-drop-line is-" + axis;
      dropLine.setAttribute("aria-hidden", "true");

      function clearDropVisuals() {
        if (dropLine.parentNode) dropLine.parentNode.removeChild(dropLine);
        getGroupItems(g).forEach(function (el) {
          el.classList.remove("is-rlay-dragging", "is-rlay-drop-before", "is-rlay-drop-after");
        });
        scopeEl.classList.remove("is-rlay-reordering");
      }

      function activeAxis() {
        if (typeof g.getAxis === "function") return g.getAxis() === "x" ? "x" : "y";
        return axis;
      }

      function computeDropTarget(clientX, clientY, draggingEl) {
        var curAxis = activeAxis();
        var siblings = getGroupItems(g).filter(function (el) {
          return el !== draggingEl && !el.hidden && el.getBoundingClientRect().width > 0;
        });
        if (!siblings.length) return null;
        var best = null;
        var bestDist = Infinity;
        siblings.forEach(function (el) {
          var rect = el.getBoundingClientRect();
          var mid = curAxis === "x" ? (rect.left + rect.width * 0.5) : (rect.top + rect.height * 0.5);
          var coord = curAxis === "x" ? clientX : clientY;
          var dist = Math.abs(coord - mid);
          if (dist < bestDist) {
            bestDist = dist;
            best = { el: el, after: coord > mid };
          }
        });
        return best;
      }

      function startDrag(item, pointerId, triggerEl) {
        if (!drag) return;
        drag.active = true;
        item.classList.add("is-rlay-dragging");
        scopeEl.classList.add("is-rlay-reordering");
        try { triggerEl.setPointerCapture(pointerId); } catch (e) {}
        updateDrop(drag.lastX, drag.lastY);
      }

      function updateDrop(cx, cy) {
        if (!drag || !drag.active) return;
        var target = computeDropTarget(cx, cy, drag.item);
        drag.target = target;
        getGroupItems(g).forEach(function (el) {
          el.classList.remove("is-rlay-drop-before", "is-rlay-drop-after");
        });
        if (target && target.el) {
          target.el.classList.add(target.after ? "is-rlay-drop-after" : "is-rlay-drop-before");
        }
      }

      function finishDrag(commit) {
        if (!drag) return;
        var d = drag;
        drag = null;
        if (d.timer) {
          clearTimeout(d.timer);
          d.timer = 0;
        }
        try { d.triggerEl.releasePointerCapture(d.pointerId); } catch (e) {}
        clearDropVisuals();
        if (!d.active || !commit || !d.target || !d.target.el) return;
        var items = getGroupItems(g);
        var ids = items.map(function (el) { return el.dataset.rlayId; });
        var fromId = d.item.dataset.rlayId;
        var toId = d.target.el.dataset.rlayId;
        var fromIdx = ids.indexOf(fromId);
        if (fromIdx === -1) return;
        ids.splice(fromIdx, 1);
        var toIdx = ids.indexOf(toId);
        if (toIdx === -1) return;
        ids.splice(d.target.after ? toIdx + 1 : toIdx, 0, fromId);
        applyGroupOrder(g, ids);
        recordGroupOrder(g);
      }

      g.container.addEventListener("pointerdown", function (e) {
        if (e.button !== 0 || drag) return;
        if (typeof g.enabled === "function" && !g.enabled()) return;
        var grip = e.target.closest("[data-rlay-grip='" + g.id + "']");
        var zone = e.target.closest("[data-rlay-zone='" + g.id + "']");
        if (!grip && !zone) return;
        if (!grip && isInteractiveTarget(e.target)) return;
        var item = (grip || zone).closest("[data-rlay-id]");
        if (!item || item.parentElement !== g.container) return;
        var triggerEl = grip || zone;
        drag = {
          item: item,
          triggerEl: triggerEl,
          pointerId: e.pointerId,
          startX: e.clientX,
          startY: e.clientY,
          lastX: e.clientX,
          lastY: e.clientY,
          viaGrip: Boolean(grip),
          active: false,
          timer: 0,
          target: null
        };
        if (grip) {
          e.preventDefault();
        } else {
          drag.timer = setTimeout(function () {
            if (drag && !drag.active) startDrag(item, e.pointerId, triggerEl);
          }, LONG_PRESS_MS);
        }
      });

      window.addEventListener("pointermove", function (e) {
        if (!drag || e.pointerId !== drag.pointerId) return;
        drag.lastX = e.clientX;
        drag.lastY = e.clientY;
        var dx = e.clientX - drag.startX;
        var dy = e.clientY - drag.startY;
        var dist = Math.hypot(dx, dy);
        if (!drag.active) {
          if (drag.viaGrip) {
            if (dist >= GRIP_START_PX) startDrag(drag.item, drag.pointerId, drag.triggerEl);
          } else if (dist > MOVE_CANCEL_PX) {
            finishDrag(false);
          }
          return;
        }
        e.preventDefault();
        updateDrop(e.clientX, e.clientY);
      });

      window.addEventListener("pointerup", function (e) {
        if (!drag || e.pointerId !== drag.pointerId) return;
        finishDrag(true);
      });

      window.addEventListener("pointercancel", function (e) {
        if (!drag || e.pointerId !== drag.pointerId) return;
        finishDrag(false);
      });

      g.container.addEventListener("keydown", function (e) {
        if (!e.altKey) return;
        var grip = document.activeElement && document.activeElement.closest ? document.activeElement.closest("[data-rlay-grip='" + g.id + "']") : null;
        if (!grip) return;
        var item = grip.closest("[data-rlay-id]");
        if (!item || item.parentElement !== g.container) return;
        var curAxis = activeAxis();
        var delta = 0;
        if (curAxis === "y" && e.key === "ArrowUp") delta = -1;
        else if (curAxis === "y" && e.key === "ArrowDown") delta = 1;
        else if (curAxis === "x" && e.key === "ArrowLeft") delta = -1;
        else if (curAxis === "x" && e.key === "ArrowRight") delta = 1;
        if (delta !== 0) {
          e.preventDefault();
          moveItemByDelta(item, delta);
        }
      });
    });

    /* 为每个缩放边缘绑定拖动与双击复原 */
    resizers.forEach(function (r) {
      if (!r || !r.handle) return;
      var handle = r.handle;
      var axis = r.axis === "y" ? "y" : "x";
      var activeResize = null;
      var rafId = 0;
      var pendingVal = null;

      function currentSize() {
        if (state.sizes[r.id] != null && Number.isFinite(Number(state.sizes[r.id]))) {
          return Number(state.sizes[r.id]);
        }
        if (typeof r.measure === "function") {
          var measured = Number(r.measure());
          if (Number.isFinite(measured) && measured > 0) return measured;
        }
        return Number(r.defaultVal) || r.min;
      }

      function flushResize() {
        rafId = 0;
        if (pendingVal == null) return;
        applySize(r, pendingVal);
      }

      handle.addEventListener("pointerdown", function (e) {
        if (e.button !== 0) return;
        if (typeof r.enabled === "function" && !r.enabled()) return;
        e.preventDefault();
        var startSize = currentSize();
        var inverted = typeof r.isInverted === "function" ? Boolean(r.isInverted()) : Boolean(r.invert);
        activeResize = {
          pointerId: e.pointerId,
          startCoord: axis === "x" ? e.clientX : e.clientY,
          startSize: startSize,
          sign: inverted ? -1 : 1,
          val: startSize
        };
        handle.classList.add("is-active");
        scopeEl.classList.add("is-rlay-resizing");
        try { handle.setPointerCapture(e.pointerId); } catch (err) {}
      });

      handle.addEventListener("pointermove", function (e) {
        if (!activeResize || e.pointerId !== activeResize.pointerId) return;
        var coord = axis === "x" ? e.clientX : e.clientY;
        var delta = (coord - activeResize.startCoord) * activeResize.sign;
        var next = Math.round(clamp(activeResize.startSize + delta, r.min, r.max));
        activeResize.val = next;
        pendingVal = next;
        if (!rafId) rafId = requestAnimationFrame(flushResize);
      });

      function endResize(e) {
        if (!activeResize || e.pointerId !== activeResize.pointerId) return;
        var finalVal = activeResize.val;
        activeResize = null;
        if (rafId) {
          cancelAnimationFrame(rafId);
          rafId = 0;
        }
        applySize(r, finalVal);
        handle.classList.remove("is-active");
        scopeEl.classList.remove("is-rlay-resizing");
        try { handle.releasePointerCapture(e.pointerId); } catch (err) {}
        state.sizes[r.id] = finalVal;
        persist();
      }

      handle.addEventListener("pointerup", endResize);
      handle.addEventListener("pointercancel", endResize);

      handle.addEventListener("dblclick", function (e) {
        e.preventDefault();
        delete state.sizes[r.id];
        applySize(r, null);
        persist();
      });

      handle.addEventListener("keydown", function (e) {
        var step = e.shiftKey ? 48 : 24;
        var inverted = typeof r.isInverted === "function" ? Boolean(r.isInverted()) : Boolean(r.invert);
        var sign = inverted ? -1 : 1;
        var next = null;
        if (axis === "x" && e.key === "ArrowRight") next = currentSize() + step * sign;
        else if (axis === "x" && e.key === "ArrowLeft") next = currentSize() - step * sign;
        else if (axis === "y" && e.key === "ArrowDown") next = currentSize() + step * sign;
        else if (axis === "y" && e.key === "ArrowUp") next = currentSize() - step * sign;
        else if (e.key === "Home") {
          e.preventDefault();
          delete state.sizes[r.id];
          applySize(r, null);
          persist();
          return;
        }
        if (next != null) {
          e.preventDefault();
          var clamped = Math.round(clamp(next, r.min, r.max));
          applySize(r, clamped);
          state.sizes[r.id] = clamped;
          persist();
        }
      });
    });

    function resetAll() {
      state = { orders: {}, sizes: {} };
      groups.forEach(function (g) {
        if (defaultOrders[g.id]) applyGroupOrder(g, defaultOrders[g.id]);
        if (g.swapClass) {
          scopeEl.classList.remove(g.swapClass);
          if (g.container) g.container.classList.remove(g.swapClass);
        }
      });
      resizers.forEach(function (r) { applySize(r, null); });
      persist();
    }

    if (resetBtn) {
      resetBtn.addEventListener("click", resetAll);
    }

    return {
      reset: resetAll,
      sync: syncResetBtn
    };
  }

  var APEX_SKIP_KEY = "evo-replay-skip-apex-warn";

  function _ensureApexWarnDialog() {
    var dlg = document.getElementById("evo-replay-apex-warn-dialog");
    if (dlg) return dlg;
    dlg = document.createElement("dialog");
    dlg.id = "evo-replay-apex-warn-dialog";
    dlg.className = "rpage-apex-dialog";
    dlg.setAttribute("aria-labelledby", "evo-apex-warn-title");
    dlg.innerHTML =
      '<div class="rpage-bd-head">' +
        '<h1 id="evo-apex-warn-title">检测到 Apex 正在后台运行</h1>' +
      '</div>' +
      '<div class="rpage-bd-body">' +
        '<p class="rpage-apex-warn-msg" id="evo-apex-warn-msg"></p>' +
        '<p class="note" id="evo-apex-warn-note"></p>' +
        '<label class="rpage-apex-warn-skip"><input type="checkbox" id="evo-apex-warn-skip-cb">本次访问不再提示</label>' +
      '</div>' +
      '<form method="dialog" class="rpage-bd-foot rpage-apex-warn-foot">' +
        '<button type="submit" value="cancel" class="btn rec-watch-soft-btn">取消</button>' +
        '<button type="submit" value="eco" class="btn btn-primary" autofocus>低占用继续</button>' +
        '<button type="submit" value="turbo" class="btn rec-watch-soft-btn">高速继续</button>' +
      '</form>';
    document.body.appendChild(dlg);
    return dlg;
  }

  function confirmIfApexRunning(opts) {
    opts = opts || {};
    try {
      if (sessionStorage.getItem(APEX_SKIP_KEY) === "1") return Promise.resolve(true);
    } catch (e) {}
    var checkUrl = opts.statusUrl || "";
    if (!checkUrl) return Promise.resolve(true);
    return fetch(checkUrl, { credentials: "same-origin" })
      .then(function (r) { return r.json(); })
      .then(function (res) {
        if (!res || !res.apex_running) return true;
        var dlg = _ensureApexWarnDialog();
        var titleEl = dlg.querySelector("#evo-apex-warn-title");
        var msgEl = dlg.querySelector("#evo-apex-warn-msg");
        var noteEl = dlg.querySelector("#evo-apex-warn-note");
        var isManualTurbo = res.power_override === "turbo";
        if (titleEl) titleEl.textContent = isManualTurbo ? "检测到 Apex 正在运行（已选手动高速）" : "检测到 Apex 正在后台运行";
        if (msgEl) {
          msgEl.textContent = isManualTurbo
            ? "当前系统正在运行 Apex Legends，且你之前选择了「手动高速」解析档位。高速解析会占用更多 CPU，可能影响对局帧率。"
            : "当前系统正在运行 Apex Legends。为避免影响游戏帧率，离线分析默认以「低占用模式」运行，所需时间相对较长。";
        }
        if (noteEl) {
          noteEl.textContent = isManualTurbo
            ? "如正在对局中建议点「低占用继续」；如在挂大厅等待，可点「高速继续」保持全速解析。"
            : "如正在对局中建议低占用继续；如在挂大厅或已退出游戏，可点「高速继续」全速解析。";
        }
        var skipCb = dlg.querySelector("#evo-apex-warn-skip-cb");
        if (skipCb) skipCb.checked = false;
        dlg.returnValue = "";
        return new Promise(function (resolve) {
          function onClose() {
            dlg.removeEventListener("close", onClose);
            var choice = dlg.returnValue;
            dlg.returnValue = "";
            if (choice === "eco" || choice === "turbo" || choice === "continue") {
              if (skipCb && skipCb.checked) {
                try { sessionStorage.setItem(APEX_SKIP_KEY, "1"); } catch (e) {}
              }
              var needPost = opts.powerModeUrl && opts.token &&
                (choice === "turbo" || (choice === "eco" && isManualTurbo));
              if (!needPost) {
                resolve(true);
                return;
              }
              var form = new FormData();
              form.append("token", opts.token);
              form.append("mode", choice === "turbo" ? "turbo" : "eco");
              fetch(opts.powerModeUrl, { method: "POST", body: form, credentials: "same-origin" })
                .then(function (r) { return r.json(); })
                .then(function (pRes) {
                  if (pRes && pRes.ok && typeof opts.onPowerChange === "function") opts.onPowerChange(pRes);
                  resolve(true);
                })
                .catch(function () { resolve(true); });
            } else {
              resolve(false);
            }
          }
          dlg.addEventListener("close", onClose);
          if (typeof dlg.showModal === "function") dlg.showModal();
          else resolve(true);
        });
      })
      .catch(function () { return true; });
  }

  window.EvoReplayLayout = {
    initTabs: initTabs,
    initCustomizer: initCustomizer,
    confirmIfApexRunning: confirmIfApexRunning
  };
})();
