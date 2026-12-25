/* =====================================================================
   Agent Writer — Frontend Controller
   Handles Air Writing Canvas sync, Gesture Status, CNN Recognition,
   Text Output Export, SQLite History, and Safe Air Mouse Controls.
   ===================================================================== */

(() => {
  "use strict";

  // -------------------------------------------------------------------
  // DOM References
  // -------------------------------------------------------------------
  const $ = (id) => document.getElementById(id);

  const el = {
    sidebar: $("sidebar"),
    mobileMenuBtn: $("mobileMenuBtn"),
    navAirWrite: $("navAirWrite"),
    navAirMouse: $("navAirMouse"),
    navHistory: $("navHistory"),
    pageTitle: $("pageTitle"),
    pageSubtitle: $("pageSubtitle"),
    viewAirWrite: $("viewAirWrite"),
    viewAirMouse: $("viewAirMouse"),
    viewHistory: $("viewHistory"),

    // Header & status
    btnToggleCamera: $("btnToggleCamera"),
    camBtnText: $("camBtnText"),
    headerEmergencyStop: $("headerEmergencyStop"),
    gestureDot: $("gestureDot"),
    gestureLabel: $("gestureLabel"),
    alertBanner: $("alertBanner"),
    alertBannerText: $("alertBannerText"),
    alertBannerClose: $("alertBannerClose"),

    // Sidebar indicators
    sidebarCamStatus: $("sidebarCamStatus"),
    sidebarModelStatus: $("sidebarModelStatus"),
    sidebarHandStatus: $("sidebarHandStatus"),
    sidebarAccuracy: $("sidebarAccuracy"),
    historyCount: $("historyCount"),
    mouseNavDot: $("mouseNavDot"),

    // Camera feed (shared element moved cleanly between views)
    videoFeed: $("videoFeed"),
    writeVideoSlot: document.querySelector("#viewAirWrite .media-stage"),
    mouseVideoSlot: $("mouseVideoSlot"),
    camLiveDot: $("camLiveDot"),
    mouseCamLiveDot: $("mouseCamLiveDot"),
    fpsBadge: $("fpsBadge"),
    mouseFpsBadge: $("mouseFpsBadge"),
    chkOverlayDrawing: $("chkOverlayDrawing"),
    fistHoldBadge: $("fistHoldBadge"),
    fistProgressBar: $("fistProgressBar"),

    // Canvas & toolbar
    canvas: $("writingCanvas"),
    canvasHint: $("canvasHint"),
    colorPalette: $("colorPalette"),
    brushSize: $("brushSize"),
    brushSizeValue: $("brushSizeValue"),
    btnEraser: $("btnEraser"),
    btnUndo: $("btnUndo"),
    btnClearCanvas: $("btnClearCanvas"),
    btnSavePng: $("btnSavePng"),
    charFilter: $("charFilter"),
    btnRecognize: $("btnRecognize"),
    recognizeBtnText: $("recognizeBtnText"),

    // Recognition panel
    predBackendTag: $("predBackendTag"),
    predChar: $("predChar"),
    predConfidence: $("predConfidence"),
    confBarFill: $("confBarFill"),
    cnnPreviewImg: $("cnnPreviewImg"),
    cnnPreviewPlaceholder: $("cnnPreviewPlaceholder"),
    candidateChips: $("candidateChips"),
    manualCorrectInput: $("manualCorrectInput"),
    btnApplyCorrection: $("btnApplyCorrection"),
    btnAutoPredictToggle: $("btnAutoPredictToggle"),
    btnAutoClearToggle: $("btnAutoClearToggle"),

    // Text output panel
    recognizedText: $("recognizedText"),
    charCountLabel: $("charCountLabel"),
    btnAddSpace: $("btnAddSpace"),
    btnBackspace: $("btnBackspace"),
    btnCopyText: $("btnCopyText"),
    btnSaveHistory: $("btnSaveHistory"),
    btnDownloadTxt: $("btnDownloadTxt"),
    btnClearText: $("btnClearText"),

    // Air Mouse panel
    mouseStatePill: $("mouseStatePill"),
    screenResBadge: $("screenResBadge"),
    btnToggleMouse: $("btnToggleMouse"),
    mouseBtnText: $("mouseBtnText"),
    btnEmergencyStop: $("btnEmergencyStop"),
    virtualCursor: $("virtualCursor"),
    cursorRipple: $("cursorRipple"),
    virtualCoords: $("virtualCoords"),
    mouseGestureVal: $("mouseGestureVal"),
    mouseActionVal: $("mouseActionVal"),
    mouseClickCount: $("mouseClickCount"),
    mouseSensitivity: $("mouseSensitivity"),
    mouseSensitivityVal: $("mouseSensitivityVal"),
    mouseSmoothing: $("mouseSmoothing"),
    mouseSmoothingVal: $("mouseSmoothingVal"),

    // History view
    historyList: $("historyList"),
    btnRefreshHistory: $("btnRefreshHistory"),
    statsPredBadge: $("statsPredBadge"),
    statsConfBadge: $("statsConfBadge"),

    // Guide modal
    btnOpenGuide: $("btnOpenGuide"),
    guideModal: $("guideModal"),
    btnCloseGuide: $("btnCloseGuide"),
    btnGuideGotIt: $("btnGuideGotIt"),
    toastContainer: $("toastContainer"),
  };

  const ctx = el.canvas.getContext("2d");

  // -------------------------------------------------------------------
  // App State
  // -------------------------------------------------------------------
  const state = {
    currentView: "air_write",
    cameraRunning: false,
    modelReady: false,
    mouseEnabled: false,
    autoPredict: true,
    autoClear: true,
    isRecognizing: false,
    pendingStrokeUpload: null,
    lastAutoPredictSeq: null,
    canvasVersion: -1,
    brushColor: document.querySelector(".color-swatch.active")?.dataset.color || "#2563eb",
    brushThickness: Number(el.brushSize.value) || 10,
    eraser: false,
    isDrawingMouse: false,
    activeUiPoints: [],
    lastLogId: null,
    lastPredictedChar: null,
    lastAppendedCharCount: 0,
    lastClickCount: 0,
    lastActionTime: 0,
    lastAlertDismissed: "",
  };

  // -------------------------------------------------------------------
  // Utility Helpers
  // -------------------------------------------------------------------
  function showToast(message, type = "info") {
    const node = document.createElement("div");
    node.className = `toast ${type}`;
    node.textContent = message;
    el.toastContainer.appendChild(node);
    setTimeout(() => {
      node.style.opacity = "0";
      node.style.transform = "translateY(8px)";
      node.style.transition = "all 0.22s ease";
      setTimeout(() => node.remove(), 240);
    }, 3000);
  }

  function showBanner(msg) {
    if (!msg || msg === state.lastAlertDismissed) return;
    el.alertBannerText.textContent = msg;
    el.alertBanner.classList.remove("hidden");
  }

  function hideBanner() {
    state.lastAlertDismissed = el.alertBannerText.textContent;
    el.alertBanner.classList.add("hidden");
  }

  async function api(url, options = {}) {
    const opts = {
      headers: { "Content-Type": "application/json" },
      ...options,
    };
    const res = await fetch(url, opts);
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      throw new Error(data.error || `Request failed (${res.status})`);
    }
    return data;
  }

  function updateCharCount() {
    const len = el.recognizedText.value.length;
    el.charCountLabel.textContent = `${len} char${len === 1 ? "" : "s"}`;
  }

  function formatGestureLabel(raw, mode) {
    const labels = {
      none: "No Hand",
      draw: mode === "air_mouse" ? "Cursor Move" : "Drawing",
      erase: mode === "air_mouse" ? "Right Click" : "Erasing",
      pause: "Paused",
      fist: mode === "air_mouse" ? "Fist Toggle" : "Hold to Clear",
      pinch: "Pinch / Click",
      unknown: "Detecting",
    };
    return labels[raw] || "Idle";
  }

  function formatActionLabel(raw) {
    const map = {
      idle: "Idle",
      enabled: "Enabled",
      disabled: "Disabled",
      emergency_stop: "Emergency Stop",
      failsafe_stop: "Corner Failsafe",
      paused: "Paused",
      resumed: "Resumed",
      palm_pause: "Palm Pause",
      move: "Moving Cursor",
      pinch_start: "Pinching",
      left_click: "Left Click!",
      right_click: "Right Click!",
      drag_start: "Dragging",
      drag_end: "Drop",
    };
    return map[raw] || raw;
  }

  // -------------------------------------------------------------------
  // Navigation & Mode Switching
  // -------------------------------------------------------------------
  async function switchView(view) {
    state.currentView = view;
    el.sidebar.classList.remove("open");

    [el.navAirWrite, el.navAirMouse, el.navHistory].forEach((b) =>
      b.classList.remove("active")
    );
    [el.viewAirWrite, el.viewAirMouse, el.viewHistory].forEach((v) =>
      v.classList.remove("active")
    );

    if (view === "air_write") {
      el.navAirWrite.classList.add("active");
      el.viewAirWrite.classList.add("active");
      el.pageTitle.textContent = "Agent Writer";
      el.pageSubtitle.textContent = "";
      el.writeVideoSlot.prepend(el.videoFeed);
      if (state.cameraRunning) el.videoFeed.src = `/video_feed?t=${Date.now()}`;
      await api("/api/mode", {
        method: "POST",
        body: JSON.stringify({ mode: "air_write" }),
      }).catch(() => {});
    } else if (view === "air_mouse") {
      el.navAirMouse.classList.add("active");
      el.viewAirMouse.classList.add("active");
      el.pageTitle.textContent = "Agent Writer — Air Mouse";
      el.pageSubtitle.textContent = "";
      el.mouseVideoSlot.appendChild(el.videoFeed);
      if (state.cameraRunning) el.videoFeed.src = `/video_feed?t=${Date.now()}`;
      await api("/api/mode", {
        method: "POST",
        body: JSON.stringify({ mode: "air_mouse" }),
      }).catch(() => {});
    } else {
      el.navHistory.classList.add("active");
      el.viewHistory.classList.add("active");
      el.pageTitle.textContent = "Agent Writer — History";
      el.pageSubtitle.textContent = "";
      loadHistory();
    }
  }

  // -------------------------------------------------------------------
  // Canvas Rendering & Local Drawing
  // -------------------------------------------------------------------
  function renderStrokes(strokes) {
    ctx.clearRect(0, 0, el.canvas.width, el.canvas.height);
    let hasInk = false;
    ctx.lineCap = "round";
    ctx.lineJoin = "round";

    for (const stroke of strokes) {
      const pts = stroke.points;
      if (!pts || pts.length === 0) continue;
      ctx.save();
      if (stroke.is_eraser) {
        ctx.globalCompositeOperation = "destination-out";
        ctx.strokeStyle = "rgba(0,0,0,1)";
        ctx.fillStyle = "rgba(0,0,0,1)";
      } else {
        hasInk = true;
        ctx.globalCompositeOperation = "source-over";
        ctx.strokeStyle = stroke.color;
        ctx.fillStyle = stroke.color;
      }
      ctx.lineWidth = stroke.thickness;
      if (pts.length === 1) {
        ctx.beginPath();
        ctx.arc(pts[0][0], pts[0][1], stroke.thickness / 2, 0, Math.PI * 2);
        ctx.fill();
      } else {
        ctx.beginPath();
        ctx.moveTo(pts[0][0], pts[0][1]);
        for (let i = 1; i < pts.length; i++) {
          ctx.lineTo(pts[i][0], pts[i][1]);
        }
        ctx.stroke();
      }
      ctx.restore();
    }
    el.canvasHint.style.opacity = hasInk ? "0" : "1";
  }

  function getCanvasCoords(evt) {
    const rect = el.canvas.getBoundingClientRect();
    const clientX = evt.touches ? evt.touches[0].clientX : evt.clientX;
    const clientY = evt.touches ? evt.touches[0].clientY : evt.clientY;
    return {
      x: ((clientX - rect.left) / rect.width) * el.canvas.width,
      y: ((clientY - rect.top) / rect.height) * el.canvas.height,
    };
  }

  function startPointerStroke(evt) {
    if (evt.button !== undefined && evt.button !== 0) return;
    evt.preventDefault();
    const pt = getCanvasCoords(evt);
    state.isDrawingMouse = true;
    state.activeUiPoints = [pt];
    el.canvasHint.style.opacity = "0";

    ctx.save();
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    if (state.eraser) {
      ctx.globalCompositeOperation = "destination-out";
      ctx.fillStyle = "rgba(0,0,0,1)";
      ctx.beginPath();
      ctx.arc(pt.x, pt.y, (state.brushThickness * 3) / 2, 0, Math.PI * 2);
      ctx.fill();
    } else {
      ctx.globalCompositeOperation = "source-over";
      ctx.fillStyle = state.brushColor;
      ctx.beginPath();
      ctx.arc(pt.x, pt.y, state.brushThickness / 2, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.restore();
  }

  function movePointerStroke(evt) {
    if (!state.isDrawingMouse) return;
    evt.preventDefault();
    const pt = getCanvasCoords(evt);
    const prev = state.activeUiPoints[state.activeUiPoints.length - 1];
    state.activeUiPoints.push(pt);

    ctx.save();
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    if (state.eraser) {
      ctx.globalCompositeOperation = "destination-out";
      ctx.strokeStyle = "rgba(0,0,0,1)";
      ctx.lineWidth = state.brushThickness * 3;
    } else {
      ctx.globalCompositeOperation = "source-over";
      ctx.strokeStyle = state.brushColor;
      ctx.lineWidth = state.brushThickness;
    }
    ctx.beginPath();
    ctx.moveTo(prev.x, prev.y);
    ctx.lineTo(pt.x, pt.y);
    ctx.stroke();
    ctx.restore();
  }

  async function endPointerStroke() {
    if (!state.isDrawingMouse) return;
    state.isDrawingMouse = false;
    const pts = state.activeUiPoints;
    state.activeUiPoints = [];
    if (!pts.length) return;
    const upload = api("/api/canvas/stroke", {
      method: "POST",
      body: JSON.stringify({
        points: pts,
        color: state.brushColor,
        thickness: state.brushThickness,
        is_eraser: state.eraser,
      }),
    })
      .then((data) => {
        state.canvasVersion = data.version;
      })
      .catch((err) => {
        showToast(err.message, "error");
      })
      .finally(() => {
        if (state.pendingStrokeUpload === upload) {
          state.pendingStrokeUpload = null;
        }
      });
    state.pendingStrokeUpload = upload;
    await upload;
  }

  async function syncCanvasFromBackend() {
    if (state.isDrawingMouse || state.currentView !== "air_write") return;
    try {
      const data = await api(`/api/canvas/strokes?since=${state.canvasVersion}`);
      if (!data.unchanged) {
        state.canvasVersion = data.version;
        renderStrokes(data.strokes || []);
      }
    } catch {
      // Quietly retry next poll
    }
  }

  // -------------------------------------------------------------------
  // Camera Controls
  // -------------------------------------------------------------------
  async function toggleCamera() {
    el.btnToggleCamera.disabled = true;
    try {
      if (state.cameraRunning) {
        const data = await api("/api/camera/stop", { method: "POST" });
        state.cameraRunning = data.camera.running;
        showToast("Camera stopped", "info");
      } else {
        el.camBtnText.textContent = "Starting…";
        const data = await api("/api/camera/start", { method: "POST" });
        state.cameraRunning = data.camera.running;
        if (data.camera.error) {
          showBanner(data.camera.error);
          showToast(data.camera.error, "error");
        } else {
          // Force MJPEG image reconnect
          el.videoFeed.src = `/video_feed?t=${Date.now()}`;
          showToast("Webcam connected — raise your index finger!", "success");
        }
      }
    } catch (err) {
      showToast(err.message, "error");
    } finally {
      el.btnToggleCamera.disabled = false;
      el.camBtnText.textContent = state.cameraRunning ? "Stop Camera" : "Start Camera";
    }
  }

  // -------------------------------------------------------------------
  // Character Recognition
  // -------------------------------------------------------------------
  async function recognizeCharacter(isAuto = false) {
    if (state.isRecognizing) return;
    state.isRecognizing = true;
    el.btnRecognize.disabled = true;
    el.recognizeBtnText.textContent = "Analyzing…";
    try {
      // Wait for any in-flight mouse/touch stroke upload so backend mask is current
      if (state.pendingStrokeUpload) {
        await state.pendingStrokeUpload;
      }

      // Prefer backend's lossless white-on-black ink mask for maximum accuracy
      let data;
      try {
        data = await api("/api/recognize", {
          method: "POST",
          body: JSON.stringify({
            filter: el.charFilter.value,
          }),
        });
      } catch (primaryErr) {
        // Fallback: if backend reported empty canvas during manual draw, send frontend RGBA PNG
        if (!isAuto && /empty/i.test(primaryErr.message)) {
          const imageDataUrl = el.canvas.toDataURL("image/png");
          data = await api("/api/recognize", {
            method: "POST",
            body: JSON.stringify({
              image: imageDataUrl,
              filter: el.charFilter.value,
            }),
          });
        } else {
          throw primaryErr;
        }
      }

      state.lastLogId = data.log_id;
      state.lastPredictedChar = data.char;

      const pct = Math.round(data.confidence * 100);
      el.predChar.textContent = data.char;
      el.predConfidence.textContent = `${pct}% confidence`;
      el.confBarFill.style.width = `${pct}%`;
      el.predBackendTag.textContent = data.backend === "onnxruntime" ? "ONNX Runtime" : "PyTorch";

      if (data.preview_image) {
        el.cnnPreviewImg.src = data.preview_image;
        el.cnnPreviewImg.classList.remove("hidden");
        el.cnnPreviewPlaceholder.classList.add("hidden");
      }

      // Render top-K candidate chips for 1-click correction
      el.candidateChips.innerHTML = "";
      (data.top_predictions || []).forEach((item) => {
        const chip = document.createElement("button");
        chip.className = "cand-chip";
        chip.innerHTML = `<strong>${item.char}</strong><span class="pct">${Math.round(
          item.confidence * 100
        )}%</span>`;
        chip.title = `Replace last character with ${item.char}`;
        chip.addEventListener("click", () => applyCorrection(item.char));
        el.candidateChips.appendChild(chip);
      });

      // Append predicted character to editable text box
      el.recognizedText.value += data.char;
      state.lastAppendedCharCount = 1;
      updateCharCount();
      showToast(
        `${isAuto ? "Auto-recognized" : "Recognized"} "${data.char}" (${pct}%)`,
        "success"
      );

      if (state.autoClear) {
        await clearCanvas(true);
      }
    } catch (err) {
      if (!isAuto) {
        showToast(err.message, "error");
      }
    } finally {
      state.isRecognizing = false;
      el.btnRecognize.disabled = false;
      el.recognizeBtnText.textContent = "Predict";
    }
  }

  async function applyCorrection(charInput) {
    // Preserve exact case (A-Z, a-z, or 0-9)
    const ch = String(charInput || "").trim();
    if (!ch || !/^[A-Za-z0-9]$/.test(ch)) {
      showToast("Enter a single letter (A–Z / a–z) or digit (0–9).", "error");
      return;
    }

    // Replace the most recently appended character in output
    const current = el.recognizedText.value;
    if (state.lastAppendedCharCount > 0 && current.length >= 1) {
      el.recognizedText.value = current.slice(0, -1) + ch;
    } else {
      el.recognizedText.value = current + ch;
    }
    el.predChar.textContent = ch;
    el.predConfidence.textContent = "User corrected";
    el.manualCorrectInput.value = "";
    updateCharCount();

    if (state.lastLogId !== null) {
      await api("/api/recognize/correct", {
        method: "POST",
        body: JSON.stringify({ log_id: state.lastLogId, corrected_char: ch }),
      }).catch(() => {});
    }
    showToast(`Corrected to "${ch}"`, "info");
  }

  // -------------------------------------------------------------------
  // Drawing Toolbar Actions
  // -------------------------------------------------------------------
  async function clearCanvas(silent = false) {
    const data = await api("/api/canvas/clear", { method: "POST" });
    state.canvasVersion = data.canvas.version;
    ctx.clearRect(0, 0, el.canvas.width, el.canvas.height);
    el.canvasHint.style.opacity = "1";
    if (!silent) showToast("Canvas cleared", "info");
  }

  async function undoStroke() {
    const data = await api("/api/canvas/undo", { method: "POST" });
    state.canvasVersion = -1; // Force redraw
    await syncCanvasFromBackend();
    if (data.undone) showToast("Undid last stroke", "info");
  }

  async function saveAndDownloadPng() {
    try {
      const saved = await api("/api/canvas/save_png", { method: "POST" });
      showToast(`Saved ${saved.filename}`, "success");
      const link = document.createElement("a");
      link.href = "/api/canvas/download_png";
      link.download = saved.filename;
      document.body.appendChild(link);
      link.click();
      link.remove();
    } catch (err) {
      showToast(err.message, "error");
    }
  }

  // -------------------------------------------------------------------
  // Text Output Actions
  // -------------------------------------------------------------------
  async function copyText() {
    const text = el.recognizedText.value;
    if (!text) return showToast("Nothing to copy yet.", "info");
    try {
      await navigator.clipboard.writeText(text);
      showToast("Copied to clipboard!", "success");
    } catch {
      el.recognizedText.select();
      document.execCommand("copy");
      showToast("Copied to clipboard!", "success");
    }
  }

  async function downloadTxt() {
    const text = el.recognizedText.value;
    if (!text.trim()) return showToast("No text to export.", "info");
    try {
      const res = await fetch("/api/text/download", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text }),
      });
      if (!res.ok) throw new Error("Failed to export TXT");
      const blob = await res.blob();
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `agent_writer_text_${Date.now()}.txt`;
      a.click();
      URL.revokeObjectURL(url);
      showToast("Downloaded TXT file", "success");
    } catch (err) {
      showToast(err.message, "error");
    }
  }

  async function saveSessionToHistory() {
    const text = el.recognizedText.value.trim();
    if (!text) return showToast("Nothing to save yet.", "info");
    try {
      const data = await api("/api/history", {
        method: "POST",
        body: JSON.stringify({ text, mode: "air_write" }),
      });
      el.historyCount.textContent = data.stats.saved_sessions;
      showToast("Saved to writing history!", "success");
    } catch (err) {
      showToast(err.message, "error");
    }
  }

  async function loadHistory() {
    try {
      const data = await api("/api/history?limit=40");
      el.historyCount.textContent = data.stats.saved_sessions;
      el.statsPredBadge.textContent = `${data.stats.total_predictions} predictions`;
      el.statsConfBadge.textContent = `${Math.round(data.stats.avg_confidence * 100)}% avg conf`;

      const sessions = data.sessions || [];
      if (!sessions.length) {
        el.historyList.innerHTML = `
          <div class="empty-state">
            <p>No saved sessions yet.</p>
          </div>`;
        return;
      }

      el.historyList.innerHTML = "";
      sessions.forEach((s) => {
        const item = document.createElement("div");
        item.className = "history-item";
        const dateStr = new Date(s.created_at).toLocaleString();
        item.innerHTML = `
          <div class="history-content">
            <div class="history-text"></div>
            <div class="history-meta">${dateStr} · ${s.char_count} chars</div>
          </div>
          <div class="panel-actions">
            <button class="btn btn-outline btn-sm btn-load" type="button">Load</button>
            <button class="btn btn-outline-danger btn-sm btn-del" type="button">Delete</button>
          </div>`;
        item.querySelector(".history-text").textContent = s.text_content;
        item.querySelector(".btn-load").addEventListener("click", () => {
          el.recognizedText.value = s.text_content;
          updateCharCount();
          switchView("air_write");
          showToast("Loaded session into editor", "info");
        });
        item.querySelector(".btn-del").addEventListener("click", async () => {
          await api(`/api/history/${s.id}`, { method: "DELETE" });
          loadHistory();
          showToast("Session deleted", "info");
        });
        el.historyList.appendChild(item);
      });
    } catch (err) {
      showToast(err.message, "error");
    }
  }

  // -------------------------------------------------------------------
  // Air Mouse Controls
  // -------------------------------------------------------------------
  async function toggleAirMouse() {
    try {
      const target = !state.mouseEnabled;
      if (target && !state.cameraRunning) {
        showToast("Starting camera for Air Mouse…", "info");
        await toggleCamera();
      }
      const data = await api("/api/mouse/toggle", {
        method: "POST",
        body: JSON.stringify({ enabled: target }),
      });
      state.mouseEnabled = data.air_mouse.enabled;
      updateMouseUI(data.air_mouse, data.camera.gesture);
      showToast(
        state.mouseEnabled
          ? "Air Mouse ENABLED — raise index finger to move cursor"
          : "Air Mouse disabled",
        state.mouseEnabled ? "success" : "info"
      );
    } catch (err) {
      showToast(err.message, "error");
    }
  }

  async function emergencyStopMouse() {
    try {
      const data = await api("/api/mouse/emergency_stop", { method: "POST" });
      state.mouseEnabled = false;
      updateMouseUI(data.air_mouse, "none");
      showToast("Air Mouse Emergency Stopped!", "error");
    } catch (err) {
      showToast(err.message, "error");
    }
  }

  async function pushMouseSettings() {
    const sensitivity = Number(el.mouseSensitivity.value);
    const smoothing = Number(el.mouseSmoothing.value);
    el.mouseSensitivityVal.textContent = `${sensitivity.toFixed(2)}×`;
    el.mouseSmoothingVal.textContent = smoothing.toFixed(2);
    await api("/api/mouse/settings", {
      method: "POST",
      body: JSON.stringify({ sensitivity, smoothing }),
    }).catch(() => {});
  }

  function updateMouseUI(ms, gesture) {
    state.mouseEnabled = ms.enabled;
    el.screenResBadge.textContent = `${ms.screen_width}×${ms.screen_height}`;
    el.mouseClickCount.textContent = ms.click_count;
    el.mouseActionVal.textContent = formatActionLabel(ms.last_action);
    el.mouseGestureVal.textContent = formatGestureLabel(gesture, "air_mouse");

    el.virtualCursor.style.left = `${(ms.cursor_norm_x * 100).toFixed(1)}%`;
    el.virtualCursor.style.top = `${(ms.cursor_norm_y * 100).toFixed(1)}%`;
    el.virtualCoords.textContent = `X: ${ms.cursor_x}  Y: ${ms.cursor_y}`;

    // Trigger click ripple animation on new click event
    if (ms.click_count > state.lastClickCount || ms.last_action_time !== state.lastActionTime) {
      if (["left_click", "right_click", "drag_start"].includes(ms.last_action)) {
        el.cursorRipple.classList.remove("pop");
        void el.cursorRipple.offsetWidth;
        el.cursorRipple.classList.add("pop");
      }
      state.lastClickCount = ms.click_count;
      state.lastActionTime = ms.last_action_time;
    }

    if (ms.enabled && !ms.paused) {
      el.mouseStatePill.textContent = "ACTIVE";
      el.mouseStatePill.className = "status-pill pill-on";
      el.mouseBtnText.textContent = "Disable Air Mouse";
      el.mouseNavDot.classList.add("live");
      el.headerEmergencyStop.classList.remove("hidden");
    } else if (ms.enabled && ms.paused) {
      el.mouseStatePill.textContent = "PAUSED";
      el.mouseStatePill.className = "status-pill pill-warn";
      el.mouseBtnText.textContent = "Disable Air Mouse";
      el.mouseNavDot.classList.add("live");
      el.headerEmergencyStop.classList.remove("hidden");
    } else {
      el.mouseStatePill.textContent = "DISABLED";
      el.mouseStatePill.className = "status-pill pill-off";
      el.mouseBtnText.textContent = "Enable Air Mouse";
      el.mouseNavDot.classList.remove("live");
      el.headerEmergencyStop.classList.add("hidden");
    }
  }

  // -------------------------------------------------------------------
  // Periodic Live Status Polling
  // -------------------------------------------------------------------
  async function pollStatus() {
    try {
      const data = await api("/api/status");
      const cam = data.camera;
      const model = data.model;
      const ms = data.air_mouse;

      // Camera indicators
      state.cameraRunning = cam.running;
      el.camBtnText.textContent = cam.running ? "Stop Camera" : "Start Camera";
      el.sidebarCamStatus.textContent = cam.running ? "Live" : "Off";
      el.sidebarCamStatus.className = `status-pill ${cam.running ? "pill-on" : "pill-off"}`;
      el.camLiveDot.classList.toggle("online", cam.running);
      el.mouseCamLiveDot.classList.toggle("online", cam.running);
      el.fpsBadge.textContent = `${cam.fps.toFixed(0)} FPS`;
      el.mouseFpsBadge.textContent = `${cam.fps.toFixed(0)} FPS`;

      // Hand tracking indicator
      el.sidebarHandStatus.textContent = cam.hand_detected ? "Tracking" : cam.running ? "Searching" : "Idle";
      el.sidebarHandStatus.className = `status-pill ${cam.hand_detected ? "pill-on" : cam.running ? "pill-warn" : "pill-off"}`;

      // Live gesture badge
      el.gestureLabel.textContent = formatGestureLabel(cam.gesture, cam.mode);
      el.gestureDot.className = `gesture-dot ${cam.gesture}`;

      // Fist hold progress bar
      if (cam.mode === "air_write" && cam.fist_hold_progress > 0.02) {
        el.fistHoldBadge.classList.remove("hidden");
        el.fistProgressBar.style.width = `${Math.round(cam.fist_hold_progress * 100)}%`;
      } else {
        el.fistHoldBadge.classList.add("hidden");
        el.fistProgressBar.style.width = "0%";
      }

      // Model status
      state.modelReady = model.ready;
      if (model.ready) {
        el.sidebarModelStatus.textContent = "Ready";
        el.sidebarModelStatus.className = "status-pill pill-on";
        if (model.test_accuracy) {
          el.sidebarAccuracy.textContent = `${(model.test_accuracy * 100).toFixed(1)}% EMNIST`;
        }
      } else {
        el.sidebarModelStatus.textContent = "Missing";
        el.sidebarModelStatus.className = "status-pill pill-err";
        el.predBackendTag.textContent = "Not Trained";
        showBanner("Trained EMNIST CNN model not found. Run: python -m recognition.train");
      }

      if (cam.error) showBanner(cam.error);
      if (!cam.mediapipe_available && cam.mediapipe_error) showBanner(cam.mediapipe_error);

      el.historyCount.textContent = data.stats.saved_sessions;
      updateMouseUI(ms, cam.gesture);

      // Hands-free Auto-Predict when user finishes air-writing and pauses
      if (state.lastAutoPredictSeq === null) {
        state.lastAutoPredictSeq = cam.auto_predict_seq || 0;
      } else if (
        typeof cam.auto_predict_seq === "number" &&
        cam.auto_predict_seq > state.lastAutoPredictSeq
      ) {
        state.lastAutoPredictSeq = cam.auto_predict_seq;
        if (
          state.autoPredict &&
          state.modelReady &&
          state.currentView === "air_write" &&
          !state.isRecognizing
        ) {
          recognizeCharacter(true);
        }
      }
    } catch {
      // Server temporarily unreachable
    }
  }

  // -------------------------------------------------------------------
  // Event Binding
  // -------------------------------------------------------------------
  el.mobileMenuBtn.addEventListener("click", () => el.sidebar.classList.toggle("open"));
  el.navAirWrite.addEventListener("click", () => switchView("air_write"));
  el.navAirMouse.addEventListener("click", () => switchView("air_mouse"));
  el.navHistory.addEventListener("click", () => switchView("history"));
  el.alertBannerClose.addEventListener("click", hideBanner);

  el.btnToggleCamera.addEventListener("click", toggleCamera);
  el.chkOverlayDrawing.addEventListener("change", () => {
    api("/api/camera/overlay", {
      method: "POST",
      body: JSON.stringify({ enabled: el.chkOverlayDrawing.checked }),
    }).catch(() => {});
  });

  // Canvas pointer events (mouse + touch)
  el.canvas.addEventListener("mousedown", startPointerStroke);
  el.canvas.addEventListener("mousemove", movePointerStroke);
  window.addEventListener("mouseup", endPointerStroke);
  el.canvas.addEventListener("touchstart", startPointerStroke, { passive: false });
  el.canvas.addEventListener("touchmove", movePointerStroke, { passive: false });
  window.addEventListener("touchend", endPointerStroke);

  // Palette swatches
  el.colorPalette.addEventListener("click", async (evt) => {
    const btn = evt.target.closest(".color-swatch");
    if (!btn) return;
    document.querySelectorAll(".color-swatch").forEach((s) => s.classList.remove("active"));
    btn.classList.add("active");
    state.brushColor = btn.dataset.color;
    state.eraser = false;
    el.btnEraser.classList.remove("active");
    await api("/api/canvas/settings", {
      method: "POST",
      body: JSON.stringify({ color: state.brushColor, eraser: false }),
    }).catch(() => {});
  });

  // Brush size
  el.brushSize.addEventListener("input", () => {
    state.brushThickness = Number(el.brushSize.value);
    el.brushSizeValue.textContent = state.brushThickness;
  });
  el.brushSize.addEventListener("change", () => {
    api("/api/canvas/settings", {
      method: "POST",
      body: JSON.stringify({ thickness: state.brushThickness }),
    }).catch(() => {});
  });

  // Eraser / Undo / Clear / PNG
  el.btnEraser.addEventListener("click", async () => {
    state.eraser = !state.eraser;
    el.btnEraser.classList.toggle("active", state.eraser);
    await api("/api/canvas/settings", {
      method: "POST",
      body: JSON.stringify({ eraser: state.eraser }),
    }).catch(() => {});
    showToast(state.eraser ? "Eraser ON" : "Brush ON", "info");
  });
  el.btnUndo.addEventListener("click", undoStroke);
  el.btnClearCanvas.addEventListener("click", () => clearCanvas(false));
  el.btnSavePng.addEventListener("click", saveAndDownloadPng);
  el.btnRecognize.addEventListener("click", () => recognizeCharacter(false));

  // Correction, Auto-Predict & Auto-clear
  el.btnApplyCorrection.addEventListener("click", () => applyCorrection(el.manualCorrectInput.value));
  el.manualCorrectInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter") applyCorrection(el.manualCorrectInput.value);
  });
  if (el.btnAutoPredictToggle) {
    el.btnAutoPredictToggle.addEventListener("click", () => {
      state.autoPredict = !state.autoPredict;
      el.btnAutoPredictToggle.textContent = `Auto-Predict: ${state.autoPredict ? "ON" : "OFF"}`;
      el.btnAutoPredictToggle.dataset.enabled = String(state.autoPredict);
      showToast(
        state.autoPredict
          ? "Auto-Predict ON — pause after writing to recognize"
          : "Auto-Predict OFF — press Enter or Recognize",
        "info"
      );
    });
  }
  el.btnAutoClearToggle.addEventListener("click", () => {
    state.autoClear = !state.autoClear;
    el.btnAutoClearToggle.textContent = `Auto-Clear: ${state.autoClear ? "ON" : "OFF"}`;
    el.btnAutoClearToggle.dataset.enabled = String(state.autoClear);
  });

  // Text output controls
  el.recognizedText.addEventListener("input", () => {
    state.lastAppendedCharCount = 0;
    updateCharCount();
  });
  el.btnAddSpace.addEventListener("click", () => {
    el.recognizedText.value += " ";
    state.lastAppendedCharCount = 0;
    updateCharCount();
  });
  el.btnBackspace.addEventListener("click", () => {
    el.recognizedText.value = el.recognizedText.value.slice(0, -1);
    updateCharCount();
  });
  el.btnCopyText.addEventListener("click", copyText);
  el.btnDownloadTxt.addEventListener("click", downloadTxt);
  el.btnSaveHistory.addEventListener("click", saveSessionToHistory);
  el.btnClearText.addEventListener("click", () => {
    el.recognizedText.value = "";
    state.lastAppendedCharCount = 0;
    updateCharCount();
    showToast("Output text cleared", "info");
  });

  // Air Mouse controls
  el.btnToggleMouse.addEventListener("click", toggleAirMouse);
  el.btnEmergencyStop.addEventListener("click", emergencyStopMouse);
  el.headerEmergencyStop.addEventListener("click", emergencyStopMouse);
  el.mouseSensitivity.addEventListener("input", pushMouseSettings);
  el.mouseSmoothing.addEventListener("input", pushMouseSettings);

  // History
  el.btnRefreshHistory.addEventListener("click", loadHistory);

  // First-time guide modal
  const openGuide = () => el.guideModal.classList.remove("hidden");
  const closeGuide = () => {
    el.guideModal.classList.add("hidden");
    try { localStorage.setItem("airwrite_seen_guide", "1"); } catch {}
  };
  el.btnOpenGuide.addEventListener("click", openGuide);
  el.btnCloseGuide.addEventListener("click", closeGuide);
  el.btnGuideGotIt.addEventListener("click", closeGuide);

  // Keyboard shortcuts
  window.addEventListener("keydown", (evt) => {
    if (evt.key === "Escape") {
      if (!el.guideModal.classList.contains("hidden")) {
        closeGuide();
      } else if (state.mouseEnabled) {
        emergencyStopMouse();
      }
      return;
    }
    const tag = document.activeElement?.tagName;
    if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;

    if (state.currentView === "air_write") {
      if (evt.key === "Enter") {
        evt.preventDefault();
        recognizeCharacter(false);
      } else if (evt.key.toLowerCase() === "e") {
        el.btnEraser.click();
      } else if (evt.key.toLowerCase() === "c" && !evt.ctrlKey && !evt.metaKey) {
        clearCanvas(false);
      } else if ((evt.ctrlKey || evt.metaKey) && evt.key.toLowerCase() === "z") {
        evt.preventDefault();
        undoStroke();
      }
    }
  });

  // -------------------------------------------------------------------
  // Init
  // -------------------------------------------------------------------
  updateCharCount();
  pollStatus();
  setInterval(pollStatus, 320);
  setInterval(syncCanvasFromBackend, 90);

  try {
    if (!localStorage.getItem("airwrite_seen_guide")) {
      setTimeout(openGuide, 450);
    }
  } catch {}
})();

