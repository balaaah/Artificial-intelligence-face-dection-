/* FaceVision AI — Main Application Controller */
(function () {
  "use strict";

  const STORAGE_GALLERY_KEY = "facevision.gallery.v1";
  const STORAGE_THEME_KEY = "facevision.theme.v1";

  const $ = (id) => document.getElementById(id);

  const state = {
    view: "studio",
    sourceMode: "image", // "image" | "video" | "camera"
    detector: "ssd",
    minConfidence: 0.5,
    matchThreshold: 0.6,
    videoIntervalMs: 220,
    overlays: {
      boxes: true,
      labels: true,
      landmarks: true,
      confidence: true,
      expressions: false,
      mirror: true,
    },
    mediaLoaded: false,
    stream: null,
    loopTimer: null,
    detectInFlight: false,
    lastDetections: [],
    lastElapsedMs: null,
    lastEngineUsed: "ssd-mobilenet",
    gallery: loadGallery(),
    pendingModalFace: null,
    enrollCandidate: null,
    verifyA: null,
    verifyB: null,
  };

  /* -------------------- Utilities -------------------- */
  function toast(message, kind = "info") {
    const host = $("toast-host");
    if (!host) return;
    const el = document.createElement("div");
    el.className = `toast ${kind}`;
    el.textContent = message;
    host.appendChild(el);
    setTimeout(() => {
      el.style.opacity = "0";
      el.style.transition = "opacity 180ms ease";
      setTimeout(() => el.remove(), 200);
    }, 3200);
  }

  function escapeHtml(str) {
    return String(str).replace(/[&<>"']/g, (c) => {
      return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c];
    });
  }

  function formatTime(sec) {
    if (!Number.isFinite(sec) || sec < 0) return "0:00";
    const m = Math.floor(sec / 60);
    const s = Math.floor(sec % 60);
    return `${m}:${String(s).padStart(2, "0")}`;
  }

  function engineDisplayName(code) {
    switch (code) {
      case "ssd-mobilenet":
      case "ssd":
        return "SSD MobileNet";
      case "tiny-cnn":
      case "tiny":
        return "Tiny CNN";
      case "haar-js":
      case "haar":
        return "Haar Cascade";
      case "haar-fallback":
        return "Haar (Offline)";
      default:
        return code;
    }
  }

  function readFileAsDataUrl(file) {
    return new Promise((resolve, reject) => {
      const reader = new FileReader();
      reader.onload = () => resolve(reader.result);
      reader.onerror = () => reject(new Error("Could not read file."));
      reader.readAsDataURL(file);
    });
  }

  function loadImageElement(src) {
    return new Promise((resolve, reject) => {
      const img = new Image();
      img.onload = () => resolve(img);
      img.onerror = () => reject(new Error("Failed to decode image."));
      img.src = src;
    });
  }

  /* -------------------- Persistence -------------------- */
  function loadGallery() {
    try {
      const raw = localStorage.getItem(STORAGE_GALLERY_KEY);
      if (!raw) return [];
      const parsed = JSON.parse(raw);
      return Array.isArray(parsed) ? parsed : [];
    } catch {
      return [];
    }
  }

  function saveGallery() {
    try {
      localStorage.setItem(STORAGE_GALLERY_KEY, JSON.stringify(state.gallery));
    } catch {
      toast("Gallery storage limit reached. Export or clear old identities.", "error");
    }
    updateGalleryUI();
  }

  function upsertIdentity(name, thumbnail, descriptor, descriptorType) {
    const clean = name.trim();
    if (!clean) return;
    const existing = state.gallery.find(
      (p) =>
        p.name.toLowerCase() === clean.toLowerCase() &&
        p.descriptorType === descriptorType
    );

    if (existing) {
      existing.samples = Array.isArray(existing.samples)
        ? existing.samples
        : [existing.centroid || existing.descriptor];
      existing.samples.push(descriptor);
      // Keep up to 12 samples per identity
      if (existing.samples.length > 12) existing.samples.shift();
      existing.centroid = window.FaceEngine.averageEmbeddings(existing.samples);
      existing.thumbnail = thumbnail || existing.thumbnail;
      existing.updatedAt = new Date().toISOString();
      toast(`Added sample to ${existing.name} (${existing.samples.length} total).`, "success");
    } else {
      state.gallery.push({
        id: `id_${Date.now()}_${Math.random().toString(36).slice(2, 7)}`,
        name: clean,
        thumbnail,
        samples: [descriptor],
        centroid: descriptor.slice(),
        descriptorType: descriptorType || "resnet-128d",
        createdAt: new Date().toISOString(),
      });
      toast(`Enrolled "${clean}" into Face Gallery.`, "success");
    }
    saveGallery();
    reEvaluateMatches();
  }

  /* -------------------- Theme -------------------- */
  function applyTheme(theme) {
    const next = theme === "light" ? "light" : "dark";
    document.documentElement.setAttribute("data-theme", next);
    localStorage.setItem(STORAGE_THEME_KEY, next);
    const sun = $("theme-icon-sun");
    const moon = $("theme-icon-moon");
    if (sun && moon) {
      sun.hidden = next === "light";
      moon.hidden = next === "dark";
    }
    if (state.view === "arch") renderArcFace();
    if (state.view === "gallery") renderVerificationCanvas();
  }

  /* -------------------- Navigation Tabs -------------------- */
  function switchView(viewName) {
    state.view = viewName;
    document.querySelectorAll(".nav-tab").forEach((btn) => {
      const active = btn.dataset.view === viewName;
      btn.setAttribute("aria-selected", String(active));
    });
    document.querySelectorAll(".view").forEach((sec) => {
      sec.classList.toggle("active", sec.id === `view-${viewName}`);
    });

    if (viewName === "arch") {
      requestAnimationFrame(renderArcFace);
    } else if (viewName === "gallery") {
      requestAnimationFrame(renderVerificationCanvas);
    }
  }

  /* -------------------- Engine Init -------------------- */
  function setEngineStatus(kind, text, noticeHtml) {
    const pill = $("engine-status");
    const label = $("engine-status-text");
    const notice = $("engine-notice");
    if (pill) pill.dataset.state = kind;
    if (label) label.textContent = text;
    if (notice && noticeHtml) {
      notice.className = `notice ${kind === "ready" ? "success" : kind === "fallback" ? "warn" : "info"}`;
      notice.innerHTML = noticeHtml;
    }
  }

  async function bootEngine() {
    setEngineStatus("loading", "Loading DL models…");
    $("reload-models-btn").disabled = true;

    const ok = await window.FaceEngine.initDeepLearning((msg) => {
      setEngineStatus("loading", msg);
    });

    $("reload-models-btn").disabled = false;
    if (ok) {
      setEngineStatus(
        "ready",
        "DL Engine Ready",
        "Pre-trained deep learning models loaded: <strong>SSD MobileNet v1</strong>, <strong>Tiny CNN</strong>, <strong>68-Point Landmarks</strong>, <strong>128-D ResNet Recognition</strong> &amp; <strong>Expressions</strong>."
      );
      $("metric-detector").textContent = engineDisplayName(state.detector);
      if (state.mediaLoaded && state.sourceMode === "image") {
        runDetectionPass();
      }
    } else {
      setEngineStatus(
        "fallback",
        "Offline Haar Mode",
        "Deep learning CDN weights could not be reached (offline or restricted network). Running built-in <strong>Haar-like Integral Cascade</strong> + <strong>128-D local descriptor</strong> locally. Click <strong>Retry DL</strong> once online."
      );
      $("metric-detector").textContent = "Haar (Offline)";
      if (state.mediaLoaded && state.sourceMode === "image") {
        runDetectionPass();
      }
    }
  }

  /* -------------------- Stage & Media Management -------------------- */
  function stopStreamAndLoop() {
    if (state.loopTimer) {
      clearTimeout(state.loopTimer);
      state.loopTimer = null;
    }
    if (state.stream) {
      state.stream.getTracks().forEach((t) => t.stop());
      state.stream = null;
    }
    const video = $("stage-video");
    if (video) {
      video.pause();
      video.srcObject = null;
    }
  }

  function updateSourceButtons(mode) {
    state.sourceMode = mode;
    document.querySelectorAll(".seg-btn[data-source]").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.source === mode);
    });
    const video = $("stage-video");
    if (video) {
      video.classList.toggle("mirrored", mode === "camera" && state.overlays.mirror);
    }
  }

  function showStageMedia(kind) {
    $("stage-empty").hidden = true;
    $("canvas-frame").hidden = false;
    $("stage-image").hidden = kind !== "image";
    $("stage-video").hidden = kind !== "video" && kind !== "camera";
    $("video-bar").hidden = kind !== "video";
    const badge = $("stage-badge");
    if (kind === "camera") {
      badge.hidden = false;
      badge.classList.add("live");
      badge.textContent = "LIVE CAM";
    } else if (kind === "video") {
      badge.hidden = false;
      badge.classList.remove("live");
      badge.textContent = "VIDEO";
    } else {
      badge.hidden = true;
    }

    state.mediaLoaded = true;
    $("run-detect-btn").disabled = false;
    $("export-png-btn").disabled = false;
    $("export-json-btn").disabled = false;
    $("clear-stage-btn").disabled = false;
  }

  function clearStage() {
    stopStreamAndLoop();
    const img = $("stage-image");
    const vid = $("stage-video");
    const canvas = $("overlay-canvas");
    img.removeAttribute("src");
    vid.removeAttribute("src");
    vid.load();
    const ctx = canvas.getContext("2d");
    ctx.clearRect(0, 0, canvas.width, canvas.height);

    $("stage-empty").hidden = false;
    $("canvas-frame").hidden = true;
    $("video-bar").hidden = true;
    $("stage-badge").hidden = true;
    state.mediaLoaded = false;
    state.lastDetections = [];
    state.lastElapsedMs = null;

    $("run-detect-btn").disabled = true;
    $("export-png-btn").disabled = true;
    $("export-json-btn").disabled = true;
    $("clear-stage-btn").disabled = true;
    $("metric-res").textContent = "—";
    $("metric-time").textContent = "—";
    updateDetectionUI([]);
  }

  async function loadImageSource(src, label) {
    stopStreamAndLoop();
    updateSourceButtons("image");
    const img = $("stage-image");
    await new Promise((resolve, reject) => {
      img.onload = resolve;
      img.onerror = () => reject(new Error("Could not load image."));
      img.src = src;
    });
    showStageMedia("image");
    $("metric-res").textContent = `${img.naturalWidth}×${img.naturalHeight}`;
    if (label) toast(`Loaded "${label}". Scanning faces…`, "info");
    await runDetectionPass();
  }

  async function loadVideoFile(file) {
    stopStreamAndLoop();
    updateSourceButtons("video");
    const video = $("stage-video");
    const url = URL.createObjectURL(file);
    video.src = url;
    video.loop = true;
    video.muted = true;
    await new Promise((resolve, reject) => {
      video.onloadedmetadata = resolve;
      video.onerror = () => reject(new Error("Unsupported video format."));
    });
    showStageMedia("video");
    $("metric-res").textContent = `${video.videoWidth}×${video.videoHeight}`;
    $("vid-seek").value = "0";
    $("vid-time").textContent = `0:00 / ${formatTime(video.duration)}`;
    $("vid-play-btn").textContent = "Pause";
    await video.play();
    scheduleLoop();
    toast(`Playing "${file.name}". Live frame analysis active.`, "info");
  }

  async function startCamera() {
    stopStreamAndLoop();
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      toast("Camera API unavailable in this browser/context. Use localhost or HTTPS.", "error");
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 960 }, height: { ideal: 540 }, facingMode: "user" },
        audio: false,
      });
      state.stream = stream;
      updateSourceButtons("camera");
      const video = $("stage-video");
      video.srcObject = stream;
      await video.play();
      showStageMedia("camera");
      $("metric-res").textContent = `${video.videoWidth}×${video.videoHeight}`;
      scheduleLoop();
      toast("Live camera started.", "success");
    } catch (err) {
      toast(`Camera access denied: ${err.message || err}`, "error");
      updateSourceButtons("image");
    }
  }

  function getActiveMediaElement() {
    if (state.sourceMode === "image") return $("stage-image");
    return $("stage-video");
  }

  function getMediaSize(el) {
    if (!el) return { w: 0, h: 0 };
    if (el.tagName === "VIDEO") return { w: el.videoWidth, h: el.videoHeight };
    return { w: el.naturalWidth, h: el.naturalHeight };
  }

  function scheduleLoop() {
    if (state.loopTimer) clearTimeout(state.loopTimer);
    if (state.sourceMode !== "video" && state.sourceMode !== "camera") return;
    const video = $("stage-video");
    if (!video || video.paused || video.ended) return;

    state.loopTimer = setTimeout(async () => {
      await runDetectionPass();
      if ((state.sourceMode === "video" || state.sourceMode === "camera") && !video.paused && !video.ended) {
        scheduleLoop();
      }
    }, state.videoIntervalMs);
  }

  /* -------------------- Detection & Rendering -------------------- */
  async function runDetectionPass() {
    if (!state.mediaLoaded || state.detectInFlight) return;
    const source = getActiveMediaElement();
    const { w, h } = getMediaSize(source);
    if (!w || !h) return;

    state.detectInFlight = true;
    try {
      const result = await window.FaceEngine.detectFaces(source, {
        detector: state.detector,
        minConfidence: state.minConfidence,
        withExpressions: state.overlays.expressions,
      });

      state.lastElapsedMs = result.elapsedMs;
      state.lastEngineUsed = result.engineUsed;

      // Enrich detections with cropped thumbnails + gallery identity match
      const enriched = result.faces.map((face) => {
        const match = window.FaceEngine.matchIdentity(
          face,
          state.gallery,
          state.matchThreshold
        );
        let thumb = null;
        try {
          thumb = window.FaceEngine.cropToCanvas(source, face.box, 128, 0.2).toDataURL("image/jpeg", 0.85);
        } catch {
          thumb = null;
        }
        return { ...face, match, thumb };
      });

      state.lastDetections = enriched;
      renderOverlay();
      updateDetectionUI(enriched);
    } catch (err) {
      console.error("Detection pass error:", err);
      toast(`Detection error: ${err.message || err}`, "error");
    } finally {
      state.detectInFlight = false;
    }
  }

  function reEvaluateMatches() {
    if (!state.lastDetections.length) return;
    state.lastDetections = state.lastDetections.map((face) => ({
      ...face,
      match: window.FaceEngine.matchIdentity(face, state.gallery, state.matchThreshold),
    }));
    renderOverlay();
    updateDetectionUI(state.lastDetections);
  }

  function renderOverlay() {
    const source = getActiveMediaElement();
    const { w, h } = getMediaSize(source);
    if (!w || !h) return;
    const canvas = $("overlay-canvas");
    window.FaceVisualizers.drawDetections(canvas, w, h, state.lastDetections, {
      showBoxes: state.overlays.boxes,
      showLabels: state.overlays.labels,
      showLandmarks: state.overlays.landmarks,
      showConfidence: state.overlays.confidence,
      showExpressions: state.overlays.expressions,
      hasGallery: state.gallery.length > 0,
      mirrored: state.sourceMode === "camera" && state.overlays.mirror,
    });
  }

  function updateDetectionUI(detections) {
    const total = detections.length;
    const known = detections.filter((d) => d.match && d.match.matched).length;
    const unknown = total - known;

    $("metric-total").textContent = String(total);
    $("metric-known").textContent = String(known);
    $("metric-unknown").textContent = String(unknown);
    $("metric-time").textContent =
      state.lastElapsedMs != null
        ? state.lastElapsedMs < 1
          ? "<1 ms"
          : `${Math.round(state.lastElapsedMs)} ms`
        : "—";
    $("metric-detector").textContent = engineDisplayName(state.lastEngineUsed);
    $("detected-count-badge").textContent = `${total} found`;

    const list = $("face-list");
    if (total === 0) {
      list.innerHTML = `<div class="empty-inline">${
        state.mediaLoaded
          ? "No faces detected above the current confidence threshold. Try lowering Detection Confidence or switching detectors."
          : "No detections yet. Load a sample, upload media, or enable your webcam."
      }</div>`;
      return;
    }

    list.innerHTML = detections
      .map((d, i) => {
        const isKnown = d.match && d.match.matched;
        const title = isKnown
          ? escapeHtml(d.match.identity.name)
          : state.gallery.length > 0
          ? `Unknown Face #${i + 1}`
          : `Face #${i + 1}`;
        const badgeCls = isKnown ? "badge-success" : state.gallery.length > 0 ? "badge-warning" : "badge-accent";
        const badgeTxt = isKnown
          ? `${Math.round(d.match.similarity * 100)}% match`
          : `${Math.round(d.score * 100)}% det`;
        const fillPct = isKnown ? Math.round(d.match.similarity * 100) : Math.round(d.score * 100);
        const fillCls = isKnown ? "success" : state.gallery.length > 0 ? "warning" : "";
        const bx = Math.round(d.box.x);
        const by = Math.round(d.box.y);
        const bw = Math.round(d.box.width);
        const bh = Math.round(d.box.height);
        const exprTxt = d.expressions ? `<span>${escapeHtml(d.expressions.label)} (${Math.round(d.expressions.score * 100)}%)</span>` : "";
        const distTxt =
          state.gallery.length > 0 && d.match
            ? `<span>L2 ${d.match.l2.toFixed(2)} · θ ${d.match.angleDeg.toFixed(0)}°</span>`
            : "";

        return `
          <div class="face-item ${isKnown ? "known" : ""}">
            <img class="face-thumb" src="${d.thumb || ""}" alt="Face ${i + 1} crop" />
            <div class="face-meta">
              <div class="face-meta-top">
                <span class="face-name">${title}</span>
                <span class="badge ${badgeCls}">${badgeTxt}</span>
              </div>
              <div class="progress-track">
                <div class="progress-fill ${fillCls}" style="width:${Math.max(4, fillPct)}%"></div>
              </div>
              <div class="face-sub mono">
                <span>${bw}×${bh} @ (${bx},${by})</span>
                ${distTxt}
                ${exprTxt}
              </div>
              <div class="face-actions">
                <button class="btn btn-sm" type="button" data-enroll-idx="${i}">
                  ${isKnown ? "Add Sample" : "Enroll"}
                </button>
              </div>
            </div>
          </div>
        `;
      })
      .join("");

    list.querySelectorAll("[data-enroll-idx]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const idx = Number(btn.dataset.enrollIdx);
        openEnrollModal(state.lastDetections[idx]);
      });
    });
  }

  /* -------------------- Export Snapshot & JSON -------------------- */
  function exportAnnotatedPng() {
    const source = getActiveMediaElement();
    const { w, h } = getMediaSize(source);
    if (!w || !h) return;

    const out = document.createElement("canvas");
    out.width = w;
    out.height = h;
    const ctx = out.getContext("2d");

    const mirrored = state.sourceMode === "camera" && state.overlays.mirror;
    if (mirrored) {
      ctx.save();
      ctx.translate(w, 0);
      ctx.scale(-1, 1);
      ctx.drawImage(source, 0, 0, w, h);
      ctx.restore();
    } else {
      ctx.drawImage(source, 0, 0, w, h);
    }

    ctx.drawImage($("overlay-canvas"), 0, 0, w, h);
    const a = document.createElement("a");
    a.download = `facevision-annotated-${Date.now()}.png`;
    a.href = out.toDataURL("image/png");
    a.click();
    toast("Annotated PNG downloaded.", "success");
  }

  function exportDetectionsJson() {
    const payload = {
      timestamp: new Date().toISOString(),
      engine: state.lastEngineUsed,
      inferenceMs: state.lastElapsedMs,
      confidenceThreshold: state.minConfidence,
      recognitionThreshold: state.matchThreshold,
      detections: state.lastDetections.map((d, idx) => ({
        index: idx + 1,
        identity: d.match && d.match.matched ? d.match.identity.name : "Unknown",
        confidence: Number(d.score.toFixed(4)),
        similarity: d.match ? Number(d.match.similarity.toFixed(4)) : null,
        l2Distance: d.match ? Number(d.match.l2.toFixed(4)) : null,
        angleDeg: d.match ? Number(d.match.angleDeg.toFixed(2)) : null,
        expression: d.expressions ? d.expressions.label : null,
        box: {
          x: Math.round(d.box.x),
          y: Math.round(d.box.y),
          width: Math.round(d.box.width),
          height: Math.round(d.box.height),
        },
        embeddingDim: d.descriptor ? d.descriptor.length : 0,
      })),
    };
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `facevision-detections-${Date.now()}.json`;
    a.click();
    toast("Detections JSON exported.", "success");
  }

  /* -------------------- Quick Enroll Modal -------------------- */
  function openEnrollModal(det) {
    if (!det || !det.descriptor) {
      toast("No face embedding available for this detection.", "error");
      return;
    }
    state.pendingModalFace = det;
    $("modal-face-img").src = det.thumb || "";
    $("modal-face-meta").textContent = `${det.descriptor.length}-D (${det.descriptorType || "embedding"})`;
    $("modal-name-input").value = det.match && det.match.matched ? det.match.identity.name : "";
    const dlg = $("enroll-modal");
    if (typeof dlg.showModal === "function") dlg.showModal();
    else dlg.setAttribute("open", "");
    setTimeout(() => $("modal-name-input").focus(), 40);
  }

  function closeEnrollModal() {
    const dlg = $("enroll-modal");
    if (typeof dlg.close === "function") dlg.close();
    else dlg.removeAttribute("open");
    state.pendingModalFace = null;
  }

  /* -------------------- Gallery View -------------------- */
  function updateGalleryUI() {
    $("gallery-count-badge").textContent = String(state.gallery.length);
    const grid = $("gallery-cards");
    const selA = $("verify-select-a");
    const selB = $("verify-select-b");

    const optionsHtml =
      `<option value="">From Gallery…</option>` +
      state.gallery
        .map((p) => `<option value="${escapeHtml(p.id)}">${escapeHtml(p.name)}</option>`)
        .join("");
    selA.innerHTML = optionsHtml;
    selB.innerHTML = optionsHtml;

    if (state.gallery.length === 0) {
      grid.innerHTML = `<div class="empty-inline" style="grid-column:1 / -1;">
        No identities enrolled yet. Enroll a photo on the left or click <strong>Enroll</strong> on any detected face in the Studio.
      </div>`;
      return;
    }

    grid.innerHTML = state.gallery
      .map((p) => {
        const count = Array.isArray(p.samples) ? p.samples.length : 1;
        const dim = (p.centroid || p.descriptor || []).length || 128;
        const typeLabel = p.descriptorType === "haar-128d" ? "Haar-128D" : "ResNet-128D";
        return `
          <article class="id-card">
            <div class="id-card-media">
              <img src="${p.thumbnail || ""}" alt="${escapeHtml(p.name)}" />
            </div>
            <div class="id-card-body">
              <div class="id-card-name">${escapeHtml(p.name)}</div>
              <div class="id-card-info mono">${dim}-D · ${typeLabel} · ${count} sample${count === 1 ? "" : "s"}</div>
              <div class="id-card-actions">
                <button class="btn btn-sm" type="button" data-use-a="${escapeHtml(p.id)}" title="Load into Verification A">→ A</button>
                <button class="btn btn-sm" type="button" data-use-b="${escapeHtml(p.id)}" title="Load into Verification B">→ B</button>
                <button class="btn btn-sm btn-danger" type="button" data-del-id="${escapeHtml(p.id)}" style="margin-left:auto;">Del</button>
              </div>
            </div>
          </article>
        `;
      })
      .join("");

    grid.querySelectorAll("[data-del-id]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const id = btn.dataset.delId;
        state.gallery = state.gallery.filter((p) => p.id !== id);
        saveGallery();
        reEvaluateMatches();
        toast("Identity removed from gallery.", "info");
      });
    });

    grid.querySelectorAll("[data-use-a]").forEach((btn) => {
      btn.addEventListener("click", () => loadVerifyFromGallery("A", btn.dataset.useA));
    });
    grid.querySelectorAll("[data-use-b]").forEach((btn) => {
      btn.addEventListener("click", () => loadVerifyFromGallery("B", btn.dataset.useB));
    });
  }

  async function handleEnrollPhoto(file) {
    const dataUrl = await readFileAsDataUrl(file);
    const img = await loadImageElement(dataUrl);
    $("enroll-preview").innerHTML = `<img src="${dataUrl}" alt="Enrollment preview" />`;
    $("enroll-save-btn").disabled = true;
    $("enroll-hint").textContent = "Detecting face & extracting embedding…";

    const res = await window.FaceEngine.detectFaces(img, {
      detector: state.detector,
      minConfidence: Math.max(0.35, state.minConfidence - 0.1),
      withExpressions: false,
    });

    if (!res.faces.length) {
      state.enrollCandidate = null;
      $("enroll-hint").className = "notice warn";
      $("enroll-hint").textContent =
        "No face detected in this photo. Try a clearer, well-lit, front-facing portrait.";
      return;
    }

    // Pick largest face
    const primary = res.faces.slice().sort((a, b) => b.box.width * b.box.height - a.box.width * a.box.height)[0];
    const thumb = window.FaceEngine.cropToCanvas(img, primary.box, 160, 0.25).toDataURL("image/jpeg", 0.88);
    state.enrollCandidate = {
      thumbnail: thumb,
      descriptor: primary.descriptor,
      descriptorType: primary.descriptorType,
    };
    $("enroll-preview").innerHTML = `<img src="${thumb}" alt="Cropped enrolled face" />`;
    $("enroll-save-btn").disabled = false;
    $("enroll-hint").className = "notice success";
    $("enroll-hint").textContent = `Ready! Extracted ${primary.descriptor.length}-D embedding (${primary.descriptorType}) via ${engineDisplayName(res.engineUsed)}.`;
  }

  /* -------------------- 1:1 Verification -------------------- */
  function loadVerifyFromGallery(slot, id) {
    const person = state.gallery.find((p) => p.id === id);
    if (!person) return;
    const payload = {
      label: person.name,
      thumb: person.thumbnail,
      descriptor: person.centroid || person.descriptor,
      descriptorType: person.descriptorType,
    };
    if (slot === "A") {
      state.verifyA = payload;
      $("verify-wrap-a").innerHTML = `<img src="${person.thumbnail}" alt="Face A" />`;
    } else {
      state.verifyB = payload;
      $("verify-wrap-b").innerHTML = `<img src="${person.thumbnail}" alt="Face B" />`;
    }
    updateVerifyButtonState();
    renderVerificationCanvas();
  }

  async function handleVerifyUpload(slot, file) {
    const dataUrl = await readFileAsDataUrl(file);
    const img = await loadImageElement(dataUrl);
    const res = await window.FaceEngine.detectFaces(img, {
      detector: state.detector,
      minConfidence: 0.35,
      withExpressions: false,
    });
    if (!res.faces.length) {
      toast(`No face found in Face ${slot}.`, "error");
      return;
    }
    const primary = res.faces.slice().sort((a, b) => b.box.width * b.box.height - a.box.width * a.box.height)[0];
    const thumb = window.FaceEngine.cropToCanvas(img, primary.box, 200, 0.25).toDataURL("image/jpeg", 0.88);
    const payload = {
      label: file.name,
      thumb,
      descriptor: primary.descriptor,
      descriptorType: primary.descriptorType,
    };
    if (slot === "A") {
      state.verifyA = payload;
      $("verify-wrap-a").innerHTML = `<img src="${thumb}" alt="Face A" />`;
    } else {
      state.verifyB = payload;
      $("verify-wrap-b").innerHTML = `<img src="${thumb}" alt="Face B" />`;
    }
    updateVerifyButtonState();
    runPairVerification();
  }

  function updateVerifyButtonState() {
    $("verify-run-btn").disabled = !(state.verifyA && state.verifyB);
  }

  function runPairVerification() {
    if (!state.verifyA || !state.verifyB) return;
    const isHaar =
      state.verifyA.descriptorType === "haar-128d" ||
      state.verifyB.descriptorType === "haar-128d";
    const metrics = window.FaceEngine.compareEmbeddings(
      state.verifyA.descriptor,
      state.verifyB.descriptor,
      isHaar ? "haar-js" : "dl"
    );
    const matched = metrics.score >= state.matchThreshold;
    const ring = $("verdict-ring");
    ring.classList.remove("match", "nomatch");
    ring.classList.add(matched ? "match" : "nomatch");
    $("verdict-score").textContent = `${Math.round(metrics.score * 100)}%`;
    $("verdict-label").textContent = matched ? "MATCH" : "NO MATCH";
    $("verdict-metrics").textContent = `L2: ${metrics.l2.toFixed(3)} | θ: ${metrics.angleDeg.toFixed(1)}°`;
    renderVerificationCanvas();
  }

  function renderVerificationCanvas() {
    window.FaceVisualizers.drawEmbeddingComparison(
      $("embedding-canvas"),
      state.verifyA ? state.verifyA.descriptor : null,
      state.verifyB ? state.verifyB.descriptor : null
    );
  }

  /* -------------------- ArcFace Interactive Diagram -------------------- */
  function renderArcFace() {
    const thetaDeg = Number($("arc-theta").value);
    const marginRad = Number($("arc-margin").value);
    const scale = Number($("arc-scale").value);

    $("arc-theta-val").textContent = `${thetaDeg}°`;
    $("arc-margin-val").textContent = `${marginRad.toFixed(2)} rad (${((marginRad * 180) / Math.PI).toFixed(1)}°)`;
    $("arc-scale-val").textContent = String(scale);

    window.FaceVisualizers.drawArcFaceDiagram($("arcface-canvas"), thetaDeg, marginRad, scale);

    const thetaRad = (thetaDeg * Math.PI) / 180;
    const cosT = Math.cos(thetaRad);
    const cosTM = Math.cos(Math.min(Math.PI, thetaRad + marginRad));
    const lossDrop = (scale * (cosT - cosTM)).toFixed(2);
    $("arc-readout").innerHTML =
      `At <strong>θ = ${thetaDeg}°</strong> with margin <strong>m = ${marginRad.toFixed(2)}</strong>, ArcFace reduces the target cosine similarity from ` +
      `<span class="mono">${cosT.toFixed(3)}</span> to <span class="mono">${cosTM.toFixed(3)}</span> ` +
      `(logit penalty Δ = <span class="mono">${lossDrop}</span>), compelling the encoder to cluster same-identity faces much closer together.`;
  }

  /* -------------------- Sample Strip -------------------- */
  function populateSamples() {
    const strip = $("sample-strip");
    if (!strip || !Array.isArray(window.FACE_SAMPLES) || window.FACE_SAMPLES.length === 0) return;

    window.FACE_SAMPLES.forEach((sample) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "sample-btn";
      btn.innerHTML = `<img src="${sample.src}" alt="${escapeHtml(sample.name)}" /><span>${escapeHtml(sample.name)}</span>`;
      btn.addEventListener("click", () => loadImageSource(sample.src, sample.name));
      strip.appendChild(btn);
    });
  }

  /* -------------------- Wire Events -------------------- */
  function bindEvents() {
    // Nav tabs
    document.querySelectorAll(".nav-tab").forEach((btn) => {
      btn.addEventListener("click", () => switchView(btn.dataset.view));
    });

    // Theme
    $("theme-toggle").addEventListener("click", () => {
      const cur = document.documentElement.getAttribute("data-theme");
      applyTheme(cur === "light" ? "dark" : "light");
    });

    // Source selector
    $("src-image").addEventListener("click", () => {
      stopStreamAndLoop();
      updateSourceButtons("image");
      if ($("stage-image").src) showStageMedia("image");
      else clearStage();
    });
    $("src-video").addEventListener("click", () => {
      stopStreamAndLoop();
      updateSourceButtons("video");
      $("file-input-video").click();
    });
    $("src-camera").addEventListener("click", startCamera);

    // Empty state actions
    $("empty-upload-img").addEventListener("click", () => $("file-input-image").click());
    $("empty-upload-vid").addEventListener("click", () => $("file-input-video").click());
    $("empty-start-cam").addEventListener("click", startCamera);

    // Toolbar upload + scan
    $("upload-trigger-btn").addEventListener("click", () => {
      if (state.sourceMode === "video") $("file-input-video").click();
      else $("file-input-image").click();
    });
    $("run-detect-btn").addEventListener("click", runDetectionPass);
    $("reload-models-btn").addEventListener("click", bootEngine);

    // File inputs
    $("file-input-image").addEventListener("change", async (e) => {
      const file = e.target.files[0];
      if (!file) return;
      const dataUrl = await readFileAsDataUrl(file);
      await loadImageSource(dataUrl, file.name);
      e.target.value = "";
    });

    $("file-input-video").addEventListener("change", async (e) => {
      const file = e.target.files[0];
      if (!file) return;
      await loadVideoFile(file);
      e.target.value = "";
    });

    // Drag & Drop on stage
    const viewport = $("stage-viewport");
    ["dragenter", "dragover"].forEach((evt) => {
      viewport.addEventListener(evt, (e) => {
        e.preventDefault();
        viewport.classList.add("dragover");
      });
    });
    ["dragleave", "drop"].forEach((evt) => {
      viewport.addEventListener(evt, (e) => {
        e.preventDefault();
        viewport.classList.remove("dragover");
      });
    });
    viewport.addEventListener("drop", async (e) => {
      const file = e.dataTransfer && e.dataTransfer.files[0];
      if (!file) return;
      if (file.type.startsWith("video/")) {
        await loadVideoFile(file);
      } else if (file.type.startsWith("image/")) {
        const dataUrl = await readFileAsDataUrl(file);
        await loadImageSource(dataUrl, file.name);
      } else {
        toast("Please drop a valid image or video file.", "error");
      }
    });

    // Detector model switch
    $("detector-select").addEventListener("change", (e) => {
      state.detector = e.target.value;
      $("metric-detector").textContent = engineDisplayName(state.detector);
      if (state.mediaLoaded) runDetectionPass();
    });

    // Overlay checkboxes
    const overlayMap = {
      "opt-boxes": "boxes",
      "opt-labels": "labels",
      "opt-landmarks": "landmarks",
      "opt-confidence": "confidence",
      "opt-expressions": "expressions",
      "opt-mirror": "mirror",
    };
    Object.entries(overlayMap).forEach(([elId, key]) => {
      $(elId).addEventListener("change", (e) => {
        state.overlays[key] = e.target.checked;
        if (key === "mirror") {
          $("stage-video").classList.toggle("mirrored", state.sourceMode === "camera" && state.overlays.mirror);
        }
        if (key === "expressions" && state.mediaLoaded) runDetectionPass();
        else renderOverlay();
      });
    });

    // Sliders
    $("conf-slider").addEventListener("input", (e) => {
      state.minConfidence = Number(e.target.value);
      $("conf-val").textContent = state.minConfidence.toFixed(2);
    });
    $("conf-slider").addEventListener("change", () => {
      if (state.mediaLoaded && state.sourceMode === "image") runDetectionPass();
    });

    $("match-slider").addEventListener("input", (e) => {
      state.matchThreshold = Number(e.target.value);
      $("match-val").textContent = state.matchThreshold.toFixed(2);
      reEvaluateMatches();
      if (state.verifyA && state.verifyB) runPairVerification();
    });

    // Video controls
    const video = $("stage-video");
    $("vid-play-btn").addEventListener("click", () => {
      if (video.paused) {
        video.play();
        $("vid-play-btn").textContent = "Pause";
        scheduleLoop();
      } else {
        video.pause();
        $("vid-play-btn").textContent = "Play";
        runDetectionPass();
      }
    });
    video.addEventListener("timeupdate", () => {
      if (!Number.isFinite(video.duration) || video.duration <= 0) return;
      $("vid-seek").value = String((video.currentTime / video.duration) * 100);
      $("vid-time").textContent = `${formatTime(video.currentTime)} / ${formatTime(video.duration)}`;
    });
    $("vid-seek").addEventListener("input", (e) => {
      if (!Number.isFinite(video.duration)) return;
      video.currentTime = (Number(e.target.value) / 100) * video.duration;
      if (video.paused) runDetectionPass();
    });
    $("vid-interval").addEventListener("change", (e) => {
      state.videoIntervalMs = Number(e.target.value);
    });
    $("vid-snapshot-btn").addEventListener("click", exportAnnotatedPng);

    // Export / Clear
    $("export-png-btn").addEventListener("click", exportAnnotatedPng);
    $("export-json-btn").addEventListener("click", exportDetectionsJson);
    $("clear-stage-btn").addEventListener("click", clearStage);

    // Modal
    $("modal-close-btn").addEventListener("click", closeEnrollModal);
    $("modal-cancel-btn").addEventListener("click", closeEnrollModal);
    $("enroll-modal-form").addEventListener("submit", (e) => {
      e.preventDefault();
      const name = $("modal-name-input").value.trim();
      if (!name || !state.pendingModalFace) return;
      upsertIdentity(
        name,
        state.pendingModalFace.thumb,
        state.pendingModalFace.descriptor,
        state.pendingModalFace.descriptorType
      );
      closeEnrollModal();
    });

    // Gallery enroll
    $("enroll-pick-btn").addEventListener("click", () => $("file-input-enroll").click());
    $("file-input-enroll").addEventListener("change", async (e) => {
      const file = e.target.files[0];
      if (!file) return;
      await handleEnrollPhoto(file);
      e.target.value = "";
    });
    $("enroll-save-btn").addEventListener("click", () => {
      const name = $("enroll-name").value.trim();
      if (!name) {
        toast("Enter a name for this identity.", "error");
        $("enroll-name").focus();
        return;
      }
      if (!state.enrollCandidate) return;
      upsertIdentity(
        name,
        state.enrollCandidate.thumbnail,
        state.enrollCandidate.descriptor,
        state.enrollCandidate.descriptorType
      );
      $("enroll-name").value = "";
      $("enroll-save-btn").disabled = true;
      state.enrollCandidate = null;
    });

    // Gallery import/export/clear
    $("export-gallery-btn").addEventListener("click", () => {
      const blob = new Blob([JSON.stringify(state.gallery, null, 2)], { type: "application/json" });
      const a = document.createElement("a");
      a.href = URL.createObjectURL(blob);
      a.download = `facevision-gallery-${Date.now()}.json`;
      a.click();
      toast("Gallery JSON exported.", "success");
    });
    $("import-gallery-btn").addEventListener("click", () => $("file-input-import-gallery").click());
    $("file-input-import-gallery").addEventListener("change", async (e) => {
      const file = e.target.files[0];
      if (!file) return;
      try {
        const text = await file.text();
        const data = JSON.parse(text);
        if (!Array.isArray(data)) throw new Error("Invalid gallery format.");
        state.gallery = data;
        saveGallery();
        reEvaluateMatches();
        toast(`Imported ${data.length} identities.`, "success");
      } catch (err) {
        toast(`Import failed: ${err.message}`, "error");
      }
      e.target.value = "";
    });
    $("clear-gallery-btn").addEventListener("click", () => {
      if (state.gallery.length === 0) return;
      state.gallery = [];
      saveGallery();
      reEvaluateMatches();
      toast("Face Gallery cleared.", "info");
    });

    // 1:1 Verification
    $("verify-upload-a").addEventListener("click", () => $("file-input-verify-a").click());
    $("verify-upload-b").addEventListener("click", () => $("file-input-verify-b").click());
    $("file-input-verify-a").addEventListener("change", async (e) => {
      if (e.target.files[0]) await handleVerifyUpload("A", e.target.files[0]);
      e.target.value = "";
    });
    $("file-input-verify-b").addEventListener("change", async (e) => {
      if (e.target.files[0]) await handleVerifyUpload("B", e.target.files[0]);
      e.target.value = "";
    });
    $("verify-select-a").addEventListener("change", (e) => {
      if (e.target.value) loadVerifyFromGallery("A", e.target.value);
    });
    $("verify-select-b").addEventListener("change", (e) => {
      if (e.target.value) loadVerifyFromGallery("B", e.target.value);
    });
    $("verify-run-btn").addEventListener("click", runPairVerification);

    // ArcFace controls
    ["arc-theta", "arc-margin", "arc-scale"].forEach((id) => {
      $(id).addEventListener("input", renderArcFace);
    });
    window.addEventListener("resize", () => {
      if (state.view === "arch") renderArcFace();
    });

    // Copy CLI snippet
    $("copy-cli-btn").addEventListener("click", async () => {
      const txt = $("cli-snippet").textContent;
      try {
        await navigator.clipboard.writeText(txt);
        toast("Commands copied to clipboard.", "success");
      } catch {
        toast("Select and copy the snippet manually.", "info");
      }
    });
  }

  /* -------------------- Init -------------------- */
  function init() {
    applyTheme(localStorage.getItem(STORAGE_THEME_KEY) || "dark");
    populateSamples();
    updateGalleryUI();
    renderVerificationCanvas();
    bindEvents();
    bootEngine();
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
