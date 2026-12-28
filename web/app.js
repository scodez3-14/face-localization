/* FaceScope Interactive Frontend Controller */

(() => {
  const sampleStrip = document.getElementById("sample-strip");
  const uploadInput = document.getElementById("upload-input");
  const uploadBtn = document.getElementById("upload-btn");
  const webcamBtn = document.getElementById("webcam-btn");
  const webcamBtnText = document.getElementById("webcam-btn-text");
  const heatmapToggle = document.getElementById("heatmap-toggle");
  const errorEl = document.getElementById("inline-error");
  const skeletonWrap = document.getElementById("skeleton-wrap");
  const resultsStack = document.getElementById("results-stack");

  const canvas = document.getElementById("face-canvas");
  const ctx = canvas.getContext("2d");
  const videoEl = document.getElementById("webcam-video");

  const sourceTitle = document.getElementById("source-title");
  const latencyBadge = document.getElementById("latency-badge");
  const gtLegend = document.getElementById("gt-legend");
  const imgDims = document.getElementById("img-dims");
  const coordGrid = document.getElementById("coord-grid");
  const iouBanner = document.getElementById("iou-banner");
  const iouValue = document.getElementById("iou-value");
  const iouNote = document.getElementById("iou-note");
  const matrixHeadRow = document.getElementById("matrix-head-row");
  const matrixBody = document.getElementById("matrix-body");
  const selectedCoordHeading = document.getElementById("selected-coord-heading");
  const equationSub = document.getElementById("equation-sub");
  const contribList = document.getElementById("contrib-list");
  const contribSumRow = document.getElementById("contrib-sum-row");
  const sigmoidSvg = document.getElementById("sigmoid-svg");
  const sigmoidReadout = document.getElementById("sigmoid-readout");

  let lastData = null;
  let currentImageObj = null;
  let selectedCoordIdx = 0;
  let showHeatmap = false;
  let activeSampleId = null;
  let webcamStream = null;
  let webcamTimer = null;
  let webcamBusy = false;

  function fmtSigned(num, digits = 3) {
    const fixed = Math.abs(num).toFixed(digits);
    if (num > 0) return `+${fixed}`;
    if (num < 0) return `\u2212${fixed}`;
    return fixed;
  }

  function escapeHtml(str) {
    return String(str).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
  }

  function showError(msg) {
    errorEl.textContent = msg;
    errorEl.classList.add("show");
  }

  function clearError() {
    errorEl.textContent = "";
    errorEl.classList.remove("show");
  }

  function setLoading(loading) {
    if (loading) {
      skeletonWrap.classList.add("show");
      resultsStack.classList.add("hidden");
    } else {
      skeletonWrap.classList.remove("show");
      resultsStack.classList.remove("hidden");
    }
  }

  function drawCanvas(imgEl, data) {
    if (!imgEl || !data) return;
    const natW = imgEl.naturalWidth || imgEl.videoWidth || 512;
    const natH = imgEl.naturalHeight || imgEl.videoHeight || 384;
    const maxW = 640;
    const scale = Math.min(1, maxW / natW);
    const drawW = Math.round(natW * scale);
    const drawH = Math.round(natH * scale);

    canvas.width = drawW;
    canvas.height = drawH;
    ctx.clearRect(0, 0, drawW, drawH);
    ctx.drawImage(imgEl, 0, 0, drawW, drawH);

    // Optional 7x7 ResNet18 layer4 focus heatmap overlay
    if (showHeatmap && data.spatial_map) {
      const grid = data.spatial_map;
      const rows = grid.length;
      const cols = grid[0].length;
      const cellW = drawW / cols;
      const cellH = drawH / rows;
      for (let r = 0; r < rows; r++) {
        for (let c = 0; c < cols; c++) {
          const val = grid[r][c];
          if (val > 0.25) {
            ctx.fillStyle = `rgba(245, 158, 11, ${(val - 0.2) * 0.55})`;
            ctx.fillRect(c * cellW, r * cellH, cellW, cellH);
          }
        }
      }
    }

    // Ground truth box (emerald)
    if (data.ground_truth) {
      const [gx1, gy1, gx2, gy2] = data.ground_truth;
      ctx.save();
      ctx.strokeStyle = "#10b981";
      ctx.lineWidth = 3;
      ctx.strokeRect(gx1 * drawW, gy1 * drawH, (gx2 - gx1) * drawW, (gy2 - gy1) * drawH);
      ctx.restore();
    }

    // Predicted box (amber + corner brackets)
    const [x1, y1, x2, y2] = data.box;
    const rx = x1 * drawW;
    const ry = y1 * drawH;
    const rw = (x2 - x1) * drawW;
    const rh = (y2 - y1) * drawH;

    ctx.save();
    ctx.strokeStyle = "#f59e0b";
    ctx.lineWidth = 3;
    ctx.setLineDash([7, 4]);
    ctx.strokeRect(rx, ry, rw, rh);
    ctx.setLineDash([]);

    // Solid corner dots
    ctx.fillStyle = "#f59e0b";
    [[rx, ry], [rx + rw, ry], [rx, ry + rh], [rx + rw, ry + rh]].forEach(([cx, cy]) => {
      ctx.beginPath();
      ctx.arc(cx, cy, 4.5, 0, Math.PI * 2);
      ctx.fill();
    });

    // Label pill
    const tag = data.iou !== null && data.iou !== undefined ? `ResNet18 · IoU ${data.iou.toFixed(3)}` : "ResNet18 Face";
    ctx.font = "600 12px 'Geist Mono', monospace";
    const tw = ctx.measureText(tag).width + 14;
    const ly = ry > 24 ? ry - 22 : ry + 6;
    ctx.fillStyle = "rgba(0, 0, 0, 0.85)";
    ctx.fillRect(rx, ly, tw, 20);
    ctx.strokeStyle = "#f59e0b";
    ctx.lineWidth = 1;
    ctx.strokeRect(rx, ly, tw, 20);
    ctx.fillStyle = "#ffffff";
    ctx.fillText(tag, rx + 7, ly + 14);
    ctx.restore();
  }

  function renderCoordsAndIou(data) {
    sourceTitle.textContent = data.source_label;
    latencyBadge.textContent = `${data.latency_ms} ms on CPU`;
    imgDims.textContent = `${data.image_size[0]} × ${data.image_size[1]} px`;
    gtLegend.style.display = data.ground_truth ? "inline-flex" : "none";

    coordGrid.innerHTML = "";
    data.coord_labels.forEach((cInfo, idx) => {
      const val = data.coords[idx];
      const gt = data.ground_truth ? data.ground_truth[idx] : null;
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `coord-card${idx === selectedCoordIdx ? " active" : ""}`;
      btn.innerHTML = `
        <div class="stage-top">
          <span class="caption-4" style="color: var(--text-secondary);">${escapeHtml(cInfo.label)}</span>
          <span class="title-3 mono" style="color: var(--accent-amber);">${val.toFixed(3)}</span>
        </div>
        <div class="coord-track">
          <div class="coord-fill" style="transform: scaleX(${Math.max(0.02, val)});"></div>
        </div>
        <span class="caption-5 mono" style="color: var(--text-muted);">${gt !== null ? `true: ${gt.toFixed(3)}` : `logit z = ${fmtSigned(data.logits[idx], 2)}`}</span>
      `;
      btn.addEventListener("click", () => {
        selectedCoordIdx = idx;
        renderCoordsAndIou(lastData);
        renderMatrixTable(lastData);
        renderEquationAndSigmoid(lastData);
      });
      coordGrid.appendChild(btn);
    });

    if (data.iou !== null && data.iou !== undefined) {
      iouBanner.classList.toggle("good", data.iou >= 0.5);
      iouValue.textContent = data.iou.toFixed(3);
      iouValue.style.color = data.iou >= 0.7 ? "var(--accent-emerald)" : data.iou >= 0.5 ? "var(--accent-amber)" : "var(--accent-rose)";
      iouNote.textContent = data.iou >= 0.75 ? "Tight overlap with human box" : data.iou >= 0.5 ? "Valid detection (IoU above 0.50)" : "Partial box overlap";
    } else {
      iouBanner.classList.remove("good");
      iouValue.textContent = "Live";
      iouValue.style.color = "var(--accent-amber)";
      iouNote.textContent = "Custom photo (no ground truth box)";
    }
  }

  function renderMatrixTable(data) {
    matrixHeadRow.innerHTML = "";
    const thFirst = document.createElement("th");
    thFirst.className = "caption-3";
    thFirst.textContent = "ResNet18 channel (fᵢ)";
    matrixHeadRow.appendChild(thFirst);

    data.coord_labels.forEach((cInfo, idx) => {
      const th = document.createElement("th");
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `col-select-btn caption-3${idx === selectedCoordIdx ? " active" : ""}`;
      btn.textContent = cInfo.label;
      btn.addEventListener("click", () => {
        selectedCoordIdx = idx;
        renderCoordsAndIou(lastData);
        renderMatrixTable(lastData);
        renderEquationAndSigmoid(lastData);
      });
      th.appendChild(btn);
      matrixHeadRow.appendChild(th);
    });

    matrixBody.innerHTML = "";
    data.top_features.forEach((feat) => {
      const tr = document.createElement("tr");
      const td0 = document.createElement("td");
      td0.innerHTML = `
        <div class="body-5 mono">${escapeHtml(feat.label)}</div>
        <div class="caption-5 mono" style="color: var(--accent-amber);">f = ${feat.activation.toFixed(3)}</div>
      `;
      tr.appendChild(td0);

      feat.weights.forEach((w, colIdx) => {
        const td = document.createElement("td");
        td.className = `mono caption-2${colIdx === selectedCoordIdx ? " matrix-cell-active" : ""}`;
        const cls = w > 0.04 ? "w-pos" : w < -0.04 ? "w-neg" : "w-neutral";
        td.innerHTML = `<span class="${cls}">${fmtSigned(w, 3)}</span>`;
        tr.appendChild(td);
      });
      matrixBody.appendChild(tr);
    });

    // Bias row
    const biasTr = document.createElement("tr");
    biasTr.className = "bias-row";
    const b0 = document.createElement("td");
    b0.innerHTML = `<span class="caption-3 mono">Learned bias b</span>`;
    biasTr.appendChild(b0);
    data.biases.forEach((bVal, colIdx) => {
      const td = document.createElement("td");
      td.className = `mono caption-2${colIdx === selectedCoordIdx ? " matrix-cell-active" : ""}`;
      td.textContent = fmtSigned(bVal, 3);
      biasTr.appendChild(td);
    });
    matrixBody.appendChild(biasTr);
  }

  function renderEquationAndSigmoid(data) {
    const cInfo = data.coord_labels[selectedCoordIdx];
    const zVal = data.logits[selectedCoordIdx];
    const coordVal = data.coords[selectedCoordIdx];
    const bias = data.biases[selectedCoordIdx];

    selectedCoordHeading.textContent = `Tracing coordinate: ${cInfo.label}`;
    equationSub.textContent = `Column ${selectedCoordIdx + 1} of 4`;

    contribList.innerHTML = "";
    data.top_features.forEach((feat) => {
      const w = feat.weights[selectedCoordIdx];
      const c = feat.contributions[selectedCoordIdx];
      const cls = c > 0.02 ? "w-pos" : c < -0.02 ? "w-neg" : "w-neutral";
      const row = document.createElement("div");
      row.className = "contrib-row";
      row.innerHTML = `
        <span class="body-5 mono">${escapeHtml(feat.label)}</span>
        <span class="caption-5 mono" style="color: var(--text-muted);">${feat.activation.toFixed(2)} × (${fmtSigned(w, 3)})</span>
        <span class="caption-3 mono ${cls}">${fmtSigned(c, 3)}</span>
      `;
      contribList.appendChild(row);
    });

    const remRow = document.createElement("div");
    remRow.className = "contrib-row";
    remRow.innerHTML = `
      <span class="caption-4" style="color: var(--text-secondary);">Remaining ${data.remaining_feature_count} channels</span>
      <span class="caption-5 mono" style="color: var(--text-muted);">sum of other terms</span>
      <span class="caption-3 mono">${fmtSigned(data.remaining_contributions[selectedCoordIdx], 3)}</span>
    `;
    contribList.appendChild(remRow);

    const bRow = document.createElement("div");
    bRow.className = "contrib-row";
    bRow.innerHTML = `
      <span class="caption-4" style="color: var(--text-secondary);">Bias term b</span>
      <span class="caption-5 mono" style="color: var(--text-muted);">coordinate offset</span>
      <span class="caption-3 mono">${fmtSigned(bias, 3)}</span>
    `;
    contribList.appendChild(bRow);

    contribSumRow.innerHTML = `
      <span class="body-4">Exact dot product logit z</span>
      <span class="title-2 mono" style="color: var(--accent-amber);">z = ${fmtSigned(zVal, 3)}</span>
    `;

    renderSigmoidSvg(zVal, coordVal, cInfo.label);
  }

  function renderSigmoidSvg(zVal, coordVal, label) {
    const W = 380, H = 220, padL = 44, padR = 20, padT = 20, padB = 34;
    const plotW = W - padL - padR, plotH = H - padT - padB;
    const zMin = -6, zMax = 6;

    const toX = (z) => padL + ((Math.max(zMin, Math.min(zMax, z)) - zMin) / (zMax - zMin)) * plotW;
    const toY = (p) => padT + (1 - p) * plotH;

    let pathD = "";
    for (let i = 0; i <= 80; i++) {
      const z = zMin + (i / 80) * (zMax - zMin);
      const p = 1 / (1 + Math.exp(-z));
      pathD += (i === 0 ? `M ${toX(z).toFixed(1)} ${toY(p).toFixed(1)}` : ` L ${toX(z).toFixed(1)} ${toY(p).toFixed(1)}`);
    }

    const px = toX(zVal).toFixed(1);
    const py = toY(coordVal).toFixed(1);
    const zeroX = toX(0).toFixed(1);

    sigmoidSvg.innerHTML = `
      <rect x="${padL}" y="${padT}" width="${plotW}" height="${plotH}" rx="4" fill="#181818" stroke="#313131" />
      <line x1="${zeroX}" y1="${padT}" x2="${zeroX}" y2="${padT + plotH}" stroke="#272727" stroke-dasharray="4 4" />
      <path d="${pathD}" fill="none" stroke="#ffffff" stroke-width="2" />
      <line x1="${px}" y1="${padT + plotH}" x2="${px}" y2="${py}" stroke="#f59e0b" stroke-dasharray="3 3" />
      <line x1="${padL}" y1="${py}" x2="${px}" y2="${py}" stroke="#f59e0b" stroke-dasharray="3 3" />
      <circle cx="${px}" cy="${py}" r="6" fill="#f59e0b" stroke="#000000" stroke-width="2" />
      <text x="${padL - 8}" y="${padT + 4}" text-anchor="end" fill="#8a8a8a" font-size="10" font-family="Geist Mono, monospace">1.00</text>
      <text x="${padL - 8}" y="${toY(0.5) + 4}" text-anchor="end" fill="#8a8a8a" font-size="10" font-family="Geist Mono, monospace">0.50</text>
      <text x="${padL - 8}" y="${padT + plotH}" text-anchor="end" fill="#8a8a8a" font-size="10" font-family="Geist Mono, monospace">0.00</text>
      <text x="${padL}" y="${H - 10}" fill="#8a8a8a" font-size="10" font-family="Geist Mono, monospace">z = \u22126</text>
      <text x="${zeroX}" y="${H - 10}" text-anchor="middle" fill="#8a8a8a" font-size="10" font-family="Geist Mono, monospace">z = 0</text>
      <text x="${padL + plotW}" y="${H - 10}" text-anchor="end" fill="#8a8a8a" font-size="10" font-family="Geist Mono, monospace">z = +6</text>
    `;

    sigmoidReadout.innerHTML = `
      <div>
        <div class="caption-5" style="color: var(--text-muted);">Normalized ${escapeHtml(label)} coordinate</div>
        <div class="heading-5 mono" style="color: var(--accent-amber);">${coordVal.toFixed(4)}</div>
      </div>
      <span class="caption-3 mono" style="color: var(--text-secondary);">${(coordVal * 100).toFixed(1)}% across frame</span>
    `;
  }

  function renderInspection(imgEl, data) {
    lastData = data;
    currentImageObj = imgEl;
    drawCanvas(imgEl, data);
    renderCoordsAndIou(data);
    renderMatrixTable(data);
    renderEquationAndSigmoid(data);
  }

  async function selectSample(sampleId) {
    stopWebcam();
    clearError();
    activeSampleId = sampleId;
    document.querySelectorAll(".sample-thumb-btn").forEach((b) => {
      b.classList.toggle("active", b.getAttribute("data-id") === sampleId);
    });

    setLoading(true);
    try {
      const res = await fetch("/api/predict/sample", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ sample_id: sampleId }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Failed to inspect sample.");

      const img = new Image();
      img.crossOrigin = "anonymous";
      img.onload = () => {
        setLoading(false);
        renderInspection(img, data);
      };
      img.onerror = () => {
        setLoading(false);
        showError("Could not load sample image preview.");
      };
      img.src = data.image_url;
    } catch (err) {
      setLoading(false);
      showError(err.message || "Unable to reach the FaceScope server.");
    }
  }

  async function handleUpload(file) {
    stopWebcam();
    clearError();
    if (!file) return;
    if (file.size > 12 * 1024 * 1024) {
      showError("Upload failed. The image is over 12 MB.");
      return;
    }

    activeSampleId = null;
    document.querySelectorAll(".sample-thumb-btn").forEach((b) => b.classList.remove("active"));
    setLoading(true);

    try {
      const form = new FormData();
      form.append("file", file);
      const res = await fetch("/api/predict/upload", { method: "POST", body: form });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Upload failed. Try another JPG or PNG photo.");

      const objUrl = URL.createObjectURL(file);
      const img = new Image();
      img.onload = () => {
        setLoading(false);
        renderInspection(img, data);
      };
      img.src = objUrl;
    } catch (err) {
      setLoading(false);
      showError(err.message || "Could not process uploaded photo.");
    }
  }

  function stopWebcam() {
    if (webcamTimer) {
      clearInterval(webcamTimer);
      webcamTimer = null;
    }
    if (webcamStream) {
      webcamStream.getTracks().forEach((t) => t.stop());
      webcamStream = null;
    }
    webcamBtn.classList.remove("active");
    webcamBtnText.textContent = "Start webcam";
  }

  async function toggleWebcam() {
    if (webcamStream) {
      stopWebcam();
      return;
    }
    clearError();
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      showError("Browser webcam access is unavailable in this environment. Upload a photo instead.");
      return;
    }
    try {
      webcamStream = await navigator.mediaDevices.getUserMedia({ video: { width: 480, height: 360 } });
      videoEl.srcObject = webcamStream;
      await videoEl.play();
      webcamBtn.classList.add("active");
      webcamBtnText.textContent = "Stop webcam";

      const snapCanvas = document.createElement("canvas");
      const snapCtx = snapCanvas.getContext("2d");

      webcamTimer = setInterval(async () => {
        if (webcamBusy || !webcamStream || videoEl.readyState < 2) return;
        webcamBusy = true;
        try {
          snapCanvas.width = videoEl.videoWidth || 480;
          snapCanvas.height = videoEl.videoHeight || 360;
          snapCtx.drawImage(videoEl, 0, 0, snapCanvas.width, snapCanvas.height);
          const blob = await new Promise((resolve) => snapCanvas.toBlob(resolve, "image/jpeg", 0.8));
          if (!blob) return;
          const form = new FormData();
          form.append("file", blob, "webcam_frame.jpg");
          const res = await fetch("/api/predict/upload", { method: "POST", body: form });
          if (res.ok) {
            const data = await res.json();
            data.source_label = "Live webcam stream";
            renderInspection(videoEl, data);
          }
        } catch {
          // Skip transient frame drop
        } finally {
          webcamBusy = false;
        }
      }, 350);
    } catch {
      showError("Webcam permission denied or no camera detected. Use Upload photo or click a validation sample.");
      stopWebcam();
    }
  }

  async function bootstrap() {
    try {
      const [mRes, sRes] = await Promise.all([fetch("/api/metrics"), fetch("/api/samples")]);
      const metrics = await mRes.json();
      const samples = await sRes.json();

      // Populate real training stats
      const bv = metrics.best_val;
      document.getElementById("stat-iou").textContent = bv.mean_iou.toFixed(4);
      document.getElementById("stat-r2").textContent = bv.r2_score.toFixed(4);
      document.getElementById("stat-iou50").textContent = `${(bv.iou_50 * 100).toFixed(1)}%`;
      document.getElementById("stat-fps").textContent = `${metrics.cpu_fps} FPS`;
      document.getElementById("hero-pill-text").textContent =
        `${bv.mean_iou.toFixed(3)} mean IoU and ${bv.r2_score.toFixed(3)} R2 across ${metrics.val_images} held out WIDER FACE images`;
      document.getElementById("bench-sub").textContent =
        `Trained on ${metrics.train_images} WIDER FACE photos (${metrics.effective_augmented_samples_seen.toLocaleString()} augmented views) and evaluated on ${metrics.val_images} unseen faces.`;

      // Render 6 validation sample thumbnail buttons
      sampleStrip.innerHTML = "";
      samples.forEach((s) => {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "sample-thumb-btn";
        btn.setAttribute("data-id", s.id);
        btn.innerHTML = `
          <img src="${s.url}" alt="${escapeHtml(s.label)}" loading="lazy" />
          <span class="caption-5 mono">IoU ${s.val_iou.toFixed(2)}</span>
        `;
        btn.addEventListener("click", () => selectSample(s.id));
        sampleStrip.appendChild(btn);
      });

      if (samples.length > 0) {
        selectSample(samples[0].id);
      }
    } catch {
      showError("Could not load model metrics or sample images. Confirm web_server.py is running.");
    }
  }

  // Controls
  uploadBtn.addEventListener("click", () => uploadInput.click());
  uploadInput.addEventListener("change", (e) => handleUpload(e.target.files[0]));
  webcamBtn.addEventListener("click", toggleWebcam);
  heatmapToggle.addEventListener("click", () => {
    showHeatmap = !showHeatmap;
    heatmapToggle.classList.toggle("active", showHeatmap);
    if (currentImageObj && lastData) drawCanvas(currentImageObj, lastData);
  });

  // Mobile Menu Drawer (B7)
  const menuToggle = document.getElementById("menu-toggle");
  const mobileDrawer = document.getElementById("mobile-drawer");
  function setMenuOpen(open) {
    menuToggle.setAttribute("aria-expanded", String(open));
    mobileDrawer.setAttribute("aria-hidden", String(!open));
    mobileDrawer.classList.toggle("open", open);
    document.body.style.overflow = open ? "hidden" : "";
  }
  menuToggle.addEventListener("click", () => setMenuOpen(menuToggle.getAttribute("aria-expanded") !== "true"));
  mobileDrawer.querySelectorAll("a").forEach((a) => a.addEventListener("click", () => setMenuOpen(false)));

  // FAQ Accordion
  document.querySelectorAll(".faq-trigger").forEach((btn) => {
    btn.addEventListener("click", () => {
      const open = btn.getAttribute("aria-expanded") === "true";
      btn.setAttribute("aria-expanded", String(!open));
      btn.nextElementSibling?.classList.toggle("open", !open);
    });
  });

  // Legal Modal
  const legalModal = document.getElementById("legal-modal");
  const modalTitle = document.getElementById("modal-title");
  const modalBody = document.getElementById("modal-body");
  const LEGAL = {
    privacy: {
      title: "Privacy policy",
      body: "FaceScope executes all neural network inference locally on your machine. Uploaded photos and webcam frames are processed in memory and never transmitted externally or saved.",
    },
    terms: {
      title: "Terms of use",
      body: "This educational vision application uses PyTorch ResNet18 fine tuned on the public WIDER FACE benchmark for single face localization demonstrations.",
    },
  };
  document.querySelectorAll("[data-modal]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const info = LEGAL[btn.getAttribute("data-modal")];
      if (!info) return;
      modalTitle.textContent = info.title;
      modalBody.textContent = info.body;
      legalModal.classList.add("open");
    });
  });
  document.getElementById("modal-close").addEventListener("click", () => legalModal.classList.remove("open"));
  legalModal.addEventListener("click", (e) => { if (e.target === legalModal) legalModal.classList.remove("open"); });

  // Scroll Reveal + Active Nav + Word-by-Word Tagline Reveal (B7 & B11)
  const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  const reveals = document.querySelectorAll(".reveal");
  if (reducedMotion || !("IntersectionObserver" in window)) {
    reveals.forEach((el) => el.classList.add("visible"));
  } else {
    const revObs = new IntersectionObserver((entries, obs) => {
      entries.forEach((entry) => {
        if (entry.isIntersecting) {
          entry.target.classList.add("visible");
          obs.unobserve(entry.target);
        }
      });
    }, { threshold: 0.12 });
    reveals.forEach((el) => revObs.observe(el));
  }

  const navMap = new Map();
  document.querySelectorAll("[data-nav]").forEach((a) => navMap.set(a.getAttribute("data-nav"), a));
  if ("IntersectionObserver" in window) {
    const secObs = new IntersectionObserver((entries) => {
      entries.forEach((entry) => {
        if (entry.isIntersecting) {
          navMap.forEach((a) => a.removeAttribute("aria-current"));
          navMap.get(entry.target.id)?.setAttribute("aria-current", "true");
        }
      });
    }, { rootMargin: "-35% 0px -55% 0px" });
    ["studio", "how", "benchmarks", "faq"].forEach((id) => {
      const sec = document.getElementById(id);
      if (sec) secObs.observe(sec);
    });
  }

  const taglineEl = document.getElementById("tagline-copy");
  if (taglineEl) {
    const words = taglineEl.textContent.trim().split(/\s+/);
    taglineEl.innerHTML = words.map((w) => `<span class="tagline-word${reducedMotion ? " lit" : ""}">${escapeHtml(w)}</span>`).join("");
    if (!reducedMotion) {
      const wordEls = Array.from(taglineEl.querySelectorAll(".tagline-word"));
      let ticking = false;
      const updateWords = () => {
        ticking = false;
        const rect = taglineEl.getBoundingClientRect();
        const vh = window.innerHeight || 800;
        const progress = Math.max(0, Math.min(1, (vh * 0.85 - rect.top) / (vh * 0.6)));
        const lit = Math.round(progress * wordEls.length);
        wordEls.forEach((el, i) => el.classList.toggle("lit", i < lit));
      };
      window.addEventListener("scroll", () => {
        if (!ticking) {
          ticking = true;
          window.requestAnimationFrame(updateWords);
        }
      }, { passive: true });
      updateWords();
    }
  }

  bootstrap();
})();
