(() => {
  "use strict";

  const MAX_BYTES = 10 * 1024 * 1024;
  const ALLOWED_TYPES = ["image/png", "image/jpeg"];
  const ALLOWED_EXTENSIONS = [".png", ".jpg", ".jpeg"];

  const $ = (id) => document.getElementById(id);

  const ui = {
    modeBadge: $("modeBadge"),
    dropzone: $("dropzone"),
    filePicker: $("filePicker"),
    pathInput: $("fileInput"),
    pathBtn: $("pathBtn"),
    previewBox: $("previewBox"),
    previewImg: $("previewImg"),
    fileName: $("fileName"),
    fileSize: $("fileSize"),
    removeBtn: $("removeBtn"),
    uploadError: $("uploadError"),
    analyzeBtn: $("analyzeBtn"),
    resultsEmpty: $("resultsEmpty"),
    resultsLoading: $("resultsLoading"),
    resultsContent: $("resultsContent"),
    resultMeta: $("resultMeta"),
    resultMode: $("resultMode"),
    predLabel: $("predLabel"),
    predConfidence: $("predConfidence"),
    predConfidenceBar: $("predConfidenceBar"),
    probList: $("probList"),
    gradcamImg: $("gradcamImg"),
    gradcamMissing: $("gradcamMissing"),
    gradcamNote: $("gradcamNote"),
    interpretationBy: $("interpretationBy"),
    interpretationText: $("interpretationText"),
    retrievalList: $("retrievalList"),
    downloadPdfBtn: $("downloadPdfBtn"),
    resetBtn: $("resetBtn"),
    toast: $("toast"),
  };

  const state = {
    file: null,
    previewUrl: null,
    previewDataUrl: null,
    result: null,
    busy: false,
    online: false,
    serverMode: null,
  };

  function resolveApiBase() {
    const params = new URLSearchParams(window.location.search);
    const override = params.get("api");
    if (override) return override.replace(/\/+$/, "");
    if (window.location.protocol === "http:" || window.location.protocol === "https:") {
      if (window.location.port === "8000" || window.location.pathname.startsWith("/app")) {
        return window.location.origin;
      }
    }
    return "http://127.0.0.1:8000";
  }

  const API_BASE = resolveApiBase();

  // ---------- Small helpers ----------
  let toastTimer = null;
  function showToast(message) {
    ui.toast.textContent = message;
    ui.toast.classList.add("show");
    window.clearTimeout(toastTimer);
    toastTimer = window.setTimeout(() => ui.toast.classList.remove("show"), 3200);
  }

  function formatBytes(bytes) {
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  }

  function formatPercent(value) {
    return `${(Number(value) * 100).toFixed(1)}%`;
  }

  function showUploadError(message) {
    ui.uploadError.textContent = message;
    ui.uploadError.hidden = !message;
  }

  function showResultsView(view) {
    ui.resultsEmpty.hidden = view !== "empty";
    ui.resultsLoading.hidden = view !== "loading";
    ui.resultsContent.hidden = view !== "result";
  }

  function setBadge(element, text, kind) {
    element.textContent = text;
    element.className = `badge badge-${kind}`;
  }

  // ---------- Server status ----------
  async function refreshServerInfo() {
    try {
      const response = await fetch(`${API_BASE}/`, { headers: { Accept: "application/json" } });
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      const info = await response.json();
      state.online = true;
      state.serverMode = info.mode;
      if (info.mode === "demo") {
        setBadge(ui.modeBadge, "Demo mode - untrained model", "demo");
      } else {
        setBadge(ui.modeBadge, "Trained model ready", "trained");
      }
    } catch (error) {
      state.online = false;
      setBadge(ui.modeBadge, "API offline", "offline");
    }
  }

  // ---------- File selection ----------
  function validateFile(file) {
    if (!file) return "No file selected.";
    const name = file.name.toLowerCase();
    const typeOk = ALLOWED_TYPES.includes(file.type) || ALLOWED_EXTENSIONS.some((ext) => name.endsWith(ext));
    if (!typeOk) return "Unsupported file type. Upload a PNG or JPEG image.";
    if (file.size > MAX_BYTES) return `Image is too large (${formatBytes(file.size)}). Maximum size is 10 MB.`;
    if (file.size === 0) return "The selected file is empty.";
    return "";
  }

  function currentPath() {
    return ui.pathInput.value.trim();
  }

  function updateAnalyzeState() {
    ui.analyzeBtn.disabled = state.busy || (!state.file && !currentPath());
  }

  function selectFile(file) {
    const problem = validateFile(file);
    if (problem) {
      showUploadError(problem);
      return;
    }
    showUploadError("");
    if (state.previewUrl) URL.revokeObjectURL(state.previewUrl);

    state.file = file;
    state.previewUrl = URL.createObjectURL(file);
    state.previewDataUrl = null;
    ui.pathInput.value = "";
    ui.previewImg.src = state.previewUrl;
    ui.previewImg.alt = `Preview of ${file.name}`;
    ui.fileName.textContent = file.name;
    ui.fileSize.textContent = formatBytes(file.size);
    ui.previewBox.hidden = false;

    const reader = new FileReader();
    reader.onload = () => {
      if (state.file === file) state.previewDataUrl = String(reader.result || "");
    };
    reader.readAsDataURL(file);

    state.result = null;
    showResultsView("empty");
    updateAnalyzeState();
    refreshServerInfo();
  }

  function clearSelectedFile() {
    if (state.previewUrl) URL.revokeObjectURL(state.previewUrl);
    state.file = null;
    state.previewUrl = null;
    state.previewDataUrl = null;
    state.result = null;
    ui.filePicker.value = "";
    ui.previewBox.hidden = true;
    ui.previewImg.removeAttribute("src");
  }

  function clearFile() {
    clearSelectedFile();
    ui.pathInput.value = "";
    updateAnalyzeState();
    showUploadError("");
    showResultsView("empty");
  }

  // ---------- API call ----------
  async function analyze() {
    if (state.busy) return;
    const path = currentPath();
    if (!state.file && !path) {
      showUploadError("Choose a PNG or JPEG image, or type the path of an image on this computer.");
      return;
    }
    state.busy = true;
    ui.analyzeBtn.disabled = true;
    ui.analyzeBtn.querySelector(".btn-label").textContent = "Analyzing...";
    showUploadError("");
    showResultsView("loading");

    try {
      let response;
      if (state.file) {
        const form = new FormData();
        form.append("image", state.file, state.file.name);
        response = await fetch(`${API_BASE}/predict`, { method: "POST", body: form });
      } else {
        response = await fetch(`${API_BASE}/predict/path`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ path }),
        });
      }
      let payload = null;
      try {
        payload = await response.json();
      } catch (parseError) {
        payload = null;
      }
      if (!response.ok) {
        const detail = payload && payload.detail ? payload.detail : `Request failed (HTTP ${response.status}).`;
        throw new Error(typeof detail === "string" ? detail : JSON.stringify(detail));
      }
      if (!payload || !payload.prediction) throw new Error("Unexpected response from the analysis API.");

      state.result = payload;
      state.online = true;
      renderResult(payload);
      showResultsView("result");
    } catch (error) {
      const isNetwork = error instanceof TypeError;
      const message = isNetwork
        ? `Could not reach the analysis API at ${API_BASE}. Make sure the backend is running, then try again.`
        : error.message || "Analysis failed. Please try again.";
      showUploadError(message);
      showResultsView("empty");
      if (isNetwork) setBadge(ui.modeBadge, "API offline", "offline");
    } finally {
      state.busy = false;
      updateAnalyzeState();
      ui.analyzeBtn.querySelector(".btn-label").textContent = "Analyze image";
    }
  }

  // ---------- Rendering ----------
  function renderResult(data) {
    const prediction = data.prediction;
    const meta = data.meta || {};

    ui.resultMeta.textContent = `Model ${meta.model || "EfficientNetB0"} - processed in ${meta.latency_ms ?? "?"} ms`;
    if (meta.mode === "demo") {
      setBadge(ui.resultMode, "Demo mode - untrained model", "demo");
    } else {
      setBadge(ui.resultMode, "Trained model", "trained");
    }

    ui.predLabel.textContent = prediction.label;
    ui.predConfidence.textContent = formatPercent(prediction.confidence);
    ui.predConfidenceBar.style.width = `${Math.round(prediction.confidence * 100)}%`;

    ui.probList.replaceChildren();
    prediction.probabilities.forEach((item, index) => {
      const row = document.createElement("li");
      row.className = `prob-row${index === 0 ? " is-top" : ""}`;

      const name = document.createElement("span");
      name.className = "prob-name";
      name.textContent = item.label;

      const track = document.createElement("span");
      track.className = "prob-track";
      const fill = document.createElement("span");
      fill.className = "prob-fill";
      fill.style.width = `${Math.max(1, Math.round(item.probability * 100))}%`;
      track.appendChild(fill);

      const pct = document.createElement("span");
      pct.className = "prob-pct";
      pct.textContent = formatPercent(item.probability);

      row.append(name, track, pct);
      ui.probList.appendChild(row);
    });

    const gradcam = data.gradcam || {};
    if (gradcam.overlay) {
      ui.gradcamImg.src = gradcam.overlay;
      ui.gradcamImg.hidden = false;
      ui.gradcamMissing.hidden = true;
    } else {
      ui.gradcamImg.removeAttribute("src");
      ui.gradcamImg.hidden = true;
      ui.gradcamMissing.hidden = false;
    }
    ui.gradcamNote.textContent = (gradcam.region && gradcam.region.summary) ||
      "Grad-CAM highlights the image regions that most influenced this prediction.";

    const interpretation = data.interpretation || { generated_by: "unknown", text: "" };
    ui.interpretationBy.textContent = `Generated by: ${interpretation.generated_by}`;
    ui.interpretationText.textContent = interpretation.text || "";

    ui.retrievalList.replaceChildren();
    const retrieval = Array.isArray(data.retrieval) ? data.retrieval : [];
    if (!retrieval.length) {
      const empty = document.createElement("li");
      empty.className = "retrieval-item";
      empty.textContent = "No guideline passages were retrieved for this result.";
      ui.retrievalList.appendChild(empty);
    } else {
      retrieval.forEach((item) => {
        const li = document.createElement("li");
        li.className = "retrieval-item";

        const head = document.createElement("div");
        head.className = "retrieval-head";
        const titleWrap = document.createElement("div");
        const title = document.createElement("div");
        title.className = "retrieval-title";
        title.textContent = item.title;
        const source = document.createElement("div");
        source.className = "retrieval-source";
        source.textContent = item.source;
        titleWrap.append(title, source);

        const score = document.createElement("span");
        score.className = "score-chip";
        score.textContent = `similarity ${Number(item.score).toFixed(2)}`;
        head.append(titleWrap, score);

        const snippet = document.createElement("p");
        snippet.className = "retrieval-snippet";
        snippet.textContent = item.snippet;

        li.append(head, snippet);
        ui.retrievalList.appendChild(li);
      });
    }
  }

  // ---------- Dependency-free PDF report ----------
  const PDF = { width: 595.28, height: 841.89, margin: 48 };
  PDF.contentWidth = PDF.width - PDF.margin * 2;

  function latin1Bytes(text) {
    const out = new Uint8Array(text.length);
    for (let i = 0; i < text.length; i += 1) out[i] = text.charCodeAt(i) & 0xff;
    return out;
  }

  function base64ToBytes(base64) {
    const binary = window.atob(base64);
    const out = new Uint8Array(binary.length);
    for (let i = 0; i < binary.length; i += 1) out[i] = binary.charCodeAt(i);
    return out;
  }

  function pdfSafeText(value) {
    return String(value)
      .replace(/[\u2018\u2019]/g, "'")
      .replace(/[\u201c\u201d]/g, '"')
      .replace(/[\u2013\u2014]/g, "-")
      .replace(/\u2026/g, "...")
      .replace(/\u2265/g, ">=")
      .replace(/\u2264/g, "<=")
      .replace(/\u00b0/g, " deg")
      .replace(/[^\x20-\x7e\n]/g, "?");
  }

  function pdfEscape(value) {
    return pdfSafeText(value).replace(/\\/g, "\\\\").replace(/\(/g, "\\(").replace(/\)/g, "\\)");
  }

  function wrapText(text, maxChars) {
    const lines = [];
    for (const paragraph of pdfSafeText(text).replace(/\t/g, "  ").split("\n")) {
      if (!paragraph.trim()) {
        lines.push("");
        continue;
      }
      let line = "";
      for (let word of paragraph.trim().split(/\s+/)) {
        while (word.length > maxChars) {
          if (line) {
            lines.push(line);
            line = "";
          }
          lines.push(word.slice(0, maxChars));
          word = word.slice(maxChars);
        }
        if (!line) line = word;
        else if (line.length + 1 + word.length <= maxChars) line += ` ${word}`;
        else {
          lines.push(line);
          line = word;
        }
      }
      if (line) lines.push(line);
    }
    return lines;
  }

  function truncateText(text, maxChars) {
    const clean = pdfSafeText(text);
    return clean.length <= maxChars ? clean : `${clean.slice(0, maxChars - 3)}...`;
  }

  class PdfBuilder {
    constructor() {
      this.pages = [];
      this.images = []; // {data, width, height}
      this.current = null;
    }

    newPage() {
      this.current = { ops: [], imageNames: [], cursor: PDF.margin };
      this.pages.push(this.current);
      return this.current;
    }

    _bottomMargin() {
      return PDF.margin + 20;
    }

    _y(fromTop) {
      return PDF.height - fromTop;
    }

    ensureSpace(height) {
      if (!this.current || this.current.cursor + height > PDF.height - this._bottomMargin()) {
        this.newPage();
      }
    }

    addSpace(height) {
      this.current.cursor += height;
    }

    addText(text, options = {}) {
      const size = options.size || 10;
      const bold = Boolean(options.bold);
      const color = options.color || [0.1, 0.16, 0.22];
      const lineHeight = options.lineHeight || size * 1.42;
      const gapAfter = options.gapAfter || 0;
      const font = bold ? "F2" : "F1";
      const maxChars = options.maxChars || Math.floor(PDF.contentWidth / (size * 0.52));
      const lines = Array.isArray(text) ? text : wrapText(text, maxChars);

      for (const line of lines) {
        if (line === "") {
          this.current.cursor += lineHeight * 0.6;
          continue;
        }
        this.ensureSpace(lineHeight);
        const y = this._y(this.current.cursor + size);
        this.current.ops.push(
          `BT /${font} ${size} Tf ${color[0]} ${color[1]} ${color[2]} rg ` +
            `1 0 0 1 ${PDF.margin} ${y.toFixed(1)} Tm (${pdfEscape(line)}) Tj ET`
        );
        this.current.cursor += lineHeight;
      }
      this.current.cursor += gapAfter;
    }

    addHeading(text) {
      this.ensureSpace(46);
      this.addText(text, { size: 12.5, bold: true, color: [0.04, 0.24, 0.57], lineHeight: 18, gapAfter: 3 });
    }

    addRule(gapBefore = 4, gapAfter = 10) {
      this.ensureSpace(gapBefore + gapAfter + 1);
      this.current.cursor += gapBefore;
      const y = this._y(this.current.cursor);
      this.current.ops.push(
        `0.85 0.89 0.94 RG 0.8 w ${PDF.margin} ${y.toFixed(1)} m ` +
          `${(PDF.width - PDF.margin).toFixed(1)} ${y.toFixed(1)} l S`
      );
      this.current.cursor += gapAfter;
    }

    addProbabilityBar(label, fraction) {
      this.ensureSpace(19);
      const value = Math.max(0, Math.min(1, Number(fraction) || 0));
      const y = this._y(this.current.cursor + 10);
      const barX = PDF.margin + 150;
      const barW = PDF.contentWidth - 150 - 54;
      this.current.ops.push(
        `BT /F1 9.5 Tf 0.16 0.22 0.29 rg 1 0 0 1 ${PDF.margin} ${y.toFixed(1)} Tm (${pdfEscape(truncateText(label, 24))}) Tj ET`,
        `0.91 0.94 0.97 rg ${barX} ${(y - 1).toFixed(1)} ${barW.toFixed(1)} 8 re f`,
        `0.04 0.34 0.82 rg ${barX} ${(y - 1).toFixed(1)} ${Math.max(0.5, barW * value).toFixed(1)} 8 re f`,
        `BT /F1 9.5 Tf 0.16 0.22 0.29 rg 1 0 0 1 ${(PDF.width - PDF.margin - 42).toFixed(1)} ${y.toFixed(1)} Tm (${(value * 100).toFixed(1)}%) Tj ET`
      );
      this.current.cursor += 19;
    }

    addImageRow(items) {
      const box = 200;
      const gap = 20;
      const laidOut = items.map((item) => {
        const scale = Math.min(box / item.width, box / item.height);
        return {
          ...item,
          drawW: item.width * scale,
          drawH: item.height * scale,
          caption: `${item.caption} (${item.width} x ${item.height})`,
        };
      });
      const rowH = Math.max(...laidOut.map((item) => item.drawH));
      this.ensureSpace(rowH + 26);
      const totalW = laidOut.reduce((sum, item) => sum + item.drawW, 0) + gap * (laidOut.length - 1);
      let x = PDF.margin + Math.max(0, (PDF.contentWidth - totalW) / 2);
      const top = this.current.cursor;

      for (const item of laidOut) {
        const name = `Im${this.images.length + 1}`;
        this.images.push({ data: item.data, width: item.width, height: item.height });
        this.current.imageNames.push(name);
        const yBottom = this._y(top + item.drawH);
        this.current.ops.push(
          `q ${item.drawW.toFixed(1)} 0 0 ${item.drawH.toFixed(1)} ${x.toFixed(1)} ${yBottom.toFixed(1)} cm /${name} Do Q`
        );
        this.current.ops.push(
          `0.85 0.89 0.94 RG 0.6 w ${x.toFixed(1)} ${yBottom.toFixed(1)} ${item.drawW.toFixed(1)} ${item.drawH.toFixed(1)} re S`
        );
        x += item.drawW + gap;
      }
      this.current.cursor += rowH + 5;

      // Centered captions under each image.
      let capX = PDF.margin + Math.max(0, (PDF.contentWidth - totalW) / 2);
      for (const item of laidOut) {
        const capSize = 8.5;
        const approxWidth = item.caption.length * capSize * 0.48;
        const cx = capX + Math.max(0, (item.drawW - approxWidth) / 2);
        const y = this._y(this.current.cursor + capSize);
        this.current.ops.push(
          `BT /F1 ${capSize} Tf 0.35 0.42 0.49 rg 1 0 0 1 ${cx.toFixed(1)} ${y.toFixed(1)} Tm (${pdfEscape(item.caption)}) Tj ET`
        );
        capX += item.drawW + gap;
      }
      this.current.cursor += 18;
    }

    finalize() {
      const footerY = 30;
      this.pages.forEach((page, index) => {
        page.ops.push(
          `0.85 0.89 0.94 RG 0.6 w ${PDF.margin} ${footerY + 14} m ${(PDF.width - PDF.margin).toFixed(1)} ${footerY + 14} l S`,
          `BT /F1 8 Tf 0.42 0.48 0.55 rg 1 0 0 1 ${PDF.margin} ${footerY} Tm ` +
            `(Research prototype - not a medical device. Requires review by a qualified clinician.) Tj ET`,
          `BT /F1 8 Tf 0.42 0.48 0.55 rg 1 0 0 1 ${(PDF.width - PDF.margin - 48).toFixed(1)} ${footerY} Tm ` +
            `(Page ${index + 1} of ${this.pages.length}) Tj ET`
        );
      });

      const imageObjStart = 5;
      const pageObjStart = imageObjStart + this.images.length;
      const totalObjects = pageObjStart + this.pages.length * 2 - 1;
      const objects = new Array(totalObjects + 1);

      objects[1] = [`<< /Type /Catalog /Pages 2 0 R >>`];
      objects[2] = [
        `<< /Type /Pages /Kids [${this.pages.map((_, i) => `${pageObjStart + i * 2 + 1} 0 R`).join(" ")}] ` +
          `/Count ${this.pages.length} >>`,
      ];
      objects[3] = [`<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>`];
      objects[4] = [`<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>`];

      this.images.forEach((image, index) => {
        objects[imageObjStart + index] = [
          `<< /Type /XObject /Subtype /Image /Width ${image.width} /Height ${image.height} ` +
            `/ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /DCTDecode /Length ${image.data.length} >>\nstream\n`,
          image.data,
          `\nendstream`,
        ];
      });

      this.pages.forEach((page, index) => {
        const contentId = pageObjStart + index * 2;
        const pageId = contentId + 1;
        const stream = page.ops.join("\n");
        objects[contentId] = [`<< /Length ${stream.length} >>\nstream\n${stream}\nendstream`];

        const xObjectEntries = page.imageNames.map((name) => {
          const ordinal = Number(name.slice(2));
          return `/${name} ${imageObjStart + ordinal - 1} 0 R`;
        });
        const xObjects = xObjectEntries.length ? `/XObject << ${xObjectEntries.join(" ")} >>` : "";
        objects[pageId] = [
          `<< /Type /Page /Parent 2 0 R /MediaBox [0 0 ${PDF.width} ${PDF.height}] ` +
            `/Resources << /Font << /F1 3 0 R /F2 4 0 R >> ${xObjects} >> /Contents ${contentId} 0 R >>`,
        ];
      });

      const chunks = [];
      let offset = 0;
      const pushChunk = (chunk) => {
        const bytes = typeof chunk === "string" ? latin1Bytes(chunk) : chunk;
        chunks.push(bytes);
        offset += bytes.length;
      };

      pushChunk("%PDF-1.4\n");
      const offsets = new Array(totalObjects + 1).fill(0);
      for (let id = 1; id <= totalObjects; id += 1) {
        offsets[id] = offset;
        pushChunk(`${id} 0 obj\n`);
        for (const part of objects[id]) pushChunk(part);
        pushChunk("\nendobj\n");
      }

      const xrefOffset = offset;
      let xref = `xref\n0 ${totalObjects + 1}\n0000000000 65535 f \n`;
      for (let id = 1; id <= totalObjects; id += 1) {
        xref += `${String(offsets[id]).padStart(10, "0")} 00000 n \n`;
      }
      pushChunk(xref);
      pushChunk(
        `trailer\n<< /Size ${totalObjects + 1} /Root 1 0 R >>\nstartxref\n${xrefOffset}\n%%EOF\n`
      );

      const out = new Uint8Array(offset);
      let cursor = 0;
      for (const chunk of chunks) {
        out.set(chunk, cursor);
        cursor += chunk.length;
      }
      return out;
    }
  }

  function loadImageElement(src) {
    return new Promise((resolve, reject) => {
      const image = new Image();
      image.onload = () => resolve(image);
      image.onerror = () => reject(new Error("Could not load image for the report."));
      image.src = src;
    });
  }

  async function prepareJpegAsset(dataUrl) {
    const image = await loadImageElement(dataUrl);
    if (dataUrl.startsWith("data:image/jpeg")) {
      return {
        data: base64ToBytes(dataUrl.slice(dataUrl.indexOf(",") + 1)),
        width: image.naturalWidth,
        height: image.naturalHeight,
      };
    }
    const canvas = document.createElement("canvas");
    canvas.width = image.naturalWidth;
    canvas.height = image.naturalHeight;
    const context = canvas.getContext("2d");
    context.fillStyle = "#ffffff";
    context.fillRect(0, 0, canvas.width, canvas.height);
    context.drawImage(image, 0, 0);
    const jpegUrl = canvas.toDataURL("image/jpeg", 0.85);
    return {
      data: base64ToBytes(jpegUrl.slice(jpegUrl.indexOf(",") + 1)),
      width: image.naturalWidth,
      height: image.naturalHeight,
    };
  }

  async function buildReportPdf(result, previewDataUrl) {
    const assets = [];
    if (previewDataUrl) {
      try {
        assets.push({ ...(await prepareJpegAsset(previewDataUrl)), caption: "Uploaded image" });
      } catch (error) {
        // The Grad-CAM overlay below still gives the report a visual explanation.
      }
    }
    if (result.gradcam && result.gradcam.overlay) {
      assets.push({ ...(await prepareJpegAsset(result.gradcam.overlay)), caption: "Grad-CAM overlay" });
    }

    const meta = result.meta || {};
    const doc = new PdfBuilder();
    doc.newPage();

    doc.addText("Cervical Cancer Screening - AI Analysis Report", {
      size: 17,
      bold: true,
      color: [0.04, 0.24, 0.57],
      lineHeight: 22,
      gapAfter: 3,
    });
    doc.addText(
      `Generated ${new Date().toLocaleString()}  |  Model: ${meta.model || "EfficientNetB0"} ` +
        `(${meta.mode === "demo" ? "DEMO mode - untrained model" : "trained model"})  |  ` +
        `Interpretation: ${result.interpretation.generated_by}`,
      { size: 8.5, color: [0.35, 0.42, 0.49], gapAfter: 4 }
    );
    doc.addRule(2, 12);

    doc.addHeading("Prediction");
    doc.addText(`Predicted class: ${result.prediction.label}`, { size: 13.5, bold: true, gapAfter: 2 });
    doc.addText(`Confidence: ${(result.prediction.confidence * 100).toFixed(1)}%`, { size: 10.5, gapAfter: 9 });
    doc.addText("Class probabilities", { size: 10, bold: true, gapAfter: 5 });
    for (const item of result.prediction.probabilities) {
      doc.addProbabilityBar(item.label, item.probability);
    }
    doc.addSpace(8);

    if (assets.length) {
      doc.addHeading("Visual explanation (Grad-CAM)");
      doc.addImageRow(assets);
      const gradcamNote = result.gradcam && result.gradcam.region && result.gradcam.region.summary;
      if (gradcamNote) {
        doc.addText(gradcamNote, { size: 9, color: [0.24, 0.31, 0.38], gapAfter: 9 });
      }
    }

    doc.addHeading("AI interpretation");
    doc.addText(result.interpretation.text, { size: 9.5, gapAfter: 10 });

    const retrieval = Array.isArray(result.retrieval) ? result.retrieval : [];
    if (retrieval.length) {
      doc.ensureSpace(60);
      doc.addHeading("Retrieved guideline context");
      retrieval.forEach((item, index) => {
        doc.addText(`${index + 1}. ${item.title}`, { size: 9.5, bold: true, gapAfter: 1 });
        doc.addText(item.source, { size: 8.5, color: [0.35, 0.42, 0.49], gapAfter: 2 });
        doc.addText(item.snippet, { size: 9, color: [0.24, 0.31, 0.38], gapAfter: 8 });
      });
    }

    doc.ensureSpace(50);
    doc.addHeading("Disclaimer");
    doc.addText(
      meta.disclaimer ||
        "Research prototype only. Not a medical device; every output requires review by a qualified clinician.",
      { size: 9, color: [0.24, 0.31, 0.38], gapAfter: 6 }
    );

    return doc.finalize();
  }

  async function downloadReport() {
    if (!state.result) return;
    ui.downloadPdfBtn.disabled = true;
    ui.downloadPdfBtn.textContent = "Preparing report...";
    try {
      const bytes = await buildReportPdf(state.result, state.previewDataUrl);
      const blob = new Blob([bytes], { type: "application/pdf" });
      const url = URL.createObjectURL(blob);
      const stamp = new Date().toISOString().slice(0, 19).replace(/[:T]/g, "-");
      const link = document.createElement("a");
      link.href = url;
      link.download = `cervical-screening-report-${stamp}.pdf`;
      document.body.appendChild(link);
      link.click();
      link.remove();
      window.setTimeout(() => URL.revokeObjectURL(url), 4000);
      console.info(`PDF report generated: ${bytes.length} bytes`);
      showToast(`Report downloaded (${(bytes.length / 1024).toFixed(1)} KB)`);
    } catch (error) {
      console.error("PDF generation failed:", error);
      showToast(`Could not generate PDF: ${error.message || "unknown error"}`);
    } finally {
      ui.downloadPdfBtn.disabled = false;
      ui.downloadPdfBtn.textContent = "Download PDF report";
    }
  }

  // ---------- Events ----------
  ui.filePicker.addEventListener("change", (event) => {
    const file = event.target.files && event.target.files[0];
    if (file) selectFile(file);
  });

  ui.dropzone.addEventListener("click", (event) => {
    if (event.target === ui.filePicker) return;
    ui.filePicker.click();
  });

  ui.dropzone.addEventListener("keydown", (event) => {
    if (event.key === "Enter" || event.key === " ") {
      event.preventDefault();
      ui.filePicker.click();
    }
  });

  ui.pathInput.addEventListener("input", () => {
    if (currentPath() && state.file) {
      clearSelectedFile();
      showResultsView("empty");
    }
    showUploadError("");
    updateAnalyzeState();
  });

  ui.pathInput.addEventListener("keydown", (event) => {
    if (event.key === "Enter") {
      event.preventDefault();
      analyze();
    }
  });

  ui.pathBtn.addEventListener("click", analyze);

  ["dragenter", "dragover"].forEach((name) => {
    ui.dropzone.addEventListener(name, (event) => {
      event.preventDefault();
      ui.dropzone.classList.add("dragover");
    });
  });

  ["dragleave", "drop"].forEach((name) => {
    ui.dropzone.addEventListener(name, (event) => {
      event.preventDefault();
      ui.dropzone.classList.remove("dragover");
    });
  });

  ui.dropzone.addEventListener("drop", (event) => {
    const file = event.dataTransfer && event.dataTransfer.files && event.dataTransfer.files[0];
    if (file) selectFile(file);
  });

  ui.removeBtn.addEventListener("click", (event) => {
    event.preventDefault();
    clearFile();
  });

  ui.analyzeBtn.addEventListener("click", analyze);
  ui.downloadPdfBtn.addEventListener("click", downloadReport);
  ui.resetBtn.addEventListener("click", clearFile);

  // ---------- Init ----------
  updateAnalyzeState();
  showResultsView("empty");
  refreshServerInfo();
})();
