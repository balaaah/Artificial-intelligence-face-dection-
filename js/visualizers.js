/* FaceVision AI Canvas Visualizers:
 * 1. High-DPI detection overlay (corner reticles, 68-point facial landmark contours, mirror-safe label pills)
 * 2. 1:1 Embedding signature comparison strip (64-D heatmap + absolute delta)
 * 3. Interactive ArcFace Unit Hypersphere & Additive Angular Margin cos(theta + m) visualizer
 */
(function (global) {
  "use strict";

  const LANDMARK_CONTOURS = [
    { start: 0, end: 16, close: false }, // Jawline
    { start: 17, end: 21, close: false }, // Left brow
    { start: 22, end: 26, close: false }, // Right brow
    { start: 27, end: 30, close: false }, // Nose bridge
    { start: 31, end: 35, close: false }, // Lower nose
    { start: 36, end: 41, close: true }, // Left eye
    { start: 42, end: 47, close: true }, // Right eye
    { start: 48, end: 59, close: true }, // Outer lips
    { start: 60, end: 67, close: true }, // Inner lips
  ];

  function drawRoundedRect(ctx, x, y, w, h, r) {
    const radius = Math.min(r, w / 2, h / 2);
    ctx.beginPath();
    ctx.moveTo(x + radius, y);
    ctx.arcTo(x + w, y, x + w, y + h, radius);
    ctx.arcTo(x + w, y + h, x, y + h, radius);
    ctx.arcTo(x, y + h, x, y, radius);
    ctx.arcTo(x, y, x + w, y, radius);
    ctx.closePath();
  }

  function drawDetections(canvas, sourceW, sourceH, detections, options = {}) {
    if (!canvas || !sourceW || !sourceH) return;
    if (canvas.width !== sourceW || canvas.height !== sourceH) {
      canvas.width = sourceW;
      canvas.height = sourceH;
    }

    const ctx = canvas.getContext("2d");
    ctx.clearRect(0, 0, sourceW, sourceH);

    const {
      showBoxes = true,
      showLabels = true,
      showLandmarks = true,
      showConfidence = true,
      showExpressions = false,
      hasGallery = false,
      mirrored = false,
    } = options;

    const unit = Math.max(1, Math.min(sourceW, sourceH) / 560);
    const mapX = (x) => (mirrored ? sourceW - x : x);

    detections.forEach((item, index) => {
      const b = item.box;
      const x = mirrored ? sourceW - (b.x + b.width) : b.x;
      const y = b.y;
      const w = b.width;
      const h = b.height;

      const isKnown = item.match && item.match.matched;
      const strokeColor = isKnown ? "#10b981" : hasGallery ? "#f59e0b" : "#38bdf8";
      const softFill = isKnown
        ? "rgba(16, 185, 129, 0.08)"
        : hasGallery
        ? "rgba(245, 158, 11, 0.07)"
        : "rgba(56, 189, 248, 0.07)";

      // Bounding box with high-precision corner reticles
      if (showBoxes) {
        ctx.fillStyle = softFill;
        ctx.fillRect(x, y, w, h);

        ctx.strokeStyle = strokeColor;
        ctx.globalAlpha = 0.45;
        ctx.lineWidth = 1.4 * unit;
        ctx.strokeRect(x, y, w, h);
        ctx.globalAlpha = 1;

        const corner = Math.max(12 * unit, Math.min(w, h) * 0.2);
        ctx.lineWidth = 3 * unit;
        ctx.lineCap = "round";
        ctx.beginPath();
        // Top-left
        ctx.moveTo(x, y + corner);
        ctx.lineTo(x, y);
        ctx.lineTo(x + corner, y);
        // Top-right
        ctx.moveTo(x + w - corner, y);
        ctx.lineTo(x + w, y);
        ctx.lineTo(x + w, y + corner);
        // Bottom-right
        ctx.moveTo(x + w, y + h - corner);
        ctx.lineTo(x + w, y + h);
        ctx.lineTo(x + w - corner, y + h);
        // Bottom-left
        ctx.moveTo(x + corner, y + h);
        ctx.lineTo(x, y + h);
        ctx.lineTo(x, y + h - corner);
        ctx.stroke();
      }

      // 68-point facial landmarks
      if (showLandmarks && item.landmarks && item.landmarks.length >= 68) {
        ctx.strokeStyle = "rgba(224, 242, 254, 0.58)";
        ctx.lineWidth = 1.15 * unit;
        for (const c of LANDMARK_CONTOURS) {
          ctx.beginPath();
          for (let i = c.start; i <= c.end; i++) {
            const p = item.landmarks[i];
            const px = mapX(p.x);
            if (i === c.start) ctx.moveTo(px, p.y);
            else ctx.lineTo(px, p.y);
          }
          if (c.close) ctx.closePath();
          ctx.stroke();
        }
        ctx.fillStyle = isKnown ? "#6ee7b7" : "#7dd3fc";
        const ptR = Math.max(1.5, 1.8 * unit);
        for (const p of item.landmarks) {
          ctx.beginPath();
          ctx.arc(mapX(p.x), p.y, ptR, 0, Math.PI * 2);
          ctx.fill();
        }
      }

      // Mirror-safe floating label pill
      if (showLabels || showConfidence || showExpressions) {
        const parts = [];
        if (showLabels) {
          if (isKnown) parts.push(item.match.identity.name);
          else if (hasGallery) parts.push("Unknown");
          else parts.push(`Face #${index + 1}`);
        }
        if (showConfidence) {
          if (isKnown) parts.push(`${Math.round(item.match.similarity * 100)}%`);
          else parts.push(`${Math.round(item.score * 100)}%`);
        }
        if (showExpressions && item.expressions) {
          parts.push(item.expressions.label);
        }

        const labelText = parts.join(" · ");
        if (labelText) {
          const fontSize = Math.max(12, Math.round(13 * unit));
          ctx.font = `600 ${fontSize}px Inter, system-ui, sans-serif`;
          const textW = ctx.measureText(labelText).width;
          const padX = 8 * unit;
          const pillH = fontSize + 10 * unit;
          const pillW = textW + padX * 2;

          let pillX = Math.max(4, Math.min(sourceW - pillW - 4, x));
          let pillY = y - pillH - 6 * unit;
          if (pillY < 4) pillY = Math.min(sourceH - pillH - 4, y + 6 * unit);

          ctx.fillStyle = "rgba(9, 13, 24, 0.88)";
          drawRoundedRect(ctx, pillX, pillY, pillW, pillH, 6 * unit);
          ctx.fill();

          ctx.strokeStyle = strokeColor;
          ctx.lineWidth = 1.4 * unit;
          ctx.stroke();

          ctx.fillStyle = "#f8fafc";
          ctx.textBaseline = "middle";
          ctx.fillText(labelText, pillX + padX, pillY + pillH / 2 + 0.5);
        }
      }
    });
  }

  function valueToColor(v) {
    // Map normalized embedding value in roughly [-0.35, 0.35] to diverging cyan -> slate -> emerald/amber
    const t = Math.max(-1, Math.min(1, v * 3.2));
    if (t >= 0) {
      const r = Math.round(30 + (16 - 30) * t);
      const g = Math.round(41 + (185 - 41) * t);
      const b = Math.round(59 + (129 - 59) * t);
      return `rgb(${r},${g},${b})`;
    }
    const u = -t;
    const r = Math.round(30 + (56 - 30) * u);
    const g = Math.round(41 + (189 - 41) * u);
    const b = Math.round(59 + (248 - 59) * u);
    return `rgb(${r},${g},${b})`;
  }

  function drawEmbeddingComparison(canvas, vecA, vecB) {
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    const w = canvas.width;
    const h = canvas.height;
    ctx.clearRect(0, 0, w, h);

    const isDark = document.documentElement.getAttribute("data-theme") !== "light";
    ctx.fillStyle = isDark ? "#0b1220" : "#eef2f7";
    ctx.fillRect(0, 0, w, h);

    if (!vecA && !vecB) {
      ctx.fillStyle = isDark ? "#64748b" : "#475569";
      ctx.font = "500 13px Inter, system-ui, sans-serif";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText("Load Face A and Face B above to visualize 64-D embedding alignment", w / 2, h / 2);
      ctx.textAlign = "left";
      return;
    }

    const dims = 64;
    const padL = 56;
    const padR = 14;
    const padY = 14;
    const usableW = w - padL - padR;
    const cellW = usableW / dims;
    const rowH = 26;
    const gap = 8;

    const labels = [
      { name: "Face A", vec: vecA, y: padY },
      { name: "Face B", vec: vecB, y: padY + rowH + gap },
    ];

    ctx.font = "600 11px JetBrains Mono, monospace";
    ctx.textBaseline = "middle";
    for (const row of labels) {
      ctx.fillStyle = isDark ? "#a8b3cf" : "#334155";
      ctx.fillText(row.name, 10, row.y + rowH / 2);
      for (let i = 0; i < dims; i++) {
        const val = row.vec ? row.vec[i] || 0 : 0;
        ctx.fillStyle = row.vec ? valueToColor(val) : isDark ? "#1e293b" : "#cbd5e1";
        ctx.fillRect(padL + i * cellW, row.y, Math.max(1, cellW - 1.5), rowH);
      }
    }

    // Delta bar row
    const dy = padY + (rowH + gap) * 2;
    ctx.fillStyle = isDark ? "#7684a6" : "#64748b";
    ctx.fillText("Delta", 10, dy + 12);
    for (let i = 0; i < dims; i++) {
      if (!vecA || !vecB) {
        ctx.fillStyle = isDark ? "#1e293b" : "#cbd5e1";
      } else {
        const diff = Math.min(1, Math.abs((vecA[i] || 0) - (vecB[i] || 0)) * 3.8);
        const r = Math.round(16 + (244 - 16) * diff);
        const g = Math.round(185 + (63 - 185) * diff);
        const b = Math.round(129 + (94 - 129) * diff);
        ctx.fillStyle = `rgb(${r},${g},${b})`;
      }
      ctx.fillRect(padL + i * cellW, dy + 4, Math.max(1, cellW - 1.5), 14);
    }
  }

  function drawArcFaceDiagram(canvas, thetaDeg, marginRad, scale) {
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    const dpr = window.devicePixelRatio || 1;
    const rect = canvas.getBoundingClientRect();
    const cssW = Math.max(320, rect.width || 620);
    const cssH = Math.max(260, rect.height || 310);
    if (canvas.width !== Math.round(cssW * dpr) || canvas.height !== Math.round(cssH * dpr)) {
      canvas.width = Math.round(cssW * dpr);
      canvas.height = Math.round(cssH * dpr);
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    const isDark = document.documentElement.getAttribute("data-theme") !== "light";
    ctx.clearRect(0, 0, cssW, cssH);
    ctx.fillStyle = isDark ? "#0b1220" : "#f1f5f9";
    ctx.fillRect(0, 0, cssW, cssH);

    // Left: Unit hypersphere cross-section
    const cx = cssW * 0.31;
    const cy = cssH * 0.56;
    const R = Math.min(cssW * 0.22, cssH * 0.36);

    const thetaRad = (thetaDeg * Math.PI) / 180;
    const thetaPlusM = thetaRad + marginRad;

    // Class weight W_y points straight up (-90 deg)
    const wyAngle = -Math.PI / 2;
    const xAngle = wyAngle + thetaRad;
    const mAngle = wyAngle + thetaPlusM;
    const wjAngle = wyAngle + (108 * Math.PI) / 180; // impostor class W_j

    // Grid circle
    ctx.strokeStyle = isDark ? "#23304d" : "#cbd5e1";
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.arc(cx, cy, R, 0, Math.PI * 2);
    ctx.stroke();

    // Margin wedge theta -> theta + m
    ctx.fillStyle = "rgba(245, 158, 11, 0.18)";
    ctx.beginPath();
    ctx.moveTo(cx, cy);
    ctx.arc(cx, cy, R, xAngle, mAngle);
    ctx.closePath();
    ctx.fill();

    // Theta wedge W_y -> x
    ctx.fillStyle = "rgba(56, 189, 248, 0.15)";
    ctx.beginPath();
    ctx.moveTo(cx, cy);
    ctx.arc(cx, cy, R * 0.65, wyAngle, xAngle);
    ctx.closePath();
    ctx.fill();

    function drawVec(angle, color, label, dashed) {
      const ex = cx + Math.cos(angle) * R;
      const ey = cy + Math.sin(angle) * R;
      ctx.save();
      ctx.strokeStyle = color;
      ctx.lineWidth = 2.4;
      if (dashed) ctx.setLineDash([5, 4]);
      ctx.beginPath();
      ctx.moveTo(cx, cy);
      ctx.lineTo(ex, ey);
      ctx.stroke();
      ctx.setLineDash([]);

      ctx.fillStyle = color;
      ctx.beginPath();
      ctx.arc(ex, ey, 4.5, 0, Math.PI * 2);
      ctx.fill();

      const lx = cx + Math.cos(angle) * (R + 18);
      const ly = cy + Math.sin(angle) * (R + 18);
      ctx.font = "600 11px JetBrains Mono, monospace";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(label, lx, ly);
      ctx.restore();
    }

    drawVec(wyAngle, "#10b981", "W_y", false);
    drawVec(wjAngle, "#a78bfa", "W_j", false);
    drawVec(xAngle, "#38bdf8", "x", false);
    if (marginRad > 0.01) {
      drawVec(mAngle, "#f59e0b", "θ+m", true);
    }

    ctx.fillStyle = isDark ? "#7684a6" : "#475569";
    ctx.font = "600 11px Inter, system-ui, sans-serif";
    ctx.textAlign = "center";
    ctx.fillText("L2-Normalized Unit Circle", cx, 22);

    // Right: Logit comparison bars (Softmax vs ArcFace)
    const rx = cssW * 0.58;
    const rw = cssW * 0.36;
    const cosT = Math.cos(thetaRad);
    const cosTM = Math.cos(Math.min(Math.PI, thetaPlusM));
    const cosImp = Math.cos((108 * Math.PI) / 180 - thetaRad);

    const logitSoft = scale * cosT;
    const logitArc = scale * cosTM;
    const logitImp = scale * cosImp;

    const maxAbs = Math.max(scale, 1);
    ctx.textAlign = "left";
    ctx.fillStyle = isDark ? "#eef2ff" : "#0f172a";
    ctx.font = "600 12px Inter, system-ui, sans-serif";
    ctx.fillText("Target vs Impostor Logits", rx, 30);

    const bars = [
      { label: "Softmax: s·cos(θ)", val: logitSoft, color: "#38bdf8", y: 66 },
      { label: "ArcFace: s·cos(θ+m)", val: logitArc, color: "#f59e0b", y: 128 },
      { label: "Impostor: s·cos(θ_j)", val: logitImp, color: "#a78bfa", y: 190 },
    ];

    for (const bar of bars) {
      ctx.fillStyle = isDark ? "#a8b3cf" : "#334155";
      ctx.font = "500 11px JetBrains Mono, monospace";
      ctx.fillText(`${bar.label} = ${bar.val.toFixed(1)}`, rx, bar.y);

      const trackY = bar.y + 10;
      const trackH = 20;
      ctx.fillStyle = isDark ? "#131c31" : "#e2e8f0";
      drawRoundedRect(ctx, rx, trackY, rw, trackH, 5);
      ctx.fill();

      // Zero marker at center
      const zeroX = rx + rw / 2;
      const frac = bar.val / maxAbs;
      const barW = Math.abs(frac) * (rw / 2);
      const bx = frac >= 0 ? zeroX : zeroX - barW;
      ctx.fillStyle = bar.color;
      drawRoundedRect(ctx, bx, trackY, Math.max(2, barW), trackH, 4);
      ctx.fill();

      ctx.strokeStyle = isDark ? "#475569" : "#64748b";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(zeroX, trackY - 3);
      ctx.lineTo(zeroX, trackY + trackH + 3);
      ctx.stroke();
    }

    // Probability readout
    const eArc = Math.exp(logitArc);
    const eSoft = Math.exp(logitSoft);
    const eImp = Math.exp(logitImp);
    const pSoft = eSoft / (eSoft + eImp);
    const pArc = eArc / (eArc + eImp);

    ctx.fillStyle = isDark ? "#a8b3cf" : "#475569";
    ctx.font = "500 11px JetBrains Mono, monospace";
    ctx.fillText(`P_softmax(y) = ${(pSoft * 100).toFixed(1)}%`, rx, 252);
    ctx.fillStyle = "#f59e0b";
    ctx.fillText(`P_arcface(y) = ${(pArc * 100).toFixed(1)}%`, rx, 272);
    ctx.fillStyle = isDark ? "#7684a6" : "#64748b";
    ctx.font = "400 10px Inter, system-ui, sans-serif";
    ctx.fillText("Stronger margin penalty forces θ tighter around W_y.", rx, 294);
  }

  global.FaceVisualizers = {
    drawDetections,
    drawEmbeddingComparison,
    drawArcFaceDiagram,
  };
})(window);
