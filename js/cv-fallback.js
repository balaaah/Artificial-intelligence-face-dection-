/* Pure-JavaScript Multi-Stage Viola-Jones / Integral-Image Haar-like Cascade Detector
 * & 128-D Local Descriptor Fallback.
 * Provides genuine local computer-vision detection for "Haar Cascade" mode and graceful offline
 * operation when CDN deep-learning weights are unavailable.
 */
(function (global) {
  "use strict";

  function clamp(v, min, max) {
    return v < min ? min : v > max ? max : v;
  }

  function overlapStats(a, b) {
    const x1 = Math.max(a.x, b.x);
    const y1 = Math.max(a.y, b.y);
    const x2 = Math.min(a.x + a.width, b.x + b.width);
    const y2 = Math.min(a.y + a.height, b.y + b.height);
    const w = Math.max(0, x2 - x1);
    const h = Math.max(0, y2 - y1);
    const inter = w * h;
    if (inter <= 0) return { iou: 0, iomin: 0 };
    const areaA = a.width * a.height;
    const areaB = b.width * b.height;
    const union = areaA + areaB - inter;
    return {
      iou: union > 0 ? inter / union : 0,
      iomin: Math.min(areaA, areaB) > 0 ? inter / Math.min(areaA, areaB) : 0,
    };
  }

  function centerOverlap(a, b) {
    const acx = a.x + a.width * 0.5;
    const acy = a.y + a.height * 0.5;
    const bcx = b.x + b.width * 0.5;
    const bcy = b.y + b.height * 0.5;
    const dist = Math.hypot(acx - bcx, acy - bcy);
    const maxDim = Math.max(a.width, b.width);
    return dist < maxDim * 0.52;
  }

  function nms(boxes, iouThreshold) {
    const sorted = boxes.slice().sort((a, b) => b.score - a.score);
    const keep = [];
    for (let i = 0; i < sorted.length; i++) {
      const cand = sorted[i];
      let suppressed = false;
      for (let j = 0; j < keep.length; j++) {
        const ov = overlapStats(cand.box, keep[j].box);
        if (ov.iou > iouThreshold || ov.iomin > 0.24 || centerOverlap(cand.box, keep[j].box)) {
          suppressed = true;
          break;
        }
      }
      if (!suppressed) keep.push(cand);
    }
    return keep;
  }

  function rectSum(sat, stride, x, y, w, h) {
    const x0 = Math.max(0, x | 0);
    const y0 = Math.max(0, y | 0);
    const x1 = Math.max(x0, (x + w) | 0);
    const y1 = Math.max(y0, (y + h) | 0);
    return (
      sat[y1 * stride + x1] -
      sat[y0 * stride + x1] -
      sat[y1 * stride + x0] +
      sat[y0 * stride + x0]
    );
  }

  function rectMean(sat, stride, x, y, w, h) {
    const x0 = Math.max(0, x | 0);
    const y0 = Math.max(0, y | 0);
    const x1 = Math.max(x0 + 1, (x + w) | 0);
    const y1 = Math.max(y0 + 1, (y + h) | 0);
    const area = (x1 - x0) * (y1 - y0);
    return (
      (sat[y1 * stride + x1] -
        sat[y0 * stride + x1] -
        sat[y1 * stride + x0] +
        sat[y0 * stride + x0]) /
      area
    );
  }

  function buildIntegralTables(canvas) {
    const w = canvas.width;
    const h = canvas.height;
    const ctx = canvas.getContext("2d", { willReadFrequently: true });
    const data = ctx.getImageData(0, 0, w, h).data;
    const stride = w + 1;
    const len = (h + 1) * stride;

    const lumSat = new Float64Array(len);
    const lumSqSat = new Float64Array(len);
    const skinSat = new Float64Array(len);
    const edgeSat = new Float64Array(len);
    const crSat = new Float64Array(len);
    const gray = new Float32Array(w * h);

    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const idx = (y * w + x) * 4;
        gray[y * w + x] = 0.299 * data[idx] + 0.587 * data[idx + 1] + 0.114 * data[idx + 2];
      }
    }

    for (let y = 0; y < h; y++) {
      let rLum = 0;
      let rSq = 0;
      let rSkin = 0;
      let rEdge = 0;
      let rCr = 0;
      const ro = (y + 1) * stride;
      const po = y * stride;
      for (let x = 0; x < w; x++) {
        const idx = (y * w + x) * 4;
        const r = data[idx];
        const g = data[idx + 1];
        const b = data[idx + 2];
        const lum = gray[y * w + x];

        const cb = 128 - 0.168736 * r - 0.331264 * g + 0.5 * b;
        const cr = 128 + 0.5 * r - 0.418688 * g - 0.081312 * b;

        // Broad human skin-tone mask across light, olive, brown, and dark tones
        const isSkin =
          lum > 28 &&
          lum < 245 &&
          cb >= 77 &&
          cb <= 128 &&
          cr >= 133 &&
          cr <= 174 &&
          r >= g * 0.96 &&
          r > b
            ? 1
            : 0;

        // Horizontal Sobel-like vertical gradient (eyes, brows, nostrils, lips produce strong horizontal edges)
        const up = y > 0 ? gray[(y - 1) * w + x] : lum;
        const dn = y + 1 < h ? gray[(y + 1) * w + x] : lum;
        const vEdge = Math.abs(dn - up);

        rLum += lum;
        rSq += lum * lum;
        rSkin += isSkin;
        rEdge += vEdge;
        rCr += cr;

        lumSat[ro + x + 1] = lumSat[po + x + 1] + rLum;
        lumSqSat[ro + x + 1] = lumSqSat[po + x + 1] + rSq;
        skinSat[ro + x + 1] = skinSat[po + x + 1] + rSkin;
        edgeSat[ro + x + 1] = edgeSat[po + x + 1] + rEdge;
        crSat[ro + x + 1] = crSat[po + x + 1] + rCr;
      }
    }

    return { w, h, stride, lumSat, lumSqSat, skinSat, edgeSat, crSat };
  }

  /* 128-D L2-normalized gradient orientation + normalized intensity descriptor */
  function extractFallbackDescriptor(source, box) {
    const size = 32;
    const off = document.createElement("canvas");
    off.width = size;
    off.height = size;
    const ctx = off.getContext("2d", { willReadFrequently: true });

    const srcW = source.videoWidth || source.naturalWidth || source.width;
    const srcH = source.videoHeight || source.naturalHeight || source.height;
    const sx = clamp(box.x, 0, Math.max(0, srcW - 1));
    const sy = clamp(box.y, 0, Math.max(0, srcH - 1));
    const sw = clamp(box.width, 1, srcW - sx);
    const sh = clamp(box.height, 1, srcH - sy);
    ctx.drawImage(source, sx, sy, sw, sh, 0, 0, size, size);

    const img = ctx.getImageData(0, 0, size, size).data;
    const gray = new Float32Array(size * size);
    let mean = 0;
    for (let i = 0; i < size * size; i++) {
      const idx = i * 4;
      const g = 0.299 * img[idx] + 0.587 * img[idx + 1] + 0.114 * img[idx + 2];
      gray[i] = g;
      mean += g;
    }
    mean /= size * size;
    let std = 0;
    for (let i = 0; i < gray.length; i++) {
      const d = gray[i] - mean;
      std += d * d;
    }
    std = Math.sqrt(std / gray.length) || 1;
    for (let i = 0; i < gray.length; i++) gray[i] = (gray[i] - mean) / std;

    const vec = new Float32Array(128);
    let ptr = 0;
    const cell = 8;
    for (let gy = 0; gy < 4; gy++) {
      for (let gx = 0; gx < 4; gx++) {
        let b0 = 0, b1 = 0, b2 = 0, b3 = 0;
        for (let y = gy * cell + 1; y < (gy + 1) * cell - 1; y++) {
          for (let x = gx * cell + 1; x < (gx + 1) * cell - 1; x++) {
            const dx = gray[y * size + (x + 1)] - gray[y * size + (x - 1)];
            const dy = gray[(y + 1) * size + x] - gray[(y - 1) * size + x];
            const mag = Math.hypot(dx, dy);
            let ang = Math.atan2(dy, dx);
            if (ang < 0) ang += Math.PI;
            const bin = Math.min(3, Math.floor((ang / Math.PI) * 4));
            if (bin === 0) b0 += mag;
            else if (bin === 1) b1 += mag;
            else if (bin === 2) b2 += mag;
            else b3 += mag;
          }
        }
        vec[ptr++] = b0;
        vec[ptr++] = b1;
        vec[ptr++] = b2;
        vec[ptr++] = b3;
      }
    }
    for (let py = 0; py < 8; py++) {
      for (let px = 0; px < 8; px++) {
        let sum = 0;
        for (let y = py * 4; y < (py + 1) * 4; y++) {
          for (let x = px * 4; x < (px + 1) * 4; x++) sum += gray[y * size + x];
        }
        vec[ptr++] = sum / 16;
      }
    }
    let norm = 0;
    for (let i = 0; i < vec.length; i++) norm += vec[i] * vec[i];
    norm = Math.sqrt(norm) || 1;
    for (let i = 0; i < vec.length; i++) vec[i] /= norm;
    return Array.from(vec);
  }

  function detectHaarFaces(source, minConfidence) {
    const srcW = source.videoWidth || source.naturalWidth || source.width;
    const srcH = source.videoHeight || source.naturalHeight || source.height;
    if (!srcW || !srcH) return [];

    const maxDim = 320;
    const scale = Math.min(1, maxDim / Math.max(srcW, srcH));
    const w = Math.max(64, Math.round(srcW * scale));
    const h = Math.max(64, Math.round(srcH * scale));

    const off = document.createElement("canvas");
    off.width = w;
    off.height = h;
    const ctx = off.getContext("2d", { willReadFrequently: true });
    ctx.drawImage(source, 0, 0, w, h);

    const { stride, lumSat, lumSqSat, skinSat, edgeSat, crSat } = buildIntegralTables(off);
    const minSize = Math.max(30, Math.round(Math.min(w, h) * 0.14));
    const maxSize = Math.round(Math.min(w, h) * 0.74);
    const candidates = [];

    for (let s = minSize; s <= maxSize; s = Math.round(s * 1.12)) {
      const sh = Math.round(s * 1.16);
      if (sh >= h) continue;
      const step = Math.max(4, Math.round(s * 0.08));

      for (let y = 0; y + sh <= h; y += step) {
        for (let x = 0; x + s <= w; x += step) {
          // STAGE 0: Inner face oval skin ratio must be high (rejects walls, clothing, backgrounds)
          const innerSkin = rectMean(skinSat, stride, x + s * 0.18, y + sh * 0.14, s * 0.64, sh * 0.72);
          if (innerSkin < 0.56) continue;

          // Skin should be concentrated inside face rather than filling an entire uniform flat wall/shirt
          const topMarginSkin = rectMean(skinSat, stride, x + s * 0.18, Math.max(0, y - sh * 0.08), s * 0.64, Math.max(3, sh * 0.12));
          if (topMarginSkin > 0.88 && innerSkin > 0.92) continue;

          const mean = rectMean(lumSat, stride, x + s * 0.1, y + sh * 0.1, s * 0.8, sh * 0.8);
          const meanSq = rectMean(lumSqSat, stride, x + s * 0.1, y + sh * 0.1, s * 0.8, sh * 0.8);
          const std = Math.sqrt(Math.max(0, meanSq - mean * mean));
          if (std < 22) continue;

          // STAGE 1: Both eye sockets must be distinctly darker than cheek band AND forehead band
          const forehead = rectMean(lumSat, stride, x + s * 0.24, y + sh * 0.10, s * 0.52, sh * 0.16);
          const leftEye = rectMean(lumSat, stride, x + s * 0.14, y + sh * 0.28, s * 0.26, sh * 0.16);
          const noseBridge = rectMean(lumSat, stride, x + s * 0.41, y + sh * 0.28, s * 0.18, sh * 0.18);
          const rightEye = rectMean(lumSat, stride, x + s * 0.60, y + sh * 0.28, s * 0.26, sh * 0.16);
          const leftCheek = rectMean(lumSat, stride, x + s * 0.14, y + sh * 0.47, s * 0.26, sh * 0.16);
          const rightCheek = rectMean(lumSat, stride, x + s * 0.60, y + sh * 0.47, s * 0.26, sh * 0.16);
          const cheeks = (leftCheek + rightCheek) * 0.5;
          const eyeAvg = (leftEye + rightEye) * 0.5;

          const lEyeDrop = (leftCheek - leftEye) / std;
          const rEyeDrop = (rightCheek - rightEye) / std;
          const fEyeDrop = (forehead - eyeAvg) / std;
          const noseLift = (noseBridge - eyeAvg) / std;

          // Strict Viola-Jones eye-pair gate
          if (lEyeDrop < 0.08 || rEyeDrop < 0.08) continue;
          if (fEyeDrop < 0.04) continue;
          if (noseLift < -0.04) continue;

          // STAGE 2: Horizontal edge energy concentrated in eyes + mouth relative to forehead/cheeks
          const eyeEdge = rectMean(edgeSat, stride, x + s * 0.14, y + sh * 0.26, s * 0.72, sh * 0.18);
          const mouthEdge = rectMean(edgeSat, stride, x + s * 0.26, y + sh * 0.65, s * 0.48, sh * 0.16);
          const cheekEdge = rectMean(edgeSat, stride, x + s * 0.20, y + sh * 0.46, s * 0.60, sh * 0.14);
          if (eyeEdge < 7.5 || mouthEdge < 6.0) continue;
          const edgeRatio = (eyeEdge + mouthEdge * 0.8) / Math.max(4.5, cheekEdge * 2.0);
          if (edgeRatio < 0.88) continue;

          // STAGE 3: Bilateral symmetry check across inner face halves
          const leftHalf = rectMean(lumSat, stride, x + s * 0.14, y + sh * 0.18, s * 0.34, sh * 0.64);
          const rightHalf = rectMean(lumSat, stride, x + s * 0.52, y + sh * 0.18, s * 0.34, sh * 0.64);
          const symDiff = Math.abs(leftHalf - rightHalf) / std;
          if (symDiff > 0.78) continue;

          // STAGE 4: Mouth red-chrominance (Cr) slightly higher than cheeks or chin
          const mouthCr = rectMean(crSat, stride, x + s * 0.30, y + sh * 0.67, s * 0.40, sh * 0.13);
          const cheekCr = rectMean(crSat, stride, x + s * 0.16, y + sh * 0.48, s * 0.68, sh * 0.14);
          const lipSignal = clamp((mouthCr - cheekCr + 1.5) / 8.0, 0, 1);

          // STAGE 5: Hair/top-of-head contrast relative to forehead (helps center box precisely on head!)
          const aboveHead = rectMean(lumSat, stride, x + s * 0.20, Math.max(0, y - sh * 0.03), s * 0.60, Math.max(3, sh * 0.14));
          const hairContrast = clamp((forehead - aboveHead) / (std * 1.6), -0.15, 0.85);

          // Calibrated confidence score (typical real frontal face: 0.58 - 0.90)
          const rawScore =
            0.24 * clamp((lEyeDrop + rEyeDrop) * 0.75, 0, 1) +
            0.14 * clamp(fEyeDrop * 1.1, 0, 1) +
            0.14 * clamp(noseLift * 1.2 + 0.2, 0, 1) +
            0.18 * clamp((edgeRatio - 0.8) * 0.85, 0, 1) +
            0.14 * clamp(1 - symDiff, 0, 1) +
            0.10 * clamp(innerSkin, 0, 1) +
            0.08 * lipSignal +
            0.10 * Math.max(0, hairContrast);

          const score = clamp(0.28 + rawScore * 0.68, 0, 0.93);
          const threshold = clamp(Math.max(0.66, (minConfidence || 0.5) * 1.15), 0.58, 0.88);
          if (score >= threshold) {
            candidates.push({
              box: {
                x: x / scale,
                y: y / scale,
                width: s / scale,
                height: sh / scale,
              },
              score,
            });
          }
        }
      }
    }

    const kept = nms(candidates, 0.18).slice(0, 8);
    return kept.map((det) => {
      const b = {
        x: clamp(det.box.x, 0, srcW - 1),
        y: clamp(det.box.y, 0, srcH - 1),
        width: clamp(det.box.width, 1, srcW - clamp(det.box.x, 0, srcW - 1)),
        height: clamp(det.box.height, 1, srcH - clamp(det.box.y, 0, srcH - 1)),
      };
      return {
        box: b,
        score: det.score,
        landmarks: null,
        expressions: null,
        descriptor: extractFallbackDescriptor(source, b),
        engine: "haar-js",
      };
    });
  }

  global.CVFallback = {
    detectHaarFaces,
    extractFallbackDescriptor,
  };
})(window);
