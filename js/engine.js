/* Unified FaceVision AI Inference Engine.
 * - Primary Deep Learning Engine: @vladmandic/face-api (pre-trained SSD MobileNet v1, TinyFaceDetector CNN,
 *   68-Point FaceLandmarkNet, FaceExpressionNet, and 128-D ResNet-34 FaceRecognitionNet metric embeddings)
 * - Classical Haar Mode / Offline Fallback: CVFallback (Integral-Image Haar-like cascade + 128-D local descriptor)
 * - Recognition math: L2-normalized Cosine Similarity, Euclidean (L2) Distance, and Angular Separation (theta).
 */
(function (global) {
  "use strict";

  const CDN_SCRIPT_URLS = [
    "https://cdn.jsdelivr.net/npm/@vladmandic/face-api@1.7.14/dist/face-api.js",
    "https://unpkg.com/@vladmandic/face-api@1.7.14/dist/face-api.js",
  ];

  const MODEL_BASE_URLS = [
    "https://cdn.jsdelivr.net/npm/@vladmandic/face-api@1.7.14/model/",
    "https://unpkg.com/@vladmandic/face-api@1.7.14/model/",
  ];

  const state = {
    dlReady: false,
    loading: false,
    error: null,
    activeModelBase: null,
    loadedModels: {
      ssd: false,
      tiny: false,
      landmarks: false,
      recognition: false,
      expressions: false,
    },
  };

  function loadScript(src, timeoutMs = 12000) {
    return new Promise((resolve, reject) => {
      const existing = document.querySelector(`script[src="${src}"]`);
      if (existing && global.faceapi) {
        resolve();
        return;
      }
      const script = document.createElement("script");
      script.src = src;
      script.async = true;
      script.crossOrigin = "anonymous";
      const timer = setTimeout(() => {
        script.remove();
        reject(new Error(`Timeout loading ${src}`));
      }, timeoutMs);
      script.onload = () => {
        clearTimeout(timer);
        if (global.faceapi) resolve();
        else reject(new Error("faceapi global not found after script load"));
      };
      script.onerror = () => {
        clearTimeout(timer);
        script.remove();
        reject(new Error(`Failed to load ${src}`));
      };
      document.head.appendChild(script);
    });
  }

  async function initDeepLearning(onProgress) {
    if (state.dlReady) return true;
    if (state.loading) return false;
    state.loading = true;
    state.error = null;

    try {
      if (!global.faceapi) {
        let loaded = false;
        for (const url of CDN_SCRIPT_URLS) {
          try {
            if (onProgress) onProgress("Loading deep learning runtime…");
            await loadScript(url);
            loaded = true;
            break;
          } catch (err) {
            console.warn("CDN runtime attempt failed:", err.message);
          }
        }
        if (!loaded) {
          throw new Error("Could not load face-api runtime from CDN (offline or blocked).");
        }
      }

      const fa = global.faceapi;
      let modelLoaded = false;
      for (const base of MODEL_BASE_URLS) {
        try {
          if (onProgress) onProgress("Loading SSD MobileNet v1 weights…");
          await fa.nets.ssdMobilenetv1.loadFromUri(base);
          state.loadedModels.ssd = true;

          if (onProgress) onProgress("Loading Tiny CNN detector…");
          await fa.nets.tinyFaceDetector.loadFromUri(base);
          state.loadedModels.tiny = true;

          if (onProgress) onProgress("Loading 68-point landmarks & 128-D ResNet…");
          await Promise.all([
            fa.nets.faceLandmark68Net.loadFromUri(base).then(() => (state.loadedModels.landmarks = true)),
            fa.nets.faceRecognitionNet.loadFromUri(base).then(() => (state.loadedModels.recognition = true)),
            fa.nets.faceExpressionNet
              .loadFromUri(base)
              .then(() => (state.loadedModels.expressions = true))
              .catch(() => false),
          ]);

          state.activeModelBase = base;
          modelLoaded = true;
          break;
        } catch (err) {
          console.warn("Model base failed:", base, err.message);
        }
      }

      if (!modelLoaded) {
        throw new Error("Failed to download pre-trained model weights.");
      }

      state.dlReady = true;
      state.loading = false;
      if (onProgress) onProgress("Deep learning models ready");
      return true;
    } catch (err) {
      state.dlReady = false;
      state.loading = false;
      state.error = err.message || String(err);
      if (onProgress) onProgress("Offline Haar fallback active");
      return false;
    }
  }

  /* Math helpers for embedding vectors */
  function l2Normalize(vec) {
    let norm = 0;
    for (let i = 0; i < vec.length; i++) norm += vec[i] * vec[i];
    norm = Math.sqrt(norm) || 1;
    const out = new Array(vec.length);
    for (let i = 0; i < vec.length; i++) out[i] = vec[i] / norm;
    return out;
  }

  function euclideanDistance(a, b) {
    const len = Math.min(a.length, b.length);
    let sum = 0;
    for (let i = 0; i < len; i++) {
      const d = a[i] - b[i];
      sum += d * d;
    }
    return Math.sqrt(sum);
  }

  function cosineSimilarity(a, b) {
    const len = Math.min(a.length, b.length);
    let dot = 0;
    let na = 0;
    let nb = 0;
    for (let i = 0; i < len; i++) {
      dot += a[i] * b[i];
      na += a[i] * a[i];
      nb += b[i] * b[i];
    }
    const denom = Math.sqrt(na) * Math.sqrt(nb);
    if (!denom) return 0;
    return Math.max(-1, Math.min(1, dot / denom));
  }

  /* Map raw ResNet-34 Euclidean distance (~0.0–1.0) into intuitive [0..1] similarity score when needed,
     or compare unit-normalized cosine directly. ResNet-34 embeddings in face-api have:
     - Same person typically: L2 distance < 0.55 (raw cosine similarity on unnormalized vectors ~0.88–0.98)
     - Different person typically: L2 distance > 0.60
     Using an RBF-like calibrated similarity alongside raw L2 & angle makes thresholds crystal clear. */
  function compareEmbeddings(vecA, vecB, metricSpace) {
    if (!vecA || !vecB || vecA.length === 0 || vecB.length === 0) {
      return { l2: 1, cosine: 0, score: 0, angleDeg: 90 };
    }
    const l2 = euclideanDistance(vecA, vecB);
    const cos = cosineSimilarity(vecA, vecB);
    const angleDeg = (Math.acos(Math.max(-1, Math.min(1, cos))) * 180) / Math.PI;

    let score;
    if (metricSpace === "haar-js") {
      score = Math.max(0, Math.min(1, (cos + 0.1) / 1.1));
    } else {
      // Calibrated ResNet-34 face similarity: L2=0.0 -> 1.0, L2=0.50 -> 0.69, L2=0.60 -> 0.60, L2=0.90 -> 0.35
      score = Math.max(0, Math.min(1, Math.exp(-0.85 * l2 * l2 * 1.65)));
      // Smooth blend with cosine so very close matches hit ~95%+
      score = Math.max(0, Math.min(1, 0.72 * score + 0.28 * Math.max(0, cos)));
    }
    return { l2, cosine: cos, score, angleDeg };
  }

  function averageEmbeddings(vectors) {
    if (!vectors || vectors.length === 0) return [];
    const dim = vectors[0].length;
    const avg = new Array(dim).fill(0);
    for (const v of vectors) {
      for (let i = 0; i < dim; i++) avg[i] += v[i] || 0;
    }
    for (let i = 0; i < dim; i++) avg[i] /= vectors.length;
    return avg;
  }

  function topExpression(exprObj) {
    if (!exprObj) return null;
    let bestKey = null;
    let bestVal = -1;
    for (const [k, v] of Object.entries(exprObj)) {
      if (v > bestVal) {
        bestVal = v;
        bestKey = k;
      }
    }
    return bestKey ? { label: bestKey, score: bestVal } : null;
  }

  /* Run face detection + optional landmark/expression/embedding extraction */
  async function detectFaces(source, options = {}) {
    const {
      detector = "ssd",
      minConfidence = 0.5,
      withExpressions = false,
    } = options;

    const t0 = performance.now();
    let results = [];
    let activeEngine = detector;

    // 1. Haar Cascade mode (or fallback when DL is unavailable)
    if (detector === "haar" || !state.dlReady) {
      const haarHits = global.CVFallback.detectHaarFaces(source, minConfidence);
      activeEngine = state.dlReady && detector === "haar" ? "haar-js" : "haar-fallback";

      // If DL recognition net IS loaded in Haar mode, compute real 128-D ResNet embeddings on cropped boxes!
      if (state.dlReady && state.loadedModels.recognition && haarHits.length > 0) {
        for (const hit of haarHits) {
          try {
            const crop = cropToCanvas(source, hit.box, 160, 0.2);
            const desc = await global.faceapi.computeFaceDescriptor(crop);
            if (desc && desc.length) {
              hit.descriptor = Array.from(desc);
              hit.descriptorType = "resnet-128d";
            }
          } catch {
            hit.descriptorType = "haar-128d";
          }
        }
      } else {
        for (const hit of haarHits) hit.descriptorType = "haar-128d";
      }

      return {
        faces: haarHits,
        elapsedMs: Math.round(performance.now() - t0),
        engineUsed: activeEngine,
        dlReady: state.dlReady,
      };
    }

    // 2. Deep learning path via @vladmandic/face-api
    const fa = global.faceapi;
    const detectorOpts =
      detector === "tiny"
        ? new fa.TinyFaceDetectorOptions({ inputSize: 416, scoreThreshold: minConfidence })
        : new fa.SsdMobilenetv1Options({ minConfidence, maxResults: 30 });

    let chain = fa.detectAllFaces(source, detectorOpts).withFaceLandmarks();
    if (withExpressions && state.loadedModels.expressions) {
      chain = chain.withFaceExpressions();
    }
    chain = chain.withFaceDescriptors();

    const raw = await chain;
    results = raw.map((item) => {
      const b = item.detection.box;
      return {
        box: { x: b.x, y: b.y, width: b.width, height: b.height },
        score: item.detection.score,
        landmarks: item.landmarks ? item.landmarks.positions.map((p) => ({ x: p.x, y: p.y })) : null,
        expressions: item.expressions ? topExpression(item.expressions) : null,
        descriptor: item.descriptor ? Array.from(item.descriptor) : null,
        descriptorType: "resnet-128d",
        engine: detector === "tiny" ? "tiny-cnn" : "ssd-mobilenet",
      };
    });

    return {
      faces: results,
      elapsedMs: Math.round(performance.now() - t0),
      engineUsed: detector === "tiny" ? "tiny-cnn" : "ssd-mobilenet",
      dlReady: true,
    };
  }

  function matchIdentity(face, gallery, threshold) {
    if (!face.descriptor || !gallery || gallery.length === 0) {
      return { matched: false, identity: null, similarity: 0, l2: 1, cosine: 0, angleDeg: 90 };
    }
    let best = null;
    for (const person of gallery) {
      // Only compare compatible embedding spaces
      if (person.descriptorType && face.descriptorType && person.descriptorType !== face.descriptorType) {
        continue;
      }
      const metrics = compareEmbeddings(
        face.descriptor,
        person.centroid || person.descriptor,
        face.descriptorType === "haar-128d" ? "haar-js" : "dl"
      );
      if (!best || metrics.score > best.score) {
        best = { person, ...metrics };
      }
    }
    if (!best) {
      return { matched: false, identity: null, similarity: 0, l2: 1, cosine: 0, angleDeg: 90 };
    }
    return {
      matched: best.score >= threshold,
      identity: best.score >= threshold ? best.person : null,
      candidateName: best.person.name,
      similarity: best.score,
      l2: best.l2,
      cosine: best.cosine,
      angleDeg: best.angleDeg,
    };
  }

  function cropToCanvas(source, box, outSize = 140, padRatio = 0.22) {
    const srcW = source.videoWidth || source.naturalWidth || source.width;
    const srcH = source.videoHeight || source.naturalHeight || source.height;
    const padX = box.width * padRatio;
    const padY = box.height * padRatio;
    const sx = Math.max(0, box.x - padX);
    const sy = Math.max(0, box.y - padY);
    const sw = Math.min(srcW - sx, box.width + padX * 2);
    const sh = Math.min(srcH - sy, box.height + padY * 2);

    const canvas = document.createElement("canvas");
    canvas.width = outSize;
    canvas.height = outSize;
    const ctx = canvas.getContext("2d");
    // Square center crop without distortion
    ctx.drawImage(source, sx, sy, Math.max(1, sw), Math.max(1, sh), 0, 0, outSize, outSize);
    return canvas;
  }

  global.FaceEngine = {
    state,
    initDeepLearning,
    detectFaces,
    matchIdentity,
    compareEmbeddings,
    averageEmbeddings,
    l2Normalize,
    cropToCanvas,
  };
})(window);
