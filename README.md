# FaceVision AI — Face Detection & Recognition Studio

An interactive **Face Detection & Recognition** web application paired with a **Python computer vision companion suite** covering classical **Haar Cascades**, deep-learning detectors (**SSD MobileNet v1**, **Tiny CNN**), **Siamese Networks**, and **ArcFace** angular margin loss.

## Quick Start (Website — Zero Install)

1. Double-click `index.html` to open it in Chrome, Edge, or Firefox — or serve it locally for full webcam permission support:
   ```bash
   python python/server.py --port 8000
   ```
   Then open **http://localhost:8000**.

2. Try the built-in **Studio Portrait** and **Team of 3** sample photos, upload your own images/videos, or click **Live Camera**.

## Website Features

- **Studio Workbench (`Image` · `Video` · `Live Camera`)**
  - Switch between **SSD MobileNet v1 (Deep Learning)**, **Tiny Face Detector (Fast CNN)**, and **Haar Cascade (Viola-Jones integral image)**.
  - Toggle **Bounding Boxes**, **Recognition Labels**, **68-Point Facial Landmarks**, **Confidence Scores**, **Expressions**, and **Mirror Camera**.
  - Live **Detection Confidence** & **Recognition Cosine Threshold** sliders with instant re-scoring.
  - Cropped face thumbnail inspector with inline **Enroll**, bounding-box coordinates, L2 distance, and angular separation `θ`.
  - **Download Annotated PNG** & **Export Detections JSON**.
- **Face Gallery & 1:1 Siamese Verification**
  - Enroll identities directly from the Studio or upload reference portraits.
  - Multi-sample enrollment automatically computes centroid prototype embeddings (saved locally in `localStorage`).
  - Compare any two faces side-by-side with **Cosine Similarity**, **Euclidean (L2) Distance**, **Angular Separation θ°**, verdict ring, and a **64-D embedding signature heatmap**.
  - Import/export your Face Gallery as JSON.
- **Models & ArcFace Interactive Lab**
  - Side-by-side architecture guide comparing **Haar Cascades**, **SSD MobileNet v1 / Tiny CNN**, **Siamese Networks**, and **ArcFace**.
  - Interactive **ArcFace Unit Hypersphere Visualizer** letting you adjust `θ`, additive angular margin `m`, and scale `s` to observe `cos(θ + m)` vs standard softmax logits live.

## Privacy & Inference Engines

- All image, video, and webcam frames are processed **100% locally in your browser** — nothing is uploaded to any server.
- When online, the app loads pre-trained weights from `@vladmandic/face-api` via jsDelivr/unpkg CDN (`SSD MobileNet v1`, `TinyFaceDetector`, `68-point Landmarks`, `FaceExpressionNet`, `128-D ResNet FaceRecognitionNet`).
- When offline or if CDN access is blocked, it automatically switches to a built-in pure-JavaScript **Integral-Image Haar-like Cascade** and **128-D local descriptor** fallback (clearly indicated in the header status pill).

## Python Companion Suite

```bash
pip install -r requirements.txt

# 1. OpenCV Haar Cascade detection (image, video, or webcam)
python python/detect_haar.py --source assets/sample_team.jpg --output out_haar.jpg
python python/detect_haar.py --source 0 --eyes

# 2. InsightFace ArcFace (512-D) recognition
python python/recognize_arcface.py --gallery known_faces/ --source assets/sample_team.jpg --output out_arcface.jpg

# 3. PyTorch Siamese Network self-test (Contrastive & Triplet loss)
python python/siamese_network.py

# 4. Serve the website over localhost
python python/server.py --port 8000
```

## Project Structure

```text
face-vision-ai/
├── index.html                  # Main web application
├── styles.css                  # Responsive dark/light studio theme
├── assets/
│   ├── samples.js              # CORS-safe bundled sample portraits (works on file://)
│   ├── sample_portrait.jpg     # Studio portrait sample
│   └── sample_team.jpg         # Multi-face team sample
├── js/
│   ├── cv-fallback.js          # Pure-JS Haar-like integral-image detector & 128-D fallback
│   ├── engine.js               # Unified DL (face-api) + Haar engine & similarity math
│   ├── visualizers.js          # Canvas overlays, 68 landmarks, embedding heatmap, ArcFace diagram
│   └── app.js                  # Interactive UI, webcam/video loops, gallery & verification logic
├── python/
│   ├── detect_haar.py          # OpenCV Haar Cascade detector CLI
│   ├── recognize_arcface.py    # InsightFace ArcFace 512-D recognition pipeline
│   ├── siamese_network.py      # PyTorch Siamese Network + Contrastive/Triplet loss
│   └── server.py               # Zero-dependency local HTTP server
├── requirements.txt
└── README.md
```
