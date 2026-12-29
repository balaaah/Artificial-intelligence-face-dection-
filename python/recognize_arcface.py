"""ArcFace (512-D) face detection & recognition pipeline using InsightFace (buffalo_l).

Organize your enrolled identities as:
    known_faces/
      alice/
        photo1.jpg
        photo2.jpg
      bob/
        photo1.jpg

Usage:
    python python/recognize_arcface.py --gallery known_faces/ --source assets/sample_team.jpg --output out.jpg
    python python/recognize_arcface.py --gallery known_faces/ --source 0
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
from insightface.app import FaceAnalysis


def l2_normalize(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 0 else vec


def build_gallery(app: FaceAnalysis, gallery_dir: Path) -> dict[str, np.ndarray]:
    gallery: dict[str, np.ndarray] = {}
    if not gallery_dir.exists():
        print(f"Warning: Gallery directory {gallery_dir} does not exist. Running detection only.")
        return gallery

    for person_dir in sorted(p for p in gallery_dir.iterdir() if p.is_dir()):
        embeddings: list[np.ndarray] = []
        for img_path in person_dir.iterdir():
            if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
                continue
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            faces = app.get(img)
            if not faces:
                continue
            # Use largest detected face for enrollment
            primary = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
            embeddings.append(l2_normalize(primary.embedding))

        if embeddings:
            centroid = l2_normalize(np.mean(embeddings, axis=0))
            gallery[person_dir.name] = centroid
            print(f"Enrolled '{person_dir.name}' ({len(embeddings)} sample(s), 512-D ArcFace)")
    return gallery


def recognize_embedding(
    embedding: np.ndarray, gallery: dict[str, np.ndarray], threshold: float = 0.42
) -> tuple[str, float]:
    if not gallery:
        return "Face", 0.0
    query = l2_normalize(embedding)
    best_name = "Unknown"
    best_sim = -1.0
    for name, proto in gallery.items():
        sim = float(np.dot(query, proto))
        if sim > best_sim:
            best_sim = sim
            best_name = name
    return (best_name if best_sim >= threshold else "Unknown"), best_sim


def annotate_frame(frame: np.ndarray, app: FaceAnalysis, gallery: dict[str, np.ndarray], threshold: float):
    faces = app.get(frame)
    for face in faces:
        x1, y1, x2, y2 = [int(v) for v in face.bbox]
        name, sim = recognize_embedding(face.embedding, gallery, threshold)
        color = (129, 185, 16) if name not in {"Unknown", "Face"} else (11, 158, 245)

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        label = f"{name} ({sim:.2f})" if gallery else f"Face ({face.det_score:.2f})"
        cv2.putText(frame, label, (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)

        # Draw 5-point landmarks (eyes, nose, mouth corners)
        if face.kps is not None:
            for (kx, ky) in face.kps:
                cv2.circle(frame, (int(kx), int(ky)), 2, (248, 189, 56), -1)
    return frame, len(faces)


def main() -> None:
    parser = argparse.ArgumentParser(description="ArcFace 512-D Face Recognition (InsightFace)")
    parser.add_argument("--gallery", type=Path, default=Path("known_faces"), help="Folder of enrolled identities")
    parser.add_argument("--source", default="0", help="Image path, video path, or camera index")
    parser.add_argument("--threshold", type=float, default=0.42, help="Cosine similarity match threshold")
    parser.add_argument("--output", default=None, help="Optional output file path")
    args = parser.parse_args()

    app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
    app.prepare(ctx_id=0, det_size=(640, 640))

    gallery = build_gallery(app, args.gallery)
    source = args.source
    is_camera = source.isdigit()
    src_path = Path(source)

    if not is_camera and src_path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
        frame = cv2.imread(str(src_path))
        if frame is None:
            raise FileNotFoundError(f"Could not read image: {src_path}")
        out, count = annotate_frame(frame, app, gallery, args.threshold)
        print(f"Processed {count} face(s) from {src_path}")
        if args.output:
            cv2.imwrite(args.output, out)
            print(f"Saved result to {args.output}")
        else:
            cv2.imshow("FaceVision AI - ArcFace", out)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        return

    cap = cv2.VideoCapture(int(source) if is_camera else str(src_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open source: {source}")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            out, _ = annotate_frame(frame, app, gallery, args.threshold)
            cv2.imshow("FaceVision AI - ArcFace", out)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
