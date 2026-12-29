"""Pre-trained OpenCV Haar Cascade face detector for images, videos, and live webcam.

Usage:
    python python/detect_haar.py --source assets/sample_team.jpg --output out.jpg
    python python/detect_haar.py --source 0
    python python/detect_haar.py --source video.mp4 --output annotated.mp4
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2


def load_cascade(cascade_name: str = "haarcascade_frontalface_default.xml") -> cv2.CascadeClassifier:
    cascade_path = Path(cv2.data.haarcascades) / cascade_name
    classifier = cv2.CascadeClassifier(str(cascade_path))
    if classifier.empty():
        raise RuntimeError(f"Failed to load Haar cascade: {cascade_path}")
    return classifier


def detect_faces_frame(
    frame,
    face_cascade: cv2.CascadeClassifier,
    eye_cascade: cv2.CascadeClassifier | None = None,
    scale_factor: float = 1.15,
    min_neighbors: int = 5,
    min_size: tuple[int, int] = (36, 36),
):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)
    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=scale_factor,
        minNeighbors=min_neighbors,
        minSize=min_size,
    )

    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x + w, y + h), (248, 189, 56), 2)
        cv2.putText(
            frame,
            "Face (Haar)",
            (x, max(20, y - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (248, 189, 56),
            2,
            cv2.LINE_AA,
        )
        if eye_cascade is not None:
            roi_gray = gray[y : y + int(h * 0.6), x : x + w]
            roi_color = frame[y : y + int(h * 0.6), x : x + w]
            eyes = eye_cascade.detectMultiScale(roi_gray, scaleFactor=1.1, minNeighbors=4, minSize=(14, 14))
            for (ex, ey, ew, eh) in eyes[:2]:
                cv2.rectangle(roi_color, (ex, ey), (ex + ew, ey + eh), (129, 185, 16), 1)
    return frame, len(faces)


def main() -> None:
    parser = argparse.ArgumentParser(description="Haar Cascade Face Detection (Image / Video / Webcam)")
    parser.add_argument("--source", default="0", help="Image path, video path, or camera index (e.g. 0)")
    parser.add_argument("--output", default=None, help="Optional output image or video path")
    parser.add_argument("--eyes", action="store_true", help="Also detect eyes inside each face ROI")
    args = parser.parse_args()

    face_cascade = load_cascade("haarcascade_frontalface_default.xml")
    eye_cascade = load_cascade("haarcascade_eye.xml") if args.eyes else None

    source = args.source
    is_camera = source.isdigit()
    src_path = Path(source)

    if not is_camera and src_path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
        frame = cv2.imread(str(src_path))
        if frame is None:
            raise FileNotFoundError(f"Could not read image: {src_path}")
        annotated, count = detect_faces_frame(frame, face_cascade, eye_cascade)
        print(f"Detected {count} face(s) in {src_path}")
        if args.output:
            cv2.imwrite(args.output, annotated)
            print(f"Saved annotated image to {args.output}")
        else:
            cv2.imshow("FaceVision AI - Haar Cascade", annotated)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        return

    cap = cv2.VideoCapture(int(source) if is_camera else str(src_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video source: {source}")

    writer = None
    if args.output:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        writer = cv2.VideoWriter(args.output, fourcc, fps, (w, h))

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            annotated, count = detect_faces_frame(frame, face_cascade, eye_cascade)
            cv2.putText(
                annotated,
                f"Faces: {count} | Press Q to quit",
                (14, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            if writer is not None:
                writer.write(annotated)
            cv2.imshow("FaceVision AI - Haar Cascade", annotated)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
