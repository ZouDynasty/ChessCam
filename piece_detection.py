"""Chess piece detection with the selected model, weights/chesscam-mixed.pt.

From another script:

    from piece_detection import PieceDetector
    detector = PieceDetector()
    for piece in detector.detect(cv2.imread("photo.jpg")).pieces():
        print(piece)

From a terminal:

    python piece_detection.py [image] [--save out.jpg]
"""

import argparse
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
WEIGHTS = ROOT / "weights" / "chesscam-mixed.pt"

CLASSES = (
    "black-bishop", "black-king", "black-knight", "black-pawn", "black-queen", "black-rook",
    "white-bishop", "white-king", "white-knight", "white-pawn", "white-queen", "white-rook",
)

IMGSZ = 640
CONF = 0.4
IOU = 0.5


def pick_device():
    import torch

    if torch.cuda.is_available():
        return "0"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


@dataclass
class Detections:
    boxes: np.ndarray  # (N, 4) x1, y1, x2, y2 in input-image pixels
    scores: np.ndarray  # (N,)
    classes: np.ndarray  # (N,) indices into CLASSES

    def __len__(self):
        return len(self.boxes)

    def pieces(self):
        return [
            {"piece": CLASSES[c], "confidence": float(s), "box": [float(v) for v in b]}
            for b, s, c in zip(self.boxes, self.scores, self.classes)
        ]


def fit_to(image, longest_side):
    scale = longest_side / max(image.shape[:2])
    if scale >= 1:
        return image
    size = round(image.shape[1] * scale), round(image.shape[0] * scale)
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA)


class PieceDetector:
    def __init__(self, weights=WEIGHTS, device=None):
        from ultralytics import YOLO

        if not Path(weights).is_file():
            raise FileNotFoundError(f"Missing model weights: {weights}")
        self.model = YOLO(weights)
        if tuple(self.model.names[i] for i in sorted(self.model.names)) != CLASSES:
            raise ValueError(f"Unexpected class names: {self.model.names}")
        self.device = device or pick_device()

    def detect(self, image):
        """Detect pieces in a BGR image."""
        # Shrink large photos with smoothing. Ultralytics' own resize does not.
        original_width, original_height = image.shape[1], image.shape[0]
        image = fit_to(image, IMGSZ)
        found = self.model.predict(
            image,
            imgsz=IMGSZ,
            conf=CONF,
            iou=IOU,
            agnostic_nms=True,
            device=self.device,
            verbose=False,
        )[0].boxes.cpu().numpy()
        scale = np.array([original_width / image.shape[1], original_height / image.shape[0]] * 2)
        return Detections(found.xyxy.astype(float) * scale, found.conf.astype(float), found.cls.astype(int))


def draw_detections(image, detections):
    """Return a copy of the image with labelled boxes, readable at any resolution."""
    canvas = image.copy()
    scale = max(canvas.shape[:2]) / 1000
    thickness = max(1, round(2 * scale))
    for box, class_id in zip(detections.boxes, detections.classes):
        color = (0, 140, 255) if CLASSES[class_id].startswith("white") else (200, 60, 0)
        label = CLASSES[class_id]
        x1, y1, x2, y2 = (int(round(v)) for v in box)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness)
        position = (x1, max(y1 - thickness * 2, round(12 * scale)))
        cv2.putText(canvas, label, position, cv2.FONT_HERSHEY_SIMPLEX, 0.42 * scale, (255, 255, 255), thickness * 2, cv2.LINE_AA)
        cv2.putText(canvas, label, position, cv2.FONT_HERSHEY_SIMPLEX, 0.42 * scale, color, max(1, thickness // 2), cv2.LINE_AA)
    return canvas


def main():
    parser = argparse.ArgumentParser(description="Detect chess pieces in one photo.")
    parser.add_argument("image", nargs="?", default=str(ROOT / "data/chessred/test/images/G076_IMG022.jpg"))
    parser.add_argument("--save", help="write the annotated image here instead of opening a window")
    args = parser.parse_args()

    image = cv2.imread(args.image)
    if image is None:
        raise FileNotFoundError(f"Could not load {args.image}")

    detections = PieceDetector().detect(image)
    for piece in detections.pieces():
        print(f"{piece['piece']:<13} {piece['confidence']:.2f}  {[round(v) for v in piece['box']]}")
    print(f"{len(detections)} pieces")

    annotated = fit_to(draw_detections(image, detections), 1000)
    if args.save:
        cv2.imwrite(args.save, annotated)
        return
    cv2.imshow("Piece Detection", annotated)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
