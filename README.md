# ChessCam

Digitizes physical chess games from camera footage. So far it can calibrate a
board and detect pieces; the two are not connected yet.

| File | Purpose |
| --- | --- |
| `calibration.py` | Click the four board corners and save a flattened 640×640 view |
| `piece_detection.py` | Detect pieces with `weights/chesscam-mixed.pt` |
| `download_test_images.py` | Fetch 30 sample board photos |

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The model file `weights/chesscam-mixed.pt` is not in Git. Put it at that path
before running detection. Model weights and `runs/` are ignored by Git.

Sample photos are also not in Git. To download them, save ChessReD's
`annotations.json` as `data/chessred/annotations.json`, then run
`python download_test_images.py`.

## Detect pieces

```bash
python piece_detection.py                              # sample photo, if downloaded
python piece_detection.py photo.jpg
python piece_detection.py photo.jpg --save annotated.jpg
```

Click the window and press any key to close it.

From Python:

```python
import cv2
from piece_detection import PieceDetector

detector = PieceDetector()
detections = detector.detect(cv2.imread("photo.jpg"))
detections.pieces()
```
