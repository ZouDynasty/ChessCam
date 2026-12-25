"""Download 30 ChessReD test images and their labels using RemoteZip.

chessred.zip is about 24 GB. RemoteZip reads only the zip index and the
members we ask for, so this never downloads the full archive.

The 30 images come from the ChessReD2K test split: 10 evenly spaced moves
from each of the 3 test games (one per smartphone). Those images have
piece labels, bounding boxes, and board-corner annotations.
"""

import json
import shutil
from collections import defaultdict
from pathlib import Path

from remotezip import RemoteZip

ROOT = Path(__file__).resolve().parent
ANNOTATIONS_PATH = ROOT / "data" / "chessred" / "annotations.json"
OUTPUT_DIR = ROOT / "data" / "chessred" / "test"
IMAGES_DIR = OUTPUT_DIR / "images"
LABELS_PATH = OUTPUT_DIR / "labels.json"

ZIP_URL = (
    "https://data.4tu.nl/file/"
    "99b5c721-280b-450b-b058-b2900b69a90f/"
    "6329e969-616e-48e3-b893-a0379d1c15ba"
)
IMAGES_PER_GAME = 10


def evenly_spaced(items, count):
    if count >= len(items):
        return list(items)
    last = len(items) - 1
    return [items[round(i * last / (count - 1))] for i in range(count)]


def select_images(annotations):
    images = {image["id"]: image for image in annotations["images"]}
    by_game = defaultdict(list)

    for image_id in annotations["splits"]["chessred2k"]["test"]["image_ids"]:
        image = images[image_id]
        by_game[image["game_id"]].append(image)

    selected = []
    for game_id in sorted(by_game):
        game_images = sorted(by_game[game_id], key=lambda image: image["move_id"])
        selected.extend(evenly_spaced(game_images, IMAGES_PER_GAME))

    return selected


def labels_for(image, annotations, categories):
    pieces = [
        {
            "category_id": piece["category_id"],
            "category": categories[piece["category_id"]],
            "chessboard_position": piece["chessboard_position"],
            "bbox": piece.get("bbox"),
        }
        for piece in annotations["annotations"]["pieces"]
        if piece["image_id"] == image["id"]
    ]
    corners = next(
        (
            corner["corners"]
            for corner in annotations["annotations"]["corners"]
            if corner["image_id"] == image["id"]
        ),
        None,
    )
    return {
        "id": image["id"],
        "file_name": image["file_name"],
        "local_path": f"images/{image['file_name']}",
        "camera": image["camera"],
        "game_id": image["game_id"],
        "move_id": image["move_id"],
        "width": image["width"],
        "height": image["height"],
        "corners": corners,
        "pieces": pieces,
    }


def main():
    if not ANNOTATIONS_PATH.exists():
        raise FileNotFoundError(
            f"Missing {ANNOTATIONS_PATH}. Download annotations.json from the ChessReD dataset first."
        )

    with ANNOTATIONS_PATH.open() as file:
        annotations = json.load(file)

    categories = {category["id"]: category["name"] for category in annotations["categories"]}
    selected = select_images(annotations)

    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    extract_dir = OUTPUT_DIR / "_extract"
    extract_dir.mkdir(parents=True, exist_ok=True)

    print(f"Extracting {len(selected)} test images from chessred.zip")
    with RemoteZip(ZIP_URL, timeout=120, initial_buffer_size=2_000_000) as archive:
        for index, image in enumerate(selected, start=1):
            destination = IMAGES_DIR / image["file_name"]
            if destination.exists() and destination.stat().st_size > 0:
                print(f"[{index}/{len(selected)}] already have {image['file_name']}")
                continue

            print(f"[{index}/{len(selected)}] {image['path']}")
            archive.extract(image["path"], path=extract_dir)
            extracted = extract_dir / image["path"]
            shutil.move(extracted, destination)

    shutil.rmtree(extract_dir, ignore_errors=True)

    labels = {
        "source": "Chess Recognition Dataset (ChessReD)",
        "doi": "10.4121/99b5c721-280b-450b-b058-b2900b69a90f",
        "license": "CC BY-NC-SA 4.0",
        "split": "chessred2k.test",
        "categories": annotations["categories"],
        "images": [labels_for(image, annotations, categories) for image in selected],
    }
    with LABELS_PATH.open("w") as file:
        json.dump(labels, file, indent=2)

    print(f"Wrote {len(selected)} images to {IMAGES_DIR}")
    print(f"Wrote labels to {LABELS_PATH}")


if __name__ == "__main__":
    main()
