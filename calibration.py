import cv2
import numpy as np

BOARD_SIZE = 640
BOARD_DIMENSION = 8
SQUARE_SIZE = BOARD_SIZE / BOARD_DIMENSION

WINDOW = "Calibration"

# waitKeyEx arrow codes differ by OS (macOS, Linux, Windows); WASD works everywhere
ARROW_KEYS = {
    63232: (0, -1), 65362: (0, -1), 2490368: (0, -1), ord("w"): (0, -1),
    63233: (0, 1), 65364: (0, 1), 2621440: (0, 1), ord("s"): (0, 1),
    63234: (-1, 0), 65361: (-1, 0), 2424832: (-1, 0), ord("a"): (-1, 0),
    63235: (1, 0), 65363: (1, 0), 2555904: (1, 0), ord("d"): (1, 0),
}

destination = np.array([
    [0, 0],
    [BOARD_SIZE - 1, 0],
    [BOARD_SIZE - 1, BOARD_SIZE - 1],
    [0, BOARD_SIZE - 1]
], dtype=np.float32)

corners = []
selected = None


def grid_points():
    points = []
    for i in range(BOARD_DIMENSION + 1):
        position = i * (BOARD_SIZE - 1) / BOARD_DIMENSION
        points += [(position, 0), (position, BOARD_SIZE - 1)]
        points += [(0, position), (BOARD_SIZE - 1, position)]
    return np.array([points], dtype=np.float32)


def draw_overlay():
    display = image.copy()

    if len(corners) == 4:
        inverse = cv2.getPerspectiveTransform(
            destination,
            np.array(corners, dtype=np.float32)
        )
        projected = cv2.perspectiveTransform(grid_points(), inverse)[0]

        for start, end in zip(projected[0::2], projected[1::2]):
            cv2.line(
                display,
                (int(round(start[0])), int(round(start[1]))),
                (int(round(end[0])), int(round(end[1]))),
                (0, 255, 0),
                1,
                cv2.LINE_AA
            )

    elif len(corners) > 1:
        cv2.polylines(display, [np.array(corners, dtype=np.int32)], False, (0, 255, 0), 1)

    for index, (x, y) in enumerate(corners):
        color = (0, 255, 255) if index == selected else (0, 0, 255)
        cv2.circle(display, (x, y), 8, color, 2)
        cv2.circle(display, (x, y), 1, color, -1)
        cv2.putText(display, str(index + 1), (x + 10, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

    cv2.imshow(WINDOW, display)


def select_corner(event, x, y, flags, param):
    global selected

    if event == cv2.EVENT_LBUTTONDOWN and len(corners) < 4:
        corners.append((x, y))
        selected = len(corners) - 1
        print(f"Corner {len(corners)}: ({x}, {y})")
        draw_overlay()


image = cv2.imread("data/board.png")

if image is None:
    raise FileNotFoundError("Could not load chessboard image")

height, width = image.shape[:2]

draw_overlay()
cv2.setMouseCallback(WINDOW, select_corner)

print("Click corners: top-left, top-right, bottom-right, bottom-left. Enter = confirm, r = reset, Esc = quit")
print("Adjust: 1-4 = select corner, arrow keys (or WASD) = move 1 pixel")

while True:
    key = cv2.waitKeyEx(20)

    if key == -1:
        continue

    if key == ord("r"):
        corners.clear()
        selected = None
        draw_overlay()

    elif ord("1") <= key <= ord("4") and key - ord("1") < len(corners):
        selected = key - ord("1")
        print(f"Selected corner {selected + 1}")
        draw_overlay()

    elif key in ARROW_KEYS and selected is not None:
        dx, dy = ARROW_KEYS[key]
        x, y = corners[selected]
        corners[selected] = (
            min(max(x + dx, 0), width - 1),
            min(max(y + dy, 0), height - 1)
        )
        print(f"Corner {selected + 1}: {corners[selected]}")
        draw_overlay()

    elif key in (10, 13) and len(corners) == 4:
        break

    elif key == 27:
        cv2.destroyAllWindows()
        raise SystemExit

print("Confirmed corners:", corners)

source = np.array(corners, dtype=np.float32)

matrix = cv2.getPerspectiveTransform(source, destination)

transformed = cv2.warpPerspective(
    image,
    matrix,
    (BOARD_SIZE, BOARD_SIZE)
)

cv2.imwrite("data/transformed_board.png", transformed)

grid = transformed.copy()

for i in range(1, BOARD_DIMENSION):
    position = int(i * SQUARE_SIZE)

    cv2.line(
        grid,
        (position, 0),
        (position, BOARD_SIZE - 1),
        (0, 255, 0),
        1
    )

    cv2.line(
        grid,
        (0, position),
        (BOARD_SIZE - 1, position),
        (0, 255, 0),
        1
    )

cv2.imshow("Grid", grid)
cv2.waitKey(0)
cv2.destroyAllWindows()
