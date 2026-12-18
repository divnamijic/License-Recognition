"""Croatian licence plate recognition.

Usage:
    python lpr_viewport.py <image> [show_steps] [show_contour] [show_plates] [show_hist]

Each optional flag is 0 or 1.
"""

import re
import sys

import cv2
import numpy as np
import pytesseract

PLATE_W, PLATE_H = 1560, 330  # 520 x 110 mm, scaled by 3
MIN_RATIO, MAX_RATIO = 3.3, 6.2  # nominal ratio is about 4.73

CITY_CODES = (
    "BJ BM ČK DA DE DJ DU GS IM KA KC KR KT KŽ MA NA NG OG OS PU PŽ "
    "RI SB SK SL ST ŠI VK VT VU VŽ ZD ZG ŽU"
).split()

# OCR runs without diacritics, so map the plain spelling back.
PLAIN_TO_CODE = {
    code.translate(str.maketrans("ČŠŽ", "CSZ")): code for code in CITY_CODES
}

TO_LETTER = str.maketrans("012568", "OIZSGB")
TO_DIGIT = str.maketrans("OQDIZSGB", "00012568")


def pre_process(gray):
    return cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)


def binary_maps(gray):
    """Yield several binary versions; all are tried for plate candidates."""
    blur = cv2.bilateralFilter(gray, 9, 50, 50)
    edges = cv2.Canny(blur, 30, 200)
    yield "edges", cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    yield "otsu", cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1]
    yield "adaptive", cv2.adaptiveThreshold(
        blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 35, 10
    )


def order_corners(pts):
    """Return corners ordered as top-left, top-right, bottom-right, bottom-left."""
    pts = pts[np.argsort(pts[:, 0])]
    left = pts[:2][np.argsort(pts[:2, 1])]
    right = pts[2:][np.argsort(pts[2:, 1])]
    return np.array([left[0], right[0], right[1], left[1]], dtype=np.float32)


def find_candidates(binary):
    contours, _ = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:200]:
        if cv2.contourArea(contour) < 2000:
            break

        approx = cv2.approxPolyDP(contour, 0.02 * cv2.arcLength(contour, True), True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            pts = approx.reshape(4, 2)
        else:
            pts = cv2.boxPoints(cv2.minAreaRect(contour))

        corners = order_corners(np.float32(pts))
        tl, tr, br, bl = corners
        width = (np.linalg.norm(tr - tl) + np.linalg.norm(br - bl)) / 2
        height = (np.linalg.norm(bl - tl) + np.linalg.norm(br - tr)) / 2

        if height > 0 and MIN_RATIO <= width / height <= MAX_RATIO:
            yield corners


def warp_plate(gray, corners):
    target = np.float32(
        [
            [0, 0],
            [PLATE_W - 1, 0],
            [PLATE_W - 1, PLATE_H - 1],
            [0, PLATE_H - 1],
        ]
    )
    matrix = cv2.getPerspectiveTransform(corners, target)
    return cv2.warpPerspective(gray, matrix, (PLATE_W, PLATE_H))


def extract_characters(plate):
    """Keep character-shaped blobs. Return a black-on-white image and count."""
    _, inverted = cv2.threshold(plate, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    inverted = cv2.morphologyEx(inverted, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(inverted)

    boxes = []
    for i in range(1, n):
        _, _, width, height, area = stats[i]
        if 0.45 * PLATE_H <= height <= 0.92 * PLATE_H:
            if 15 <= width <= 0.13 * PLATE_W and area > 1500:
                boxes.append((i, height))

    clean = np.full_like(plate, 255)
    if not boxes:
        return clean, 0

    # Characters should have similar heights; this helps remove the emblem/frame.
    median = np.median([height for _, height in boxes])
    keep = [i for i, height in boxes if abs(height - median) <= 0.12 * median]
    clean[np.isin(labels, keep)] = 0
    return clean, len(keep)


def format_plate(raw):
    """Apply the Croatian layout: city code, 3-4 digits, 1-2 letters."""
    text = re.sub(r"[^A-Z0-9]", "", raw.upper())
    if not 6 <= len(text) <= 8:
        return None

    city = PLAIN_TO_CODE.get(text[:2].translate(TO_LETTER))
    if city is None:
        return None

    rest = text[2:]
    for digits in (4, 3):
        number = rest[:digits].translate(TO_DIGIT)
        suffix = rest[digits:].translate(TO_LETTER)
        if (
            len(number) == digits
            and number.isdigit()
            and 1 <= len(suffix) <= 2
            and suffix.isalpha()
        ):
            # Prefer the split that needs no character substitutions.
            if digits == 4 and not rest[3].isdigit() and len(rest) <= 5:
                continue
            return f"{city} {number}-{suffix}"

    return None


def read_plate(clean):
    padded = cv2.copyMakeBorder(clean, 40, 40, 40, 40, cv2.BORDER_CONSTANT, value=255)
    padded = cv2.resize(padded, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    config = (
        "--psm 7 " "-c tessedit_char_whitelist=0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    )
    return "".join(pytesseract.image_to_string(padded, config=config).split())


def screen_size():
    """Return the primary screen size in pixels, using Tkinter."""
    try:
        import tkinter

        root = tkinter.Tk()
        root.withdraw()
        width = root.winfo_screenwidth()
        height = root.winfo_screenheight()
        root.destroy()
        return width, height
    except Exception:
        # Fallback if Tkinter is unavailable or cannot initialize a display.
        return 1280, 720


def show(windows):
    """Display image windows scaled to fit the screen, centered, side by side."""
    windows = [(n, img) for n, img in windows if img is not None and img.size]
    if not windows:
        return

    screen_w, screen_h = screen_size()
    count = len(windows)

    usable_w = int(screen_w * 0.95)
    usable_h = int(screen_h * 0.85)
    gap = 12
    slot_w = max(1, (usable_w - gap * (count - 1)) // count)
    slot_h = max(1, usable_h)

    # First work out each window's final size...
    sizes = []
    for _, image in windows:
        image_h, image_w = image.shape[:2]
        scale = min(slot_w / image_w, slot_h / image_h)
        sizes.append((max(1, int(image_w * scale)), max(1, int(image_h * scale))))

    # ...then center the whole row on the screen.
    total_w = sum(w for w, _ in sizes) + gap * (count - 1)
    x = (screen_w - total_w) // 2

    for (name, image), (w, h) in zip(windows, sizes):
        y = (screen_h - h) // 2
        cv2.namedWindow(name, cv2.WINDOW_NORMAL)
        cv2.imshow(name, image)
        cv2.resizeWindow(name, w, h)
        cv2.moveWindow(name, x, y)
        x += w + gap

    cv2.waitKey(0)
    cv2.destroyAllWindows()


def show_histogram(plate):
    from matplotlib import pyplot as plt

    screen_w, screen_h = screen_size()
    threshold, _ = cv2.threshold(plate, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    fig = plt.figure(figsize=(screen_w * 0.9 / 100, screen_h * 0.8 / 100), dpi=100)
    plt.hist(plate.ravel(), bins=256, range=(0, 256))
    plt.axvline(threshold, color="red")
    plt.show()
    plt.close(fig)


def lpr(
    image, show_steps=False, show_contour=False, show_plates=False, show_hist=False
):
    gray = pre_process(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))

    if show_steps:
        show(
            [("original", image), ("pre-processed", gray)],
        )

    best = None  # (score, text, corners, plate, clean)
    for name, binary in binary_maps(gray):
        if show_steps:
            show([(name, binary)])

        tried = []
        for corners in find_candidates(binary):
            # Skip near-duplicates (inner and outer edge of the same frame).
            if any(np.abs(corners - previous).max() < 6 for previous in tried):
                continue
            tried.append(corners)

            plate = warp_plate(gray, corners)
            clean, count = extract_characters(plate)
            if not 5 <= count <= 9:
                continue

            raw = read_plate(clean)
            formatted = format_plate(raw)
            score = (formatted is not None, -abs(count - 7), len(raw))
            if raw and (best is None or score > best[0]):
                best = (score, formatted or raw, corners, plate, clean)

        if best and best[0][0]:
            break  # A valid Croatian plate was read.

    if best is None:
        return "NOT FOUND"

    score, text, corners, plate, clean = best
    if show_contour:
        preview = image.copy()
        cv2.polylines(preview, [np.int32(corners)], True, (0, 255, 0), 3)
        show([("plate region", preview)])
    if show_plates:
        show([("plate", plate), ("characters", clean)])
    if show_hist:
        show_histogram(plate)

    return text if score[0] else f"{text} (unverified format)"


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)

    image_path = sys.argv[1]
    image = cv2.imread(image_path)
    if image is None:
        sys.exit(f"Could not read image: {image_path}")

    # Normalize width while preserving aspect ratio.
    scale = 1600 / image.shape[1]
    image = cv2.resize(image, None, fx=scale, fy=scale)

    flags = [argument == "1" for argument in sys.argv[2:6]]
    print(lpr(image, *flags))


if __name__ == "__main__":
    main()
