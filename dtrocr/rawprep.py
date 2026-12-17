"""Locate a stone in a color photo and enhance faint strokes in grayscale."""

import cv2
import numpy as np


def detect_box(img, margin_ratio=0.05):
    """Return (left, top, right, bottom) in input pixels, or None."""
    height, width = img.shape[:2]
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    vegetation = cv2.inRange(hsv, (35, 40, 30), (95, 255, 255))
    sky = cv2.inRange(hsv, (90, 20, 100), (130, 255, 255))
    foreground = cv2.bitwise_not(cv2.bitwise_or(vegetation, sky))

    # Remove small specks, then close narrow gaps in the remaining shapes.
    small_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    large_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (35, 35))
    mask = cv2.morphologyEx(foreground, cv2.MORPH_OPEN, small_kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, large_kernel, iterations=2)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    center = np.array([width / 2, height / 2])
    image_area = width * height
    best_box = None
    best_score = -1
    for contour in contours:
        x, y, box_width, box_height = cv2.boundingRect(contour)
        area = cv2.contourArea(contour)
        if box_width * box_height == 0 or not 0.02 * image_area <= area <= 0.85 * image_area:
            continue
        fill = area / (box_width * box_height)
        aspect_ratio = box_width / box_height
        if fill < 0.35 or not 0.15 <= aspect_ratio <= 3.0:
            continue

        # Favor large, central objects that fill their bounding rectangle.
        box_center = np.array([x + box_width / 2, y + box_height / 2])
        distance = np.linalg.norm(box_center - center) / np.linalg.norm(center)
        score = 0.5 * area / image_area + 0.3 * (1 - min(distance, 1)) + 0.2 * fill
        if score > best_score:
            best_score = score
            best_box = (x, y, box_width, box_height)

    if best_box is None:
        return None

    x, y, box_width, box_height = best_box
    margin_x = int(box_width * margin_ratio)
    margin_y = int(box_height * margin_ratio)
    return (
        max(0, x - margin_x),
        max(0, y - margin_y),
        min(width, x + box_width + margin_x),
        min(height, y + box_height + margin_y),
    )


def prep_raw(path, work_long=2000, out_long=1600):
    """Return the enhanced image, crop box in working pixels and working image.

    A missing box means the full photo was processed. An unreadable file
    returns three None values. Both size limits refer to the longer edge.
    """
    original = cv2.imread(path)
    if original is None:
        return None, None, None

    # Detect at working resolution, then crop the original to preserve fine lines.
    scale = min(1.0, work_long / max(original.shape[:2]))
    working = original
    if scale < 1:
        working = cv2.resize(original, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

    box = detect_box(working)
    crop = original
    if box is not None:
        left, top, right, bottom = [int(round(value / scale)) for value in box]
        crop = original[top:bottom, left:right]

    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    enhanced = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(gray)
    output_scale = min(1.0, out_long / max(enhanced.shape[:2]))
    if output_scale < 1:
        enhanced = cv2.resize(
            enhanced, None, fx=output_scale, fy=output_scale, interpolation=cv2.INTER_AREA
        )
    return enhanced, box, working
