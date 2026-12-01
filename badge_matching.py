"""Chest crop and staff tag matching helpers."""

import cv2


REFERENCE_RECTS = {'A': (18, 9, 41, 25), 'B': (17, 10, 36, 25)}


def load_crop(root, label):
    path = root / 'badge-crops' / f'{label}.png'
    crop = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if crop is None:
        raise SystemExit(f'Missing chest crop: {path}')
    return crop


def grayscale(crop):
    return cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)


def best_match(crop, template):
    response = cv2.matchTemplate(crop, template, cv2.TM_CCOEFF_NORMED)
    _, score, _, (left, top) = cv2.minMaxLoc(response)
    height, width = template.shape
    return score, (left, top, left + width, top + height)


def chest_region(person_box, frame_height):
    left, top, right, bottom = person_box
    width, height = right - left, bottom - top
    # In this overhead view the head often points toward the closest vertical edge.
    start, end = (0.14, 0.57) if (top + bottom) / 2 < frame_height / 2 else (0.43, 0.86)
    return (left + round(width * 0.12), top + round(height * start),
            right - round(width * 0.12), top + round(height * end))


def match_in_region(gray, region, templates):
    left, top, right, bottom = region
    crop = gray[top:bottom, left:right]
    matches = []
    for label, template in templates.items():
        if crop.shape[0] < template.shape[0] or crop.shape[1] < template.shape[1]:
            continue
        score, (x1, y1, x2, y2) = best_match(crop, template)
        matches.append((score, label, (left + x1, top + y1, left + x2, top + y2)))
    return max(matches, key=lambda item: item[0], default=None)
