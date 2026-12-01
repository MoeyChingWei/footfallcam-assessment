"""Supplement full-frame person detections with higher-confidence corridor boxes."""

import cv2
import numpy as np
from ultralytics import YOLO


def overlap_with(box, proposals):
    intersection = np.maximum(0, np.minimum(box[2:4], proposals[:, 2:4]) - np.maximum(box[:2], proposals[:, :2])).prod(axis=1)
    areas = (proposals[:, 2:4] - proposals[:, :2]).prod(axis=1)
    area = (box[2] - box[0]) * (box[3] - box[1])
    union = area + areas - intersection
    return np.divide(intersection, union, out=np.zeros_like(intersection), where=union > 0)


def merge_person_boxes(original, corridor):
    boxes = original.copy()
    changes = []
    for box in sorted(corridor, key=lambda item: item[4], reverse=True):
        if not len(boxes):
            boxes = box[None].copy()
            changes.append(('added', box))
            continue
        overlaps = overlap_with(box, boxes)
        index = int(overlaps.argmax())
        if overlaps[index] >= 0.42:
            if boxes[index, 4] < 0.45 and box[4] >= boxes[index, 4] + 0.10:
                boxes[index] = box
                changes.append(('upgraded', box))
        else:
            boxes = np.vstack((boxes, box))
            changes.append(('added', box))
    return boxes, changes


class CorridorRecovery:
    def __init__(self, model_path, fractions, person_class, imgsz, views):
        self.detector = YOLO(str(model_path))
        self.fractions = fractions
        self.person_class = person_class
        self.imgsz = imgsz
        self.views = views
        self.frame = 0
        self.events = []

    def detect(self, source, imgsz, confidence):
        return self.detector.predict(source, classes=[self.person_class], conf=confidence,
                                     imgsz=imgsz, device='cpu', verbose=False)

    @staticmethod
    def convert(boxes, left, width):
        pad = max(3, round(width * 0.015))
        visible = boxes[(boxes[:, 0] > pad) & (boxes[:, 2] < width-pad)].copy()
        visible[:, [0, 2]] += left
        return visible

    def before_tracking(self, predictor):
        for result in predictor.results:
            height, width = result.orig_img.shape[:2]
            left, right = [round(width * fraction) for fraction in self.fractions]
            band = right - left
            if band < 32:
                raise ValueError('Corridor crop must be at least 32 pixels wide')
            crop = result.orig_img[:, left:right].copy()
            standard = self.detect(crop, self.imgsz, 0.42)[0].boxes.data.detach().cpu().numpy()
            merged = result.boxes.data.detach().cpu().numpy()
            standard = self.convert(standard, left, band)
            merged, changes = merge_person_boxes(merged, standard)
            proposals = [('standard', change, box) for change, box in changes]
            if self.views == 'multi':
                rotated = cv2.rotate(crop, cv2.ROTATE_180)
                small, opposite = self.detect([crop, rotated], min(self.imgsz, 640), 0.34)
                for mode, result_view, score_floor in (('small', small, 0.34), ('rotated', opposite, 0.42)):
                    boxes = result_view.boxes.data.detach().cpu().numpy().copy()
                    boxes = boxes[boxes[:, 4] >= score_floor]
                    if mode == 'rotated':
                        boxes[:, [0, 2]] = band - boxes[:, [2, 0]]
                        boxes[:, [1, 3]] = height - boxes[:, [3, 1]]
                    centers = (boxes[:, 0] + boxes[:, 2]) / 2
                    boxes = boxes[(centers >= band * 0.10) & (centers <= band * 0.76)]
                    merged, changes = merge_person_boxes(merged, self.convert(boxes, left, band))
                    proposals.extend((mode, change, box) for change, box in changes)
            if proposals:
                result.update(boxes=result.boxes.data.new_tensor(merged))
                for mode, action, box in proposals:
                    values = (round(float(value), 3) for value in box[:5])
                    self.events.append((self.frame, action, *values, mode))
            self.frame += 1
