"""Find staff badge evidence and associate it with ByteTrack trajectories."""

import argparse
from bisect import bisect_left
from collections import defaultdict
import csv
from dataclasses import asdict, dataclass, replace
import json
import math
from pathlib import Path

import cv2
import numpy as np

from badge_matching import REFERENCE_RECTS, chest_region, grayscale, load_crop, match_in_region
from ultralytics import YOLO

from staff_recall import recover_staff, split_track_handoffs
from staff_detection import CorridorRecovery, overlap_with


@dataclass(frozen=True)
class Observation:
    frame: int
    track_id: int
    x: float
    y: float
    person_score: float
    badge_score: float
    template: str
    bbox: str
    badge_bbox: str

    @classmethod
    def from_row(cls, row):
        return cls(int(row['frame']), int(row['track_id']), float(row['x']), float(row['y']),
                   float(row['person_score']), float(row['badge_score']), row['template'],
                   row['bbox'], row['badge_bbox'])


def capture_metadata(video):
    cap = cv2.VideoCapture(str(video))
    try:
        if not cap.isOpened():
            raise ValueError(f'Cannot open video: {video}')
        fps = cap.get(cv2.CAP_PROP_FPS)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        if fps <= 0 or min(width, height) <= 0:
            raise ValueError(f'Invalid FPS or resolution: {video}')
        return {'source': str(video.resolve()), 'size': video.stat().st_size,
                'modified_ns': video.stat().st_mtime_ns, 'fps': fps, 'width': width, 'height': height}
    finally:
        cap.release()


def badge_templates(root, mode):
    templates = {}
    for label, (left, top, right, bottom) in REFERENCE_RECTS.items():
        templates[label] = grayscale(load_crop(root, label))[top:bottom, left:right]
    if mode == 'fixed':
        return templates, {}

    # Extend the light-shirt reference, whose dark marks change angle and apparent size.
    patch = templates['A']
    height, width = patch.shape
    center = ((width - 1) / 2, (height - 1) / 2)
    variants = {}
    for angle in (-32, -20, -10, 0, 10, 20, 32):
        transform = cv2.getRotationMatrix2D(center, angle, 1)
        rotated = cv2.warpAffine(patch, transform, (width, height), borderMode=cv2.BORDER_REPLICATE)
        for scale in (0.8, 1.0, 1.2):
            if (angle, scale) == (0, 1.0):
                continue
            size = (round(width * scale), round(height * scale))
            variants[f'A:{angle:+d}deg:{scale:.1f}x'] = cv2.resize(rotated, size, interpolation=cv2.INTER_LINEAR)
    return templates, variants


def locate_badge(gray, region, templates, variants):
    fixed = match_in_region(gray, region, templates)
    # Prefer an already strong fixed match over trying more variants on the same crop.
    if not variants or (fixed and fixed[0] >= 0.82):
        return fixed
    adaptive = match_in_region(gray, region, variants)
    return adaptive if adaptive and (fixed is None or adaptive[0] > fixed[0]) else fixed


def scan_video(video, model_path, imgsz, metadata, observations_path, scan_path):
    root = Path(__file__).resolve().parent
    model = YOLO(str(model_path))
    person_class = next(index for index, name in model.names.items() if name == 'person')
    templates, variants = badge_templates(root, metadata['badge_mode'])
    recovery = None
    if metadata['corridor'] is not None:
        recovery = CorridorRecovery(model_path, metadata['corridor'], person_class, imgsz, metadata['corridor_views'])
        model.add_callback('on_predict_postprocess_end', recovery.before_tracking)
    stream = model.track(source=str(video), tracker='bytetrack.yaml', classes=[person_class],
                         conf=0.10, imgsz=imgsz, device='cpu', stream=True, verbose=False)
    frame_count = 0
    temp_path = observations_path.with_suffix('.part')
    with temp_path.open('w', encoding='utf-8', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(Observation.__dataclass_fields__))
        writer.writeheader()
        try:
            for frame_count, result in enumerate(stream, start=1):
                if frame_count % 125 == 0:
                    print(f'Processed {frame_count} frames ({frame_count / metadata["fps"]:.1f}s)', flush=True)
                boxes = result.boxes
                if boxes is None or boxes.id is None:
                    continue
                gray = grayscale(result.orig_img)
                for coords, identity, person_score in zip(boxes.xyxy.tolist(), boxes.id.tolist(), boxes.conf.tolist(), strict=True):
                    bbox = tuple(round(v) for v in coords)
                    region = chest_region(bbox, metadata['height'])
                    candidate = locate_badge(gray, region, templates, variants)
                    score, label, badge_box = candidate if candidate is not None else (-1.0, '', ())
                    left, top, right, bottom = bbox
                    observation = Observation(frame_count - 1, int(identity), (left + right)/2,
                                              (top + bottom)/2, round(person_score, 5), round(score, 5),
                                              label, ' '.join(map(str, bbox)), ' '.join(map(str, badge_box)))
                    writer.writerow(asdict(observation))
        finally:
            stream.close()
    if not frame_count:
        raise RuntimeError(f'No frames were decoded from {video}')
    temp_path.replace(observations_path)
    metadata = {**metadata, 'frames': frame_count}
    if recovery is not None:
        with (observations_path.parent / 'corridor_detections.csv').open('w', encoding='utf-8', newline='') as file:
            writer = csv.writer(file)
            writer.writerow(['frame_index', 'change', 'left', 'top', 'right', 'bottom', 'person_score', 'view'])
            writer.writerows(recovery.events)
        metadata['corridor_changes'] = len(recovery.events)
    scan_path.write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    return metadata


def same_id_segments(observations, max_gap):
    by_id = defaultdict(list)
    for observation in observations:
        by_id[observation.track_id].append(observation)
    for trajectory in by_id.values():
        start = 0
        for index in range(1, len(trajectory)):
            if trajectory[index].frame - trajectory[index - 1].frame > max_gap + 1:
                yield trajectory[start:index]
                start = index
        yield trajectory[start:]


def motion_extent(observations):
    xs, ys = ([o.x for o in observations], [o.y for o in observations])
    return math.hypot(max(xs) - min(xs), max(ys) - min(ys))


def staff_candidates(segments, metadata, threshold):
    fps = metadata['fps']
    repeat_window = max(2, round(fps * 0.6))
    evidence_age = round(fps * 1)
    min_travel = metadata['height'] * 0.075
    # The sample defines a walking subject. Require movement near the actual badge evidence.
    motion_padding = round(fps * 0.24)
    min_local_travel = metadata['height'] * 0.05
    for segment in segments:
        if len(segment) < 3:
            continue
        if motion_extent(segment) < min_travel:
            continue
        hits = [o.frame for o in segment if o.badge_score >= threshold]
        anchors = set()
        for first, middle, last in zip(hits, hits[1:], hits[2:]):
            if last - first > repeat_window:
                continue
            nearby = [o for o in segment if first-motion_padding <= o.frame <= last+motion_padding]
            if motion_extent(nearby) >= min_local_travel:
                anchors.update((first, middle, last))
        anchors = sorted(anchors)
        if not anchors:
            continue
        for observation in segment:
            index = bisect_left(anchors, observation.frame)
            neighbors = anchors[max(index-1, 0):index+1]
            if min(abs(frame - observation.frame) for frame in neighbors) <= evidence_age:
                yield observation


def frame_runs(frames):
    runs = []
    for frame in sorted(frames):
        if not runs or frame > runs[-1][1] + 1:
            runs.append([frame, frame])
        else:
            runs[-1][1] = frame
    return runs


def badge_background(gray, badge_bbox):
    left, top, right, bottom = map(int, badge_bbox.split())
    height, width = gray.shape
    x1, y1 = max(0, left-3), max(0, top-3)
    x2, y2 = min(width, right+3), min(height, bottom+3)
    samples = np.concatenate((gray[y1:top, x1:x2].ravel(), gray[bottom:y2, x1:x2].ravel(),
                              gray[top:bottom, x1:left].ravel(), gray[top:bottom, right:x2].ravel()))
    return float(np.median(samples)) if samples.size else None


def corroborate_locations(observations, metadata, threshold, badge_bottom_view=False):
    matches_by_frame = defaultdict(list)
    inverted = {}
    if badge_bottom_view:
        fixed, variants = badge_templates(Path(__file__).resolve().parent, 'adaptive')
        inverted = {f'{name}:inverted': cv2.rotate(patch, cv2.ROTATE_180) for name, patch in variants.items()}
        inverted['A:180deg'] = cv2.rotate(fixed['A'], cv2.ROTATE_180)
        left, right = (fraction * metadata['width'] for fraction in metadata['corridor'])
        margin = (right-left) * 0.10

    for index, observation in enumerate(observations):
        rotate = (bool(inverted) and observation.y >= metadata['height'] / 2
                  and left + margin <= observation.x <= right - margin and observation.badge_score < 0.82)
        if rotate or (observation.badge_score >= threshold and observation.badge_bbox):
            matches_by_frame[observation.frame].append((index, rotate))
    checked = list(observations)
    rejected = set()
    if not matches_by_frame:
        return checked, rejected
    cap = cv2.VideoCapture(metadata['source'])
    try:
        if not cap.isOpened():
            raise RuntimeError('Cannot reopen the clip for badge location checks.')
        for frame_number in range(max(matches_by_frame) + 1):
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError(f'Cannot recheck badge positions on frame {frame_number}.')
            if frame_number not in matches_by_frame:
                continue
            gray = grayscale(frame)
            for index, try_rotation in matches_by_frame[frame_number]:
                observation = observations[index]
                if try_rotation:
                    bbox = tuple(map(int, observation.bbox.split()))
                    result = match_in_region(gray, chest_region(bbox, metadata['height']), inverted)
                    if result and result[0] >= max(threshold, observation.badge_score):
                        score, template, box = result
                        badge_bbox = ' '.join(map(str, box))
                        background = badge_background(gray, badge_bbox)
                        if background is not None and background >= 96:
                            observation = replace(observation, badge_score=round(score, 5),
                                                  template=template, badge_bbox=badge_bbox)
                            checked[index] = observation
                if observation.badge_score < threshold or not observation.badge_bbox:
                    continue
                level = badge_background(gray, observation.badge_bbox)
                # A is dark on light fabric and B is light on dark fabric in this sample.
                if level is not None and (level >= 96) == observation.template.startswith('A'):
                    continue
                checked[index] = replace(observation, badge_score=-1, template='', badge_bbox='')
                rejected.add((observation.frame, observation.track_id))
    finally:
        cap.release()
    return checked, rejected


def export_positions(candidates, rejected, estimated_frames, output, fps, threshold):
    with (output / 'staff_positions.csv').open('w', encoding='utf-8', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['frame_index', 'time_seconds', 'track_id', 'staff_x_px', 'staff_y_px',
                         'staff_bbox_xyxy', 'person_detection_score', 'badge_x_px', 'badge_y_px',
                         'badge_evidence', 'position_source'])
        for frame, observations in sorted(candidates.items()):
            for observation in sorted(observations, key=lambda item: item.track_id):
                badge_x = badge_y = ''
                estimated = frame in estimated_frames
                if estimated:
                    evidence = 'interpolated_between_tracks'
                elif observation.badge_score >= threshold and observation.badge_bbox:
                    left, top, right, bottom = map(int, observation.badge_bbox.split())
                    badge_x, badge_y = f'{(left+right)/2:.1f}', f'{(top+bottom)/2:.1f}'
                    evidence = 'local_match'
                elif (frame, observation.track_id) in rejected:
                    evidence = 'tracked_context_rejected'
                else:
                    evidence = 'tracked_without_local_match'
                writer.writerow([frame, f'{frame/fps:.3f}', observation.track_id, f'{observation.x:.1f}',
                                 f'{observation.y:.1f}', observation.bbox,
                                 '' if estimated else f'{observation.person_score:.3f}',
                                 badge_x, badge_y, evidence, 'interpolated' if estimated else 'tracked'])


def remove_conflicts(candidates, threshold, fps):
    strong_frames = defaultdict(list)
    for frame, observations in candidates.items():
        for observation in observations:
            if observation.badge_score >= threshold:
                strong_frames[observation.track_id].append(frame)
    withheld_until = {}
    for frame, prior in sorted(candidates.items()):
        observations = [o for o in prior if o.badge_score >= threshold or withheld_until.get(o.track_id, -1) < frame]
        if not observations:
            del candidates[frame]
            continue

        def rank(observation):
            distance = min((abs(frame - hit) for hit in strong_frames[observation.track_id]), default=1000)
            return (observation.badge_score >= threshold, -distance, observation.badge_score, observation.person_score)

        winner = max(observations, key=rank)
        candidates[frame] = [winner]
        if winner.badge_score < threshold or len(observations) < 2:
            continue
        winner_box = np.array(winner.bbox.split(), dtype=float)
        for alternative in observations:
            if alternative is winner or alternative.badge_score >= threshold:
                continue
            other_box = np.array([alternative.bbox.split()], dtype=float)
            if overlap_with(winner_box, other_box)[0] >= 0.32:
                # After an overlap, require the old track to earn its staff evidence again.
                withheld_until[alternative.track_id] = frame + round(fps * 0.6)


def export_results(observations, metadata, output, threshold, recall_mode, single_staff, badge_bottom_view=False):
    observations, rejected = corroborate_locations(observations, metadata, threshold, badge_bottom_view)
    candidates = defaultdict(list)
    check_handoffs = bool(single_staff and metadata.get('corridor'))
    if check_handoffs:
        left, right = (fraction * metadata['width'] for fraction in metadata['corridor'])
        margin = 0.10 * (right - left)
        observations = [o for o in observations if left + margin <= o.x <= right - margin]
    segments = list(same_id_segments(observations, max(1, round(metadata['fps'] * 0.32))))
    if check_handoffs:
        segments = list(split_track_handoffs(segments, metadata['height']))
    baseline = list(staff_candidates(segments, metadata, threshold))
    links, estimated_frames = [], set()
    selected = baseline
    if recall_mode == 'linked':
        selected, links, estimated_frames = recover_staff(segments, baseline, metadata, threshold, motion_extent,
                                                          check_motion=check_handoffs)
    for observation in selected:
        candidates[observation.frame].append(observation)
    fps = metadata['fps']
    if single_staff:
        remove_conflicts(candidates, threshold, fps)
        estimated_frames.intersection_update(candidates)
    with (output / 'staff_frames.csv').open('w', encoding='utf-8', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['frame_index', 'time_seconds', 'result', 'track_ids', 'box_centers_xy',
                         'badge_above_threshold_ids', 'inferred_from_nearby_ids', 'position_source'])
        for frame in range(metadata['frames']):
            matches = sorted(candidates.get(frame, ()), key=lambda o: o.track_id)
            ids = '|'.join(str(o.track_id) for o in matches)
            centers = '|'.join(f'{o.x:.1f},{o.y:.1f}' for o in matches)
            status = 'staff_candidate' if matches else 'no_qualified_track'
            above = '|'.join(str(o.track_id) for o in matches if o.badge_score >= threshold)
            carried = '|'.join(str(o.track_id) for o in matches if o.badge_score < threshold)
            source = 'interpolated' if frame in estimated_frames else 'tracked' if matches else ''
            writer.writerow([frame, f'{frame/fps:.3f}', status, ids, centers, above, carried, source])
    export_positions(candidates, rejected, estimated_frames, output, fps, threshold)
    tracks = defaultdict(list)
    for entries in candidates.values():
        for o in entries:
            tracks[o.track_id].append(o.frame)
    summary = {'frames_analyzed': metadata['frames'], 'fps': fps, 'badge_threshold': threshold, 'badge_mode': metadata['badge_mode'],
               'candidate_frames': len(candidates), 'candidate_frame_ranges': frame_runs(candidates),
               'badge_matches_rejected_by_context': len(rejected), 'recall_mode': recall_mode, 'corridor': metadata.get('corridor'), 'corridor_views': metadata['corridor_views'],
               'interpolated_frames': sorted(estimated_frames), 'supported_links': links, 'single_staff': single_staff,
               'badge_bottom_view': badge_bottom_view,
               'ranges_by_track_id': {track_id: frame_runs(frames) for track_id, frames in sorted(tracks.items())}}
    (output / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('video', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--model', type=Path, default=Path('yolo26n.pt'))
    parser.add_argument('--imgsz', type=int, default=960)
    parser.add_argument('--badge-threshold', type=float, default=0.76)
    parser.add_argument('--badge-mode', choices=('adaptive', 'fixed'), default='adaptive')
    parser.add_argument('--recall-mode', choices=('baseline', 'linked'), default='linked')
    parser.add_argument('--corridor', type=float, nargs=2, metavar=('LEFT', 'RIGHT'),
                        help='Supplement detections in this horizontal band, as fractions of frame width.')
    parser.add_argument('--corridor-views', choices=('standard', 'multi'), default='standard')
    parser.add_argument('--single-staff', action='store_true', help='Use the one-staff assumption stated in the sample.')
    parser.add_argument('--badge-bottom-view', action='store_true', help='Try inverted light-shirt templates in the lower part of the corridor.')
    parser.add_argument('--reuse-observations', action='store_true')
    args = parser.parse_args()
    if not 0 <= args.badge_threshold <= 1:
        parser.error('--badge-threshold must be between 0 and 1')
    if args.corridor and not 0 <= args.corridor[0] < args.corridor[1] <= 1:
        parser.error('--corridor requires 0 <= LEFT < RIGHT <= 1')
    if args.badge_bottom_view and not args.corridor:
        parser.error('--badge-bottom-view requires --corridor LEFT RIGHT')
    args.output.mkdir(parents=True, exist_ok=True)
    observations_path = args.output / 'byte_tracks.csv'
    scan_path = args.output / 'scan.json'
    metadata = {**capture_metadata(args.video), 'badge_mode': args.badge_mode, 'corridor': args.corridor,
                'corridor_views': args.corridor_views}
    if not args.reuse_observations:
        metadata = scan_video(args.video, args.model, args.imgsz, metadata, observations_path, scan_path)
    else:
        recorded = json.loads(scan_path.read_text(encoding='utf-8'))
        recorded.setdefault('badge_mode', 'fixed')
        recorded.setdefault('corridor', None)
        recorded.setdefault('corridor_views', 'standard')
        if any(recorded.get(key) != value for key, value in metadata.items()):
            parser.error('The saved observations do not match this video and badge mode.')
        metadata = recorded
    with observations_path.open(encoding='utf-8', newline='') as file:
        observations = [Observation.from_row(row) for row in csv.DictReader(file)]
    export_results(observations, metadata, args.output, args.badge_threshold, args.recall_mode,
                   args.single_staff, args.badge_bottom_view)


if __name__ == '__main__':
    main()
