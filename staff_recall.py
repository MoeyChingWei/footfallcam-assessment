"""Recover missing observations from nearby, spatially consistent track fragments."""

from collections import defaultdict
from dataclasses import replace
import math


def velocity(observations):
    first, last = observations[0], observations[-1]
    duration = last.frame - first.frame
    return (last.x - first.x) / duration, (last.y - first.y) / duration


def connection_cost(before, after, scale):
    last, first = before[-1], after[0]
    gap = first.frame - last.frame
    dx, dy = first.x - last.x, first.y - last.y
    if math.hypot(dx, dy) > scale * (30 * gap + 20):
        return None
    heights = []
    for observation in (last, first):
        _, top, _, bottom = map(int, observation.bbox.split())
        heights.append(bottom - top)
    if min(heights) < scale * 35 or max(heights) > 2.2 * min(heights):
        return None

    outgoing = velocity(before[-4:])
    incoming = velocity(after[:4])
    speed_before, speed_after = math.hypot(*outgoing), math.hypot(*incoming)
    if min(speed_before, speed_after) < scale * 4:
        return None
    agreement = sum(a * b for a, b in zip(outgoing, incoming)) / (speed_before * speed_after)
    if agreement < 0.15 or dx * outgoing[0] + dy * outgoing[1] < -30 * scale * scale:
        return None
    errors = [math.hypot(dx - velocity_x * gap, dy - velocity_y * gap)
              for velocity_x, velocity_y in (outgoing, incoming)]
    if min(errors) > 45 * scale or max(errors) > 76.5 * scale:
        return None
    return sum(errors) / 2 + 2 * scale * (gap - 1)


def connect_segments(segments, max_gap, scale):
    starts = defaultdict(list)
    for index, segment in enumerate(segments):
        if len(segment) >= 3:
            starts[segment[0].frame].append(index)
    following = defaultdict(list)
    preceding = defaultdict(list)
    for index, segment in enumerate(segments):
        if len(segment) < 3:
            continue
        last = segment[-1].frame
        for frame in range(last + 1, last + max_gap + 1):
            for neighbor in starts.get(frame, ()):
                cost = connection_cost(segment, segments[neighbor], scale)
                if cost is not None:
                    following[index].append((cost, neighbor))
                    preceding[neighbor].append((cost, index))

    links = {}
    for index, options in following.items():
        options.sort()
        cost, neighbor = options[0]
        reverse = sorted(preceding[neighbor])
        if reverse[0][1] != index:
            continue
        # A nearly tied alternative is too ambiguous to transfer staff evidence.
        if (len(options) > 1 and options[1][0] - cost < 8 * scale
                or len(reverse) > 1 and reverse[1][0] - cost < 8 * scale):
            continue
        links[index] = neighbor

    successors = set(links.values())
    for index, segment in enumerate(segments):
        if index in successors:
            continue
        chain = list(segment)
        chain_ids = [segment[0].track_id]
        while index in links:
            index = links[index]
            chain.extend(segments[index])
            chain_ids.append(segments[index][0].track_id)
        yield chain, chain_ids


def split_track_handoffs(segments, image_height):
    scale = image_height / 720
    for segment in segments:
        start = 0
        for index in range(1, len(segment)):
            prev, current = segment[index - 1:index + 1]
            elapsed = current.frame - prev.frame
            dx, dy = current.x - prev.x, current.y - prev.y
            _, top, _, bottom = map(int, prev.bbox.split())
            _, new_top, _, new_bottom = map(int, current.bbox.split())
            low, high = sorted((bottom - top, new_bottom - new_top))
            abrupt_grow = high >= 1.6 * low and abs(dy) >= max(18 * scale, 0.2 * low)
            recent = segment[max(start, index - 4):index]
            recent_dx = abs(velocity(recent)[0]) if len(recent) >= 2 else 0
            sideways_jump = (elapsed >= 2 and abs(dx) >= 39 * scale and recent_dx < 4 * scale)
            if elapsed <= 4 and (abrupt_grow or sideways_jump):
                yield segment[start:index]
                start = index
        yield segment[start:]


def continues_moving(chain, last, fps, min_motion, motion_extent):
    future = [o for o in chain if last <= o.frame <= last + round(0.28 * fps)]
    return len(future) < 4 or motion_extent(future) >= 0.4 * min_motion


def find_anchors(chain, threshold, fps, min_motion, motion_extent, check_motion):
    repeat_window = round(0.6 * fps)
    padding = round(0.24 * fps)
    nearby_window = round(0.32 * fps)
    strong = [item for item in chain if item.badge_score >= threshold]
    anchors = set()
    for index, item in enumerate(strong):
        for later in strong[index + 1:]:
            if later.frame - item.frame > repeat_window:
                break
            nearby = [o for o in chain if item.frame - padding <= o.frame <= later.frame + padding]
            if (motion_extent(nearby) >= min_motion
                    and (not check_motion or continues_moving(chain, later.frame, fps, min_motion, motion_extent))):
                anchors.update((item.frame, later.frame))
        if item.badge_score >= max(threshold, 0.86):
            nearby = [o for o in chain if abs(o.frame - item.frame) <= nearby_window]
            if (motion_extent(nearby) >= min_motion
                    and (not check_motion or continues_moving(chain, item.frame, fps, min_motion, motion_extent))
                    and any(o.frame != item.frame and o.badge_score >= max(0.71, threshold - 0.05) for o in nearby)):
                anchors.add(item.frame)
    return anchors


def interpolate(before, after, frame):
    ratio = (frame - before.frame) / (after.frame - before.frame)
    bounds = [round(int(a) + ratio * (int(b) - int(a)))
              for a, b in zip(before.bbox.split(), after.bbox.split(), strict=True)]
    left, top, right, bottom = bounds
    return replace(before, frame=frame, x=(left + right) / 2, y=(top + bottom) / 2,
                   bbox=' '.join(map(str, bounds)), person_score=-1, badge_score=-1, template='', badge_bbox='')


def recover_staff(segments, baseline, metadata, threshold, motion_extent, check_motion=False):
    fps, height, width = metadata['fps'], metadata['height'], metadata['width']
    scale = height / 720
    gap_limit = max(2, round(fps * 0.24))
    evidence_span = int(fps * 1.5)
    tracked = {(o.frame, o.track_id): o for o in baseline}
    proposals = defaultdict(list)
    supported_links = []
    for chain, chain_ids in connect_segments(segments, gap_limit, scale):
        if len(chain) < 3 or motion_extent(chain) < height * 0.075:
            continue
        anchors = find_anchors(chain, threshold, fps, height * 0.05, motion_extent, check_motion)
        if not anchors:
            continue
        keep = [o for o in chain if min(abs(o.frame - anchor) for anchor in anchors) <= evidence_span]
        tracked.update({(o.frame, o.track_id): o for o in keep})
        if len(chain_ids) > 1:
            supported_links.append(chain_ids)
        for before, after in zip(keep, keep[1:]):
            gap = after.frame - before.frame
            if not 2 <= gap <= gap_limit:
                continue
            if not all(width * 0.04 < o.x < width * 0.96 and height * 0.042 < o.y < height * 0.958
                       for o in (before, after)):
                continue
            if math.hypot(after.x - before.x, after.y - before.y) > 32 * scale * gap:
                continue
            for frame in range(before.frame + 1, after.frame):
                proposals[frame].append(interpolate(before, after, frame))
    observed_frames = {o.frame for o in tracked.values()}
    estimated = [items[0] for frame, items in proposals.items()
                 if frame not in observed_frames and len(items) == 1]
    confirmed = sorted((*tracked.values(), *estimated), key=lambda o: (o.frame, o.track_id))
    return confirmed, supported_links, {o.frame for o in estimated}
