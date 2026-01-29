# analytics/tracking.py
import math
from collections import defaultdict

trackers = {}
track_id = 0
counts = defaultdict(int)
history = defaultdict(list)

def centroid(box):
    x1, y1, x2, y2 = box
    return ((x1+x2)//2, (y1+y2)//2)

def distance(c1, c2):
    return math.hypot(c1[0]-c2[0], c1[1]-c2[1])

def update_tracks(detections):
    global track_id
    anomalies = []

    for det in detections:
        c = centroid(det)
        matched = False

        for tid, prev in trackers.items():
            if distance(c, prev) < 50:
                trackers[tid] = c
                history[tid].append(c)
                matched = True
                break

        if not matched:
            trackers[track_id] = c
            history[track_id].append(c)
            counts["vehicles"] += 1
            track_id += 1

    for tid, pts in history.items():
        if len(pts) > 5 and distance(pts[-1], pts[-5]) < 5:
            anomalies.append(("sudden_stop", pts[-1]))

    return anomalies
