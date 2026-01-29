import streamlit as st
import cv2
import numpy as np
import math
import time
import os
import tempfile
from ultralytics import YOLO
from collections import defaultdict
from sklearn.cluster import DBSCAN

# =====================================================
# PATHS
# =====================================================
MODEL_PATH = r"D:\car_segmentation_using_yolov8n-seg-main\vehicle_analytics_app\models\best_1.pt"
VIDEO_PATH = r"D:\car_segmentation_using_yolov8n-seg-main\vehicle_analytics_app\temp\input.mp4"

# =====================================================
# LOAD MODEL
# =====================================================
model = YOLO(MODEL_PATH)

# =====================================================
# GLOBAL STATE
# =====================================================
trackers = {}
track_id = 0
counts = defaultdict(int)
history = defaultdict(list)
cluster_points = []
anomaly_points = []

# =====================================================
# HELPER FUNCTIONS
# =====================================================
def centroid(box):
    x1, y1, x2, y2 = box
    return ((x1 + x2) // 2, (y1 + y2) // 2)

def distance(p1, p2):
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])

def frame_difference(f1, f2):
    return np.mean(cv2.absdiff(f1, f2))

# =====================================================
# TRACKING + COUNTING + ANOMALY
# =====================================================
def update_tracking(detections):
    global track_id

    for box in detections:
        c = centroid(box)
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

        cluster_points.append(c)

    # anomaly: sudden stop
    for tid, pts in history.items():
        if len(pts) > 5:
            if distance(pts[-1], pts[-5]) < 5:
                anomaly_points.append(pts[-1])

# =====================================================
# INSTANCE SEGMENTATION DRAW (CORRECT)
# =====================================================
def draw_instance_masks(frame, result, alpha=0.4):
    overlay = frame.copy()
    output = frame.copy()

    if result.masks is None or result.boxes is None:
        return frame

    for i, mask in enumerate(result.masks.xy):
        box = result.boxes.xyxy[i].cpu().numpy().astype(int)

        pts = np.array(mask, dtype=np.int32)
        color = np.random.randint(0, 255, size=3).tolist()

        cv2.fillPoly(overlay, [pts], color)
        cv2.rectangle(output, (box[0], box[1]), (box[2], box[3]), color, 2)

    cv2.addWeighted(overlay, alpha, output, 1 - alpha, 0, output)
    return output

# =====================================================
# IMAGE STITCHING + FALLBACK
# =====================================================
def stitch_images(frames):
    resized = [cv2.resize(f, (640, 360)) for f in frames]
    stitcher = cv2.Stitcher_create()
    status, pano = stitcher.stitch(resized)
    if status == cv2.Stitcher_OK:
        return pano
    return None

def mosaic_images(frames):
    resized = [cv2.resize(f, (320, 240)) for f in frames]
    while len(resized) < 4:
        resized.append(resized[-1])
    top = np.hstack(resized[:2])
    bottom = np.hstack(resized[2:4])
    return np.vstack((top, bottom))

# =====================================================
# CLUSTERING
# =====================================================
def run_clustering(points):
    if len(points) < 10:
        return None
    pts = np.array(points)
    labels = DBSCAN(eps=40, min_samples=5).fit_predict(pts)
    return pts, labels

# =====================================================
# STREAMLIT UI
# =====================================================
st.set_page_config(layout="wide")
st.title("🚗 Vehicle Segmentation & Video Analytics System")

mode = st.radio(
    "Select Mode",
    ["Real-Time Vehicle Segmentation", "Offline Analytics Outputs"]
)

# =====================================================
# REAL-TIME SEGMENTATION
# =====================================================
if mode == "Real-Time Vehicle Segmentation":

    cap = cv2.VideoCapture(VIDEO_PATH)
    stframe = st.empty()

    fps_limit = st.slider("FPS Limit", 1, 30, 15)
    delay = 1 / fps_limit

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        result = model(frame)[0]
        output = draw_instance_masks(frame, result)
        stframe.image(output, channels="BGR")
        time.sleep(delay)

    cap.release()
    st.success("Real-time segmentation completed")

# =====================================================
# OFFLINE ANALYTICS OUTPUTS
# =====================================================
else:
    cap = cv2.VideoCapture(VIDEO_PATH)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))

    seg_video_path = os.path.join(tempfile.gettempdir(), "segmented_vehicles.mp4")
    writer = cv2.VideoWriter(
        seg_video_path,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height)
    )

    stitch_frames = []

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        result = model(frame)[0]
        seg_frame = draw_instance_masks(frame, result)

        detections = []
        if result.boxes is not None:
            for box in result.boxes.xyxy.cpu().numpy():
                detections.append(box.astype(int))

        update_tracking(detections)
        writer.write(seg_frame)

        if len(stitch_frames) == 0:
            stitch_frames.append(frame)
        elif len(stitch_frames) < 6:
            if frame_difference(stitch_frames[-1], frame) > 15:
                stitch_frames.append(frame)

    cap.release()
    writer.release()

    # ================= OUTPUTS =================
    st.subheader("1️⃣ Vehicle Segmentation Output")
    st.video(seg_video_path)

    st.subheader("2️⃣ Vehicle Counting Output")
    st.metric("Total Vehicles Detected", counts["vehicles"])

    st.subheader("3️⃣ Video Analytics Output")
    st.write(f"Tracked Vehicles: {len(trackers)}")
    st.write(f"Anomalies Detected: {len(anomaly_points)}")

    st.subheader("4️⃣ Image Stitching / Spatial Reconstruction")
    pano = stitch_images(stitch_frames)
    if pano is None:
        pano = mosaic_images(stitch_frames)
        st.info("Panorama failed → mosaic fallback used")
    st.image(pano, channels="BGR")

    st.subheader("5️⃣ Clustering / Pattern Discovery")
    clustered = run_clustering(cluster_points)
    if clustered:
        pts, labels = clustered
        st.scatter_chart({
            "x": pts[:, 0],
            "y": pts[:, 1],
            "cluster": labels
        })
    else:
        st.warning("Not enough data for clustering")
