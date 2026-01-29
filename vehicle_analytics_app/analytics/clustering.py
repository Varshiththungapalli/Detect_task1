# analytics/clustering.py
import numpy as np
from sklearn.cluster import DBSCAN

def cluster_points(points):
    if len(points) < 5:
        return None
    pts = np.array(points)
    labels = DBSCAN(eps=40, min_samples=5).fit_predict(pts)
    return pts, labels
