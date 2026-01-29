# stitching/stitcher.py
import cv2
import imutils

def stitch_images(images):
    stitcher = cv2.Stitcher_create()
    status, stitched = stitcher.stitch(images)
    if status == cv2.Stitcher_OK:
        return imutils.resize(stitched, width=900)
    return None
