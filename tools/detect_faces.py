"""Detect face boxes for the two face datasets and store them as small CSV files.

Why this exists
---------------
* Datasets/yaleB_extended holds the *full-frame* Extended Yale B images: room
  background, clothes and other people are in view, and each subject was shot
  in front of a different background. 1-NN on two 30-pixel background strips
  (no face pixels) identifies the subject ~99% of the time, so accuracy on the
  full frame measures background recognition, not face recognition.
* Datasets/yalefaces images are 320x243 with wall and shoulders around a face
  whose position varies from image to image.

Cropping to the face removes both problems and reproduces the standard
"cropped" setting used in the Eigenfaces/Fisherfaces literature (the official
Cropped Extended Yale B download link is no longer online).

Outputs (read by the face-recognition notebook; it needs no OpenCV):
* Datasets/faceboxes_yaleB.csv      subject, pose, x, y, w, h  (one row per subject)
    Frontal pose only, like the cropped benchmark (64 illuminations/subject).
    Camera and head are fixed while only the light changes, so one detection on
    the frontally lit image (A+000E+00) is used for all 64 images. yaleB16's
    files are numbered P01-P09 instead of P00-P08 (its P01 is frontal), so
    "frontal" = lowest pose index present.
* Datasets/faceboxes_yalefaces.csv  subject, file, x, y, w, h  (one row per image)

Requires opencv-python(-headless) 4.x for the Haar cascade.
Run from the repository root:  python tools/detect_faces.py
"""
import csv
import os

import cv2

CASCADE = cv2.CascadeClassifier(os.path.join(cv2.data.haarcascades,
                                             "haarcascade_frontalface_default.xml"))


def largest_face(path, min_size):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:                                   # Yale Faces are GIFs: OpenCV cannot read them
        from PIL import Image
        import numpy as np
        img = np.asarray(Image.open(path).convert("L"))
    faces = CASCADE.detectMultiScale(img, scaleFactor=1.05, minNeighbors=5, minSize=min_size)
    if len(faces) == 0:
        return None
    return tuple(int(v) for v in max(faces, key=lambda b: b[2] * b[3]))


def write(path, header, rows):
    with open(path, "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(header)
        wr.writerows(rows)


# Extended Yale B: one box per subject, frontal pose
root = "Datasets/yaleB_extended"
rows, missing = [], []
for subj in sorted(d for d in os.listdir(root) if d.startswith("yaleB")):
    frontal = min(f.split("_")[1][:3] for f in os.listdir(os.path.join(root, subj)))
    box = largest_face(os.path.join(root, subj, f"{subj}_{frontal}A+000E+00.pgm"), (40, 40))
    (rows.append((subj, frontal) + box) if box else missing.append(subj))
write("Datasets/faceboxes_yaleB.csv", ["subject", "pose", "x", "y", "w", "h"], rows)
print(f"Extended Yale B: {len(rows)} boxes, no face found for {missing}")

# Yale Faces: one box per image
root = "Datasets/yalefaces"
rows, missing = [], []
for subj in sorted(os.listdir(root)):
    for f in sorted(os.listdir(os.path.join(root, subj))):
        box = largest_face(os.path.join(root, subj, f), (60, 60))
        (rows.append((subj, f) + box) if box else missing.append(f))
write("Datasets/faceboxes_yalefaces.csv", ["subject", "file", "x", "y", "w", "h"], rows)
print(f"Yale Faces: {len(rows)} boxes, no face found for {missing}")
