"""
face_utils.py — Face detection, encoding, and comparison utilities
"""

import cv2
import numpy as np
import face_recognition
from typing import Optional


def encode_face(frame_bgr: np.ndarray) -> Optional[np.ndarray]:
    """
    Given a BGR OpenCV frame, detect and return the first face encoding.
    Returns None if no face is detected.
    """
    # face_recognition uses RGB
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    face_locations = face_recognition.face_locations(rgb, model="hog")
    if not face_locations:
        return None
    encodings = face_recognition.face_encodings(rgb, face_locations)
    if not encodings:
        return None
    return encodings[0]


def compare_faces(known_patients: list, candidate_encoding: np.ndarray,
                  tolerance: float = 0.50) -> Optional[dict]:
    """
    Compare candidate_encoding against a list of known patient dicts.
    Each dict must have 'encoding' (numpy array) and 'patient_id'.

    Returns the best-matching patient dict, or None if no match is found.
    `tolerance` lower = stricter matching.
    """
    if not known_patients:
        return None

    known_encodings = [p["encoding"] for p in known_patients]
    distances = face_recognition.face_distance(known_encodings, candidate_encoding)
    best_idx = int(np.argmin(distances))

    if distances[best_idx] <= tolerance:
        return known_patients[best_idx]
    return None


def draw_face_boxes(frame_bgr: np.ndarray) -> tuple:
    """
    Detect all faces in frame and draw bounding boxes.
    Returns (annotated_frame, face_count).
    """
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    face_locations = face_recognition.face_locations(rgb, model="hog")

    display = frame_bgr.copy()
    for top, right, bottom, left in face_locations:
        cv2.rectangle(display, (left, top), (right, bottom), (0, 200, 120), 2)
        cv2.putText(display, "Face Detected", (left, top - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 120), 2)

    return display, len(face_locations)


def frame_to_pil(frame_bgr: np.ndarray):
    """Convert BGR OpenCV frame to PIL Image (RGB) for Streamlit display."""
    from PIL import Image
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb)
