"""Bounded video decoding and two-branch evidence extraction."""
import time
import numpy as np
import cv2
import mediapipe as mp
from .config import FACE_MODEL, REGIONS
from .signals import analyze_pulse
from .decision import combine_evidence


def analyze_video(path, detector, max_seconds=20, progress=None):
    started = time.perf_counter()
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError("This file could not be decoded. Try an MP4 video encoded with H.264.")
    fps = cap.get(cv2.CAP_PROP_FPS)
    count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    if not np.isfinite(fps) or fps < 1 or fps > 240:
        cap.release()
        raise ValueError("The video's frame rate is missing or unsupported (expected 1–240 fps).")
    duration = count / fps if count > 0 else max_seconds
    limit = min(float(max_seconds), duration)
    options = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(FACE_MODEL)),
        running_mode=mp.tasks.vision.RunningMode.VIDEO, num_faces=2,
        min_face_detection_confidence=0.6, min_face_presence_confidence=0.6,
        min_tracking_confidence=0.6)
    times, colors, face_widths, brightness, blur, centers = [], [], [], [], [], []
    crops, crop_times, previews = [], [], []
    next_process, next_visual = 0.0, 0.0
    last_t, last_ms, decoded = -1.0, -1, 0
    multi, fallback = 0, False
    previous_rgb, repeated_frames = None, 0
    interval = max(0.5, limit / 12)
    try:
        with mp.tasks.vision.FaceLandmarker.create_from_options(options) as landmarker:
            while decoded < int(fps * max_seconds) + 2:
                ok, frame = cap.read()
                if not ok:
                    break
                raw_t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
                nominal = decoded / fps
                t = raw_t
                if not np.isfinite(t) or t <= last_t:
                    t = nominal
                    fallback = True
                decoded += 1
                if t >= max_seconds:
                    break
                last_t = t
                if t + 1e-6 < next_process:
                    continue
                next_process = t + 1 / min(fps, 30)
                h0, w0 = frame.shape[:2]
                if max(h0, w0) > 720:
                    frame = cv2.resize(frame, (round(w0 * 720 / max(h0, w0)), round(h0 * 720 / max(h0, w0))))
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                if previous_rgb is not None and np.array_equal(rgb, previous_rgb):
                    repeated_frames += 1
                previous_rgb = rgb
                h, w = rgb.shape[:2]
                stamp = max(last_ms + 1, int(round(t * 1000)))
                last_ms = stamp
                faces = landmarker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), stamp).face_landmarks
                times.append(t)
                values = np.full((3, 3), np.nan)
                if len(faces) > 1:
                    multi += 1
                if len(faces) == 1:
                    points = np.array([(p.x * w, p.y * h) for p in faces[0]], dtype=np.float32)
                    x0, y0 = points.min(axis=0)
                    x1, y1 = points.max(axis=0)
                    fw = x1 - x0
                    pad = fw * 0.15
                    left, right = max(0, int(x0 - pad)), min(w, int(x1 + pad))
                    top, bottom = max(0, int(y0 - pad)), min(h, int(y1 + pad))
                    crop = rgb[top:bottom, left:right]
                    overlay = rgb.copy()
                    for ri, (name, indices) in enumerate(REGIONS.items()):
                        polygon = points[indices].astype(np.int32)
                        mask = np.zeros((h, w), np.uint8)
                        cv2.fillConvexPoly(mask, cv2.convexHull(polygon), 255)
                        pixels = rgb[mask > 0]
                        if len(pixels) >= 25 and polygon[:,0].min() >= 0 and polygon[:,1].min() >= 0 and polygon[:,0].max() < w and polygon[:,1].max() < h:
                            values[ri] = pixels.mean(axis=0)
                        cv2.polylines(overlay, [cv2.convexHull(polygon)], True, [(10,180,166),(234,162,54),(115,117,231)][ri], 2)
                    if crop.size and np.isfinite(values).all():
                        face_widths.append(float(fw))
                        gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
                        brightness.append(float(gray.mean()))
                        blur.append(float(cv2.Laplacian(gray, cv2.CV_64F).var()))
                        centers.append(((x0+x1)/2/fw, (y0+y1)/2/fw))
                        if t >= next_visual and len(crops) < 12:
                            crops.append(cv2.resize(crop, (224, 224)))
                            crop_times.append(t)
                            if len(previews) < 3:
                                previews.append({"time": round(t, 2), "image": overlay})
                            next_visual = t + interval
                colors.append(values)
                if progress and len(times) % 15 == 0:
                    progress(min(0.70, 0.70 * t / max(limit, 1)), "Tracking face and measuring skin colour")
    finally:
        cap.release()
    if not crops:
        raise ValueError("No usable single face was found. Use a well-lit clip with one front-facing person, without cuts or overlays.")
    rgb = np.asarray(colors)
    coverage = float(np.isfinite(rgb).all(axis=(1, 2)).mean())
    motion = float(np.median(np.linalg.norm(np.diff(np.array(centers), axis=0), axis=1))) if len(centers) > 1 else 0.0
    quality = {"coverage": coverage, "face_width_px": float(np.median(face_widths)),
               "brightness": float(np.median(brightness)), "blur": float(np.median(blur)),
               "motion": motion, "multiple_face_frames": multi, "timestamp_fallback": fallback,
               "repeated_frame_fraction": repeated_frames / max(1, len(times) - 1)}
    pulse = analyze_pulse(times, colors, quality)
    visual = detector.predict(crops, crop_times, progress)
    decision = combine_evidence(visual, pulse, quality)
    warnings = list(pulse["reasons"])
    if multi:
        warnings.append(f"Excluded {multi} frames containing multiple faces.")
    if coverage < 0.9:
        warnings.append("Face tracking was interrupted; only the longest continuous segment was used for pulse analysis.")
    if duration > max_seconds:
        warnings.append(f"Only the first {max_seconds} seconds were analysed.")
    result = {"schema_version": 1, "decision": decision, "visual": visual, "pulse": pulse,
              "quality": quality, "warnings": warnings,
              "video": {"fps": fps, "duration_seconds": round(duration, 2), "analysed_seconds": round(times[-1], 2), "processed_frames": len(times)},
              "elapsed_seconds": round(time.perf_counter()-started, 2),
              "limitations": ["Academic prototype, not a forensic authenticity certificate.",
                              "Visual scores are uncalibrated and the pretrained image model has not been validated on this video's distribution.",
                              "Pulse presence is not proof of authenticity; absent pulse is not proof of manipulation.",
                              "No clinical heart-rate claim. No measured detection accuracy is claimed."]}
    if progress:
        progress(1.0, "Analysis complete")
    return result, previews
