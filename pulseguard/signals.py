"""Experimental pulse extraction. These measurements are not medical estimates."""
from itertools import combinations
import numpy as np
from scipy import signal


def pos_wave(rgb, fs):
    """Sliding-window plane-orthogonal-to-skin projection (Wang et al.)."""
    rgb = np.asarray(rgb, dtype=float)
    width = max(8, int(round(1.6 * fs)))
    wave, counts = np.zeros(len(rgb)), np.zeros(len(rgb))
    for end in range(width, len(rgb) + 1):
        start = end - width
        patch = rgb[start:end]
        normalized = patch / np.maximum(patch.mean(axis=0), 1e-8) - 1
        s1 = normalized[:, 1] - normalized[:, 2]
        s2 = normalized[:, 1] + normalized[:, 2] - 2 * normalized[:, 0]
        h = s1 + (s1.std() / max(s2.std(), 1e-8)) * s2
        wave[start:end] += h - h.mean()
        counts[start:end] += 1
    wave /= np.maximum(counts, 1)
    sos = signal.butter(3, [0.7, 3.0], btype="bandpass", fs=fs, output="sos")
    return signal.sosfiltfilt(sos, signal.detrend(wave))


def longest_valid_run(valid):
    bounds = np.flatnonzero(np.diff(np.r_[False, valid, False].astype(int)))
    if not len(bounds):
        return 0, 0
    starts, ends = bounds[::2], bounds[1::2]
    best = int(np.argmax(ends - starts))
    return int(starts[best]), int(ends[best])


def analyze_pulse(times, rgb, quality):
    """Use only the longest uninterrupted segment; never bridge missing faces."""
    times, rgb = np.asarray(times), np.asarray(rgb)
    result = {"usable": False, "status": "Unavailable", "reasons": [],
              "bpm": None, "agreement": None, "regions": [],
              "times": [], "waves": {}, "frequencies": [], "spectra": {},
              "segment_seconds": 0.0, "method": "POS + 0.7–3.0 Hz band-pass"}
    if quality.get("repeated_frame_fraction", 0) > 0.95:
        result["reasons"].append("Almost all decoded frames are identical; a frozen video cannot supply pulse evidence.")
        return result
    valid = np.isfinite(rgb).all(axis=(1, 2)) if rgb.size else np.zeros(len(times), bool)
    start, end = longest_valid_run(valid)
    if end - start < 3 or times[end - 1] - times[start] < 8:
        result["reasons"].append("At least 8 continuous seconds of one visible face are needed for pulse analysis.")
        return result
    t = times[start:end]
    dt = np.diff(t)
    fs = 1 / np.median(dt)
    if fs < 12 or np.std(dt) / np.mean(dt) > 0.10:
        result["reasons"].append("Frame timing is too slow or irregular for this pulse method.")
        return result
    # Resample from decoded presentation timestamps to a uniform temporal grid.
    grid = np.arange(t[0], t[-1], 1 / fs)
    result["segment_seconds"] = round(float(t[-1] - t[0]), 2)
    names = ["Forehead", "Left cheek", "Right cheek"]
    waves, peaks, concentrations = [], [], []
    for i, name in enumerate(names):
        values = np.column_stack([np.interp(grid, t, rgb[start:end, i, c]) for c in range(3)])
        if np.max(values.std(axis=0) / np.maximum(values.mean(axis=0), 1)) < 0.0001:
            result["reasons"].append("Colour variation is too small; a repeated still image cannot supply pulse evidence.")
            return result
        wave = pos_wave(values, fs)
        if wave.std() < 1e-7:
            result["reasons"].append("Pulse projection has negligible amplitude.")
            return result
        f, p = signal.periodogram(wave, fs=fs, window="hann")
        band = (f >= 0.7) & (f <= 3.0)
        idx = np.flatnonzero(band)[np.argmax(p[band])]
        peak = float(f[idx])
        concentration = float(p[band & (np.abs(f - peak) <= 0.15)].sum() / max(p[band].sum(), 1e-12))
        peaks.append(peak * 60)
        concentrations.append(concentration)
        waves.append(wave)
        result["regions"].append({"region": name, "peak_bpm": round(peak * 60, 1), "spectral_concentration": round(concentration, 3)})
        result["waves"][name] = np.round(wave / max(wave.std(), 1e-8), 4).tolist()
        result["spectra"][name] = np.round(p[band] / max(p[band].max(), 1e-12), 5).tolist()
    pair_coherence = []
    for a, b in combinations(waves, 2):
        # Multiple overlapping segments are essential; a single segment gives coherence=1.
        freq, coh = signal.coherence(a, b, fs=fs, nperseg=min(int(3 * fs), len(a) // 3))
        around_peak = np.abs(freq - np.median(peaks) / 60) <= 0.35
        pair_coherence.append(float(np.nanmean(coh[around_peak])))
    agreement = float(np.mean(pair_coherence))
    result.update({"times": np.round(grid, 3).tolist(), "frequencies": np.round(f[band], 4).tolist(),
                   "agreement": round(agreement, 3), "peak_spread_bpm": round(float(np.ptp(peaks)), 1)})
    if np.median(concentrations) < 0.45:
        result["reasons"].append("Pulse spectra do not contain a sufficiently concentrated peak.")
    if quality["face_width_px"] < 90:
        result["reasons"].append("The face is too small for dependable skin measurements.")
    if quality["motion"] > 0.025:
        result["reasons"].append("Face movement may dominate the colour signal.")
    if quality["brightness"] < 40 or quality["brightness"] > 225:
        result["reasons"].append("Lighting is too dark or bright for reliable pulse extraction.")
    if quality["blur"] < 15:
        result["reasons"].append("The face is too blurred for this pulse analysis.")
    if quality.get("timestamp_fallback", False):
        result["reasons"].append("Reliable presentation timestamps were unavailable; pulse timing cannot be verified.")
    result["usable"] = not result["reasons"]
    if result["usable"]:
        consistent = np.ptp(peaks) <= 12 and agreement >= 0.5
        result["status"] = "Consistent" if consistent else "Inconsistent"
        if consistent:
            result["bpm"] = round(float(np.median(peaks)), 1)
    else:
        result["status"] = "Low quality"
    return result
