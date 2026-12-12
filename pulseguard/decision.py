"""Transparent, uncalibrated evidence rules. No learned fusion classifier."""


def combine_evidence(visual, pulse, quality):
    score = visual["mean_fake_score"]
    if quality.get("repeated_frame_fraction", 0) > 0.95:
        return {"label": "Inconclusive", "tone": "warning", "reason": "This appears to be a frozen video. Image-model scores are shown for inspection, but this input cannot support a temporal video assessment."}
    if quality["coverage"] < 0.7 or visual["frames"] < 4 or quality["face_width_px"] < 60 or quality["blur"] < 10:
        return {"label": "Inconclusive", "tone": "warning", "reason": "Too few clear, usable face frames for a stable visual assessment."}
    if score >= 0.75 and visual["fake_vote_fraction"] >= 0.75:
        return {"label": "Potential manipulation", "tone": "error", "reason": "The visual model flags most sampled frames. Pulse evidence cannot establish authenticity or override this flag."}
    if score <= 0.25 and visual["real_vote_fraction"] >= 0.75:
        if pulse["usable"] and pulse["status"] == "Inconsistent":
            return {"label": "Inconclusive", "tone": "warning", "reason": "Visual scores show low suspicion, but regional pulse signals disagree. Motion, lighting, or manipulation can cause this; the prototype cannot resolve it."}
        return {"label": "Low visual suspicion", "tone": "success", "reason": "The visual model gives low manipulation scores. This is not proof that the video is genuine. " + ("Pulse signals are mutually consistent, but deepfakes can preserve them." if pulse["usable"] else "Usable pulse evidence is unavailable, so this assessment is visual only.")}
    return {"label": "Inconclusive", "tone": "warning", "reason": "Visual scores are intermediate or disagree across frames. More evidence is needed."}
