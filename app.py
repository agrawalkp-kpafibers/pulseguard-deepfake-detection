"""Run with: python -m streamlit run app.py"""
import hashlib
import json
from pathlib import Path
import tempfile
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from pulseguard.config import ROOT, COLLEGE, FACE_MODEL, VISUAL_MODEL_DIR

st.set_page_config(page_title="PulseGuard | Video evidence lab", page_icon="◉", layout="wide")
st.markdown("""<style>
.block-container {max-width:1220px;padding-top:4rem;padding-bottom:3rem}
h1 {font-size:2.65rem!important;letter-spacing:-1.5px;font-weight:750!important}
h2 {font-size:1.55rem!important;letter-spacing:-.4px}
h3 {font-size:1.1rem!important}
[data-testid="stMetric"] {background:#fff;border:1px solid #e0e6ee;border-radius:12px;padding:18px}
[data-testid="stMetricLabel"] {font-size:.92rem}
[data-testid="stFileUploader"] {border-radius:12px}
.eyebrow {font-size:.78rem;font-weight:700;letter-spacing:2px;color:#087f8c;margin-bottom:8px}
.lede {font-size:1.15rem;color:#52637b;max-width:790px;line-height:1.65}
.tag {display:inline-block;background:#e5f3f3;color:#096d76;padding:5px 11px;border-radius:20px;font-size:.8rem;margin-right:6px}
.step {padding:20px 22px;border:1px solid #e0e6ee;border-radius:12px;background:white;min-height:145px}
.step p {color:#52637b;line-height:1.6;font-size:1rem}
[data-testid="stSidebar"] {border-right:1px solid #e0e6ee}
</style>""", unsafe_allow_html=True)

with st.sidebar:
    st.image(str(ROOT / "assets" / "image1.jpeg"), width=180)
    st.caption(COLLEGE)
    st.divider()
    st.markdown("### Video evidence lab")
    st.write("Sixth-semester CSE mini-project")
    st.caption("Visual classification + experimental pulse analysis")
    st.divider()
    st.markdown("**For a useful recording**")
    st.markdown("• One person facing the camera\n\n• 10–30 seconds, ideally 25–30 fps\n\n• Even lighting and minimal movement\n\n• Original video, without cuts or filters")
    st.divider()
    st.caption("Videos are processed on this computer. Temporary uploads are deleted after analysis. Downloaded results stay wherever you save them.")

st.markdown('<div class="eyebrow">PULSEGUARD / ACADEMIC PROTOTYPE</div>', unsafe_allow_html=True)
st.title("Look beyond the pixels.")
st.markdown('<p class="lede">Explore a video through two kinds of evidence: visual manipulation scores and subtle colour changes across the face.</p>', unsafe_allow_html=True)
st.markdown('<span class="tag">Local processing</span><span class="tag">Visible evidence</span><span class="tag">Quality-aware analysis</span>', unsafe_allow_html=True)
st.write("")

evaluation_path = ROOT / 'evaluation' / 'results' / 'metrics.json'
if evaluation_path.exists():
    measured = json.loads(evaluation_path.read_text())
    if measured.get('visual_accuracy') is not None:
        st.warning(f"Model improvement needed: this visual baseline achieved {measured['visual_accuracy']:.0%} accuracy on a small test of {measured['processed_videos']} labelled videos at a 0.5 threshold. Treat its predictions as experimental.")


@st.cache_resource(show_spinner=False)
def get_detector():
    from pulseguard.visual import VisualDetector
    return VisualDetector()


def chart(series, x, xlabel, ylabel, limits=None):
    fig = go.Figure()
    for (name, values), color in zip(series.items(), ["#087f8c", "#d69a31", "#7375e7"]):
        fig.add_trace(go.Scatter(x=x, y=values, name=name, line=dict(color=color, width=2)))
    fig.update_layout(height=310, margin=dict(l=12,r=12,t=20,b=10),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="white",
                      xaxis_title=xlabel, yaxis_title=ylabel,
                      legend=dict(orientation="h", y=1.17), font=dict(color="#172b4d",size=13))
    if limits:
        fig.update_yaxes(range=limits)
    fig.update_xaxes(gridcolor="#edf0f4")
    fig.update_yaxes(gridcolor="#edf0f4")
    return fig


if not FACE_MODEL.exists() or not (VISUAL_MODEL_DIR / "model.safetensors").exists():
    st.error("Model files are missing. Run Setup.ps1 before opening PulseGuard.")
    st.stop()

upload_col, settings_col = st.columns([2.2, 1], gap="large")
with upload_col:
    st.subheader("Analyse a face video")
    uploaded = st.file_uploader("Choose a video", type=["mp4", "mov", "avi", "mkv", "webm"], help="Up to 100 MB. Start with a short MP4.")
with settings_col:
    st.subheader("Analysis window")
    max_seconds = st.select_slider("Process the first", options=[10, 15, 20, 30], value=20, format_func=lambda x:f"{x} seconds")
    st.caption("The visual branch samples up to 12 face images. Pulse analysis reads the intervening frames.")

current_key = (hashlib.sha256(uploaded.getbuffer()).hexdigest(), max_seconds) if uploaded else None
if st.session_state.get("result_key") != current_key:
    st.session_state.pop("analysis", None)
    st.session_state.pop("previews", None)

if uploaded:
    with st.expander("Preview your video"):
        st.video(uploaded)

run = st.button("Analyse video", type="primary", disabled=uploaded is None, use_container_width=False)
if run and uploaded:
    from pulseguard.pipeline import analyze_video
    bar = st.progress(0, text="Loading the visual model")
    tmp_path = None
    try:
        detector = get_detector()
        with tempfile.NamedTemporaryFile(suffix=Path(uploaded.name).suffix.lower(), delete=False) as tmp:
            tmp.write(uploaded.getbuffer())
            tmp_path = Path(tmp.name)
        result, previews = analyze_video(tmp_path, detector, max_seconds, lambda p,t:bar.progress(min(1.0,float(p)), text=t))
        # The original video is not written into results or sent to an external service.
        result["input_sha256"] = current_key[0]
        st.session_state.update(analysis=result, previews=previews, result_key=current_key)
    except ValueError as exc:
        st.error(str(exc))
    except Exception:
        st.error("Analysis could not finish. Close other heavy applications and try a short MP4. If this continues, run Setup.ps1 to check the installation.")
        import logging
        logging.exception("PulseGuard analysis failed")
    finally:
        if tmp_path:
            tmp_path.unlink(missing_ok=True)
        bar.empty()

if "analysis" not in st.session_state:
    st.write("")
    cols = st.columns(3, gap="medium")
    for col, title, desc in zip(cols, ["Inspect the face", "Compare the signals", "Review the evidence"], ["A pretrained vision model assesses sampled face images for signs associated with generated content.", "Pulse extraction compares colour changes in the forehead and both cheeks over time.", "See each branch, its quality checks, and a transparent combined assessment."]):
        with col:
            st.markdown(f'<div class="step"><h3>{title}</h3><p>{desc}</p></div>', unsafe_allow_html=True)
    st.info("A pulse does not prove a video is real. This prototype can also return an inconclusive result.")
else:
    r = st.session_state.analysis
    st.divider()
    getattr(st, r["decision"]["tone"])(f"**{r['decision']['label']}** — {r['decision']['reason']}")
    a,b,c,d = st.columns(4)
    a.metric("Visual manipulation score", f"{r['visual']['mean_fake_score']:.2f} / 1")
    b.metric("Pulse evidence", r["pulse"]["status"])
    c.metric("Face tracking coverage", f"{r['quality']['coverage']:.0%}")
    d.metric("Processing time", f"{r['elapsed_seconds']:.1f} s")
    st.caption("Model scores are not calibrated probabilities. Pulse quality thresholds are experimental and are not trained deepfake decision boundaries.")
    overview, pulse_tab, quality_tab, method_tab = st.tabs(["Visual evidence", "Pulse signals", "Quality & export", "How it works"])
    with overview:
        st.subheader("Visual scores across the clip")
        frames = r["visual"]["frame_scores"]
        fig = chart({"Manipulation score":[x["fake_score"] for x in frames]}, [x["time_seconds"] for x in frames], "Time in video (seconds)", "Model score", [0,1])
        fig.add_hrect(y0=0.25, y1=0.75, fillcolor="#e9b44c", opacity=0.09, line_width=0)
        st.plotly_chart(fig, use_container_width=True)
        st.caption("The shaded band is the prototype's inconclusive score range (0.25–0.75). Thresholds have not been calibrated on a validation dataset.")
        st.subheader("Tracked skin regions")
        previews = st.session_state.previews
        columns = st.columns(len(previews))
        for col, item in zip(columns, previews):
            col.image(item["image"], caption=f"{item['time']:.2f} s · forehead and cheeks", use_container_width=True)
        st.caption("These outlines show where skin colour was measured. They are not a heatmap of the classifier's reasoning.")
    with pulse_tab:
        p = r["pulse"]
        if p["waves"]:
            st.subheader("Regional colour-derived waveforms")
            st.plotly_chart(chart(p["waves"],p["times"],"Time in video (seconds)","Standardised amplitude"), use_container_width=True)
            st.plotly_chart(chart(p["spectra"],p["frequencies"],"Frequency (Hz)","Relative spectral power"),use_container_width=True)
            st.dataframe(pd.DataFrame(p["regions"]), hide_index=True, use_container_width=True)
            st.write(f"Mean regional coherence: **{p['agreement']:.2f}** · Continuous segment: **{p['segment_seconds']:.1f} seconds**")
            if p["bpm"] is not None:
                st.write(f"Dominant shared pulse-band frequency: **{p['bpm']:.1f} cycles/minute**")
            st.caption("Peaks can arise from motion or lighting. These are experimental signal measurements, not a medical heart-rate reading or evidence of authenticity.")
        else:
            st.info("No usable continuous pulse segment was available.")
        for reason in p["reasons"]:
            st.warning(reason)
    with quality_tab:
        for warning in r["warnings"]:
            st.warning(warning)
        st.dataframe(pd.DataFrame([{"Measure":"Frames processed", "Value":str(r['video']['processed_frames'])},
                                   {"Measure":"Reported frame rate", "Value":f"{r['video']['fps']:.2f} fps"},
                                   {"Measure":"Median face width (analysis resolution)", "Value":f"{r['quality']['face_width_px']:.0f} px"},
                                   {"Measure":"Median brightness", "Value":f"{r['quality']['brightness']:.0f} / 255"},
                                   {"Measure":"Multiple-face frames excluded", "Value":str(r['quality']['multiple_face_frames'])}]),hide_index=True,use_container_width=True)
        st.download_button("Download analysis JSON",json.dumps(r,indent=2,allow_nan=False),"pulseguard_analysis.json","application/json")
        st.download_button("Download visual scores CSV",pd.DataFrame(r["visual"]["frame_scores"]).to_csv(index=False),"pulseguard_visual_scores.csv","text/csv")
    with method_tab:
        st.markdown("""**Visual branch.** Face crops are resized to 224 × 224 pixels, normalised using the pretrained model's configuration, and passed through a Vision Transformer. Up to 12 sampled scores are averaged.

**Pulse branch.** MediaPipe landmarks locate three skin patches. Their mean RGB values pass through a sliding POS projection, a 0.7–3.0 Hz band-pass filter, spectral analysis, and cross-region coherence. Only the longest uninterrupted face segment is used.

**Evidence combination.** Strong, consistent visual flags produce 'Potential manipulation'. Low visual scores produce 'Low visual suspicion', unless usable pulse signals disagree. Intermediate or conflicting evidence produces 'Inconclusive'. Missing pulse evidence is reported explicitly and does not count as evidence of a fake.

**Limits.** This is a pretrained image classifier applied to video frames, not a trained video detector. Modern deepfakes can preserve pulse signals. Compression, lighting, motion, and skin appearance affect performance. The initial small-dataset evaluation exposed poor visual generalisation; a benefit from pulse evidence has not been demonstrated.""")

with st.expander("Research and model credits"):
    st.markdown("""- [Pretrained visual classifier — Dima806](https://huggingface.co/dima806/deepfake_vs_real_image_detection) · Apache 2.0 model card; author warns of training-data age.
- [MediaPipe Face Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker) · Google.
- [Algorithmic Principles of Remote PPG — Wang et al.](https://doi.org/10.1109/TBME.2016.2609282) · POS method.
- [FakeCatcher — Ciftci et al.](https://arxiv.org/abs/1901.02212) · physiological deepfake detection.
- [High-quality deepfakes have a heart — Seibold et al.](https://doi.org/10.3389/fimag.2025.1504551) · limits of pulse-only detection.""")
st.caption("PulseGuard · CSE mini-project · Evidence to inspect, not a certificate of authenticity")
