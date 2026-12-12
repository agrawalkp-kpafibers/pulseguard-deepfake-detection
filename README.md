# PulseGuard

Local academic prototype combining a pretrained face-image classifier with experimental remote photoplethysmography (rPPG). This is a sixth-semester CSE mini-project, prepared for submission during seventh semester.

## Run on this computer

Double-click **Launch PulseGuard.cmd**. Keep the terminal open while using the app. It opens at http://localhost:8501. Stop it with Ctrl+C in the terminal. If already running, open the address directly instead of starting a second instance.

Upload an MP4 containing one front-facing person. Start with 10–20 seconds, even lighting, limited movement, and approximately 30 fps. Select the analysis duration, then click **Analyse video**. Results include visual scores, skin-region overlays, pulse plots where available, quality warnings, and JSON/CSV downloads.

The initial setup is already performed on this laptop. On a new Windows computer, install Python 3.12 and run `powershell -ExecutionPolicy Bypass -File Setup.ps1` from this directory. Initial setup needs internet and approximately 2 GB of space. Subsequent video analysis is local and uses cached model files; no video is sent to Hugging Face or Google.

## Scope and interpretation

- Visual backbone: Dima806's ViT face image classifier, model revision pinned in `pulseguard/config.py`. Its model card identifies an Apache 2.0 license and warns about outdated training data. SafeTensors are loaded locally; remote model code is not executed.
- Pulse method: POS over mean RGB signals from forehead and cheeks; 0.7–3 Hz band-pass; periodogram peaks and multi-segment coherence.
- Fusion: explicit evidence rules, not a trained hybrid classifier. Visual scores above 0.75 on most sampled frames flag potential manipulation. Scores below 0.25 on most frames indicate low visual suspicion, unless usable pulse evidence conflicts. Quality failures or intermediate visual evidence may produce inconclusive results. These thresholds are provisional.
- Pulse quality gates are heuristic. They are sensitive to recording conditions and are not established deepfake classifiers.
- The model was not trained by the student. Applying an image model to video frames does not establish video-detection accuracy. No benchmark accuracy or calibrated probability is claimed.
- No detectable pulse does not imply a fake. A pulse can be inherited by a deepfake. Pulse peaks are not medical measurements.
- Frozen clips produce an inconclusive video assessment even when the image model assigns a strong score.
- The app samples the first 10–30 seconds only. Multiple-face frames are excluded. A clip with face changes/cuts is outside the intended single-person scope.
- No validated skin-tone fairness or generalisation claim is made.

## Files

`app.py`: local Streamlit interface. `pulseguard/pipeline.py`: video processing. `signals.py`: pulse extraction. `visual.py`: pretrained inference. `decision.py`: evidence rules. `scripts/download_models.py`: reproducible model download. `tests/`: functional checks. `models/manifest.json`: model identifiers and file hashes.

Uploaded temporary files are removed after analysis. Active results and preview images remain in the browser session/server memory until the session ends. JSON exports contain measurements and a video hash, but no image data.

## College branding and report plan

The title-page name retained from the supplied report is **SHRI RAMDEOBABA COLLEGE OF ENGINEERING AND MANAGEMENT, NAGPUR**. The original embedded logo is preserved unchanged as `assets/image1.jpeg`. The final report and 10-slide presentation remain separate approval stages; no placeholder results or publication claims from the sample should be copied.

## Credits

- https://huggingface.co/dima806/deepfake_vs_real_image_detection
- https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker
- Wang et al., Algorithmic Principles of Remote PPG, https://doi.org/10.1109/TBME.2016.2609282
- Ciftci et al., FakeCatcher, https://arxiv.org/abs/1901.02212
- Seibold et al., High-quality deepfakes have a heart, https://doi.org/10.3389/fimag.2025.1504551

## Initial measured evaluation

The initial visual baseline is not suitable as a reliable final detector. On the predefined 40-video exploratory subset of VidTIMIT and DeepfakeTIMIT (20 real, 20 face swaps, four source subjects), the mean-score threshold of 0.5 gave 16/40 correct predictions (40%), including 18 false positives and six false negatives. ROC AUC was 0.38. These are video-level figures on a small correlated subset, not a general accuracy estimate.

The app's stricter evidence rules made 27 decisions and abstained on 13 videos. Accuracy among decided videos was 11/27 (40.74%); decision coverage was 67.5%. No clip yielded usable pulse evidence: 38 were too short for the eight-second continuous-segment requirement; the remaining two failed signal-quality checks. Therefore this evaluation cannot establish a benefit from combining the branches.

Median processing time was 5.165 seconds per clip, excluding model loading. All 40 clips were processed without software errors. Nine functional unit tests passed, as did the upload, results-table, pulse-chart and JSON-export checks.

In a separate quality-handling check, one original/fake pair per subject was resized to 160 x 120 and encoded with MPEG4. All eight clips produced an inconclusive assessment because their detected faces were below the minimum size. This verifies a quality guard; it is not an accuracy score.

The public repository includes the protocol, sample provenance, aggregate metrics and plots under `evaluation/`. Local per-video results and raw research videos are excluded from the public repository. `scripts/evaluate.py` reproduces the selected evaluation; `scripts/check_low_resolution.py` separately checks quality handling. The pretrained model was not retrained and thresholds were not tuned on these clips. Dataset license notices are preserved in `evaluation/data/` locally; raw research videos should not be bundled for redistribution with the project.

The recommended next stage is model improvement and evaluation on additional held-out source subjects. The full report and 10-slide presentation remain pending user approval.
