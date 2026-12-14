# AI-Based Interview Analysis using Audiovisual Emotion Recognition with Attention Fusion

A web application that analyses an interview video using **both the candidate's face and voice**. The video is split into 3.6-second windows. For each window a pretrained multimodal deep-learning model estimates probabilities for eight emotions, and the results are shown as a timeline with simple HR-oriented indicators.

> **Experimental research prototype.** Emotion probabilities come from a model trained on *acted* speech (RAVDESS). They are not validated on real interviews, and the composure / stress / engagement scores are heuristics, not psychological measurements. Do not use this system for hiring decisions.

Sarvajanik College of Engineering and Technology, Department of Information Technology, Project-1 (BTIT16701). Supervisor: Prof. Bhumika Patel.

## Team

| Enrollment | Name |
|---|---|
| ET23BTIT046 | Riddhi Senjaliya |
| ET23BTIT048 | Sanchi Savani |
| ET23BTIT057 | Utsav Davaria |
| ET23BTIT068 | Kavya Bhalala |

- **Pair A, ML & Data Engineering:** dataset, preprocessing, model, inference, audio and visual features, fusion, emotion probabilities, timeline generation, HR scoring logic.
- **Pair B, Full Stack & Integration:** frontend, API, upload workflow, backend integration, visualization, database, user interface.

## Features

- Upload a video (`.mp4`, `.avi`, `.mov`, `.mkv`) and get an emotion timeline for the whole interview.
- Background analysis with a progress bar; one job runs at a time.
- Results stored in SQLite and reusable: re-uploading an identical file returns the saved analysis.
- Dashboard: summary, per-window emotion table, composure / stress / engagement curves, mean emotion probabilities.
- Warnings for silent or missing audio and for windows where few faces were detected.
- Evaluation scripts for RAVDESS (accuracy, macro-F1, per-class metrics, confusion matrix).

## How it works

```
Interview video
 ├─ Video: frames → MTCNN face crop → 224×224 → 15 frames per 3.6 s window
 │           → EfficientFace (spatial) → temporal Conv1D → visual features
 └─ Audio: FFmpeg → 22,050 Hz waveform → 3.6 s window → 10 MFCC [10 × time]
             → AudioCNNPool (Conv1D) → audio features
Audio + visual features → intermediate attention fusion ("ia")
  → 8 logits → softmax → probabilities → emotion per window
  → HR-style indicators → JSON → SQLite → FastAPI → React dashboard
```

- **Emotions (8):** neutral, calm, happy, sad, angry, fearful, disgust, surprised.
- **Model:** `MultiModalCNN` (intermediate attention fusion, 1 head, trained with modality dropout) from Chumachenko et al., ICPR 2022. **We did not train it.** We use the authors' pretrained checkpoint (`ia_1head_moddrop_2.pth`) and the EfficientFace weights pretrained on AffectNet7.
- **Preprocessing note:** face crops are fed in BGR channel order (`FLIP_CHANNELS=1`, the default), which matches the base project's training preprocessing.

## Tech stack

Python 3.9, PyTorch, torchvision, librosa, OpenCV, facenet-pytorch (MTCNN), FFmpeg, NumPy, scikit-learn, FastAPI, SQLite, React, Vite, Recharts, Streamlit (comparison UI).

## Setup

**Prerequisites:** Python 3.9, [FFmpeg](https://ffmpeg.org) on your PATH, Node.js 18+ (LTS).

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**Model files (not stored in this repository).** Put these two files in the project root:

| File | Where to get it |
|---|---|
| `ia_1head_moddrop_2.pth` | Pretrained models shared by the base project's authors (link in `docs/UPSTREAM_README.md`) |
| `EfficientFace_Trained_on_AffectNet7.pth.tar` | EfficientFace repository, "Pre-trained models": <https://github.com/zengqunzhao/EfficientFace> |

Check the RAVDESS licence before using or redistributing these models.

## Run the web application

Use two terminals.

**1. Backend** (project root, venv active):
```powershell
uvicorn api:app --port 8000
```
API docs: <http://127.0.0.1:8000/docs>

**2. Frontend:**
```powershell
cd frontend
npm install
npm run dev
```
Open <http://localhost:5173>, upload a video, and wait for the analysis. Analysis runs on the CPU and takes a few minutes per video.

Finished results are cached by file content. If you change preprocessing settings (for example `FLIP_CHANNELS`), delete old analyses from the page or delete the `data/` folder before re-running.

**Optional comparison UI:** `streamlit run app.py`

### API

| Method | Path | Purpose |
|---|---|---|
| POST | `/api/videos` | Upload a video, returns a job id |
| GET | `/api/jobs` | Recent jobs |
| GET | `/api/jobs/{id}` | Status and progress |
| GET | `/api/results/{id}` | Timeline, summary and warnings |
| DELETE | `/api/jobs/{id}` | Delete a finished job |
| GET | `/api/health` | Health check |

Result fields per window: `window`, `start_time`, `end_time`, `fusion.emotion`, `fusion.probabilities`, `hr_scores`, `faces_detected`.

## HR-oriented indicators

Computed from the fused emotion probabilities (`hr_scoring.py`):

- Composure = calm + happy + neutral
- Stress = angry + fearful + sad + disgust
- Engagement = happy + surprised + neutral

These are project-defined heuristics. An emotion classifier cannot measure a person's psychological stress.

## Evaluation

```powershell
# Pipeline used by the web app (edit DATASET_DIR in the script to choose an actor)
python evaluate_ravdess.py

# Preprocessing variants: fused model, audio probe, visual probe; RGB vs BGR
python evaluate_ravdess_variants.py "E:\path\to\RAVDESS" 01 03 04
```

The RAVDESS videos (`Video_Speech_Actor_XX`) are available from <https://zenodo.org/record/1188976>.

**Pilot results** (60 audio-video clips per actor, BGR / RGB for the fused model):

| Actor | Fused BGR | Fused RGB | Audio probe | Visual probe (BGR / RGB) |
|---|---|---|---|---|
| 01 | 100% | 100% | 98.3% | 100% / 98.3% |
| 03 | 100% | 100% | 98.3% | 100% / 100% |
| 04 | 100% | 98.3% | 96.7% | 100% / 93.3% |

**How to read these numbers.** According to the base project, the shared pretrained models were trained on actors other than 5, 10, 16 and 19 (test: 5, 10, 16, 19; validation: 11, 13, 18, 22). Actors 01, 03 and 04 therefore appear to be **training actors**, so these results show that our pipeline reproduces the model's behaviour on data it has seen. They are **not** a measure of generalisation. *Results on the held-out actors 05, 10, 16 and 19 are still to be added here.* The "audio probe" and "visual probe" are the fused model run with the other input set to zeros, not separate classifiers. No accuracy has been measured on real interview recordings.

## Limitations

- The model was trained on acted emotion data; behaviour on real interviews is unverified and unlabeled real videos cannot be scored.
- Held-out-actor evaluation is not finished (see above).
- Fixed, non-overlapping 3.6-second windows; changes shorter than that are averaged out.
- Face detection can fail (occlusion, side views); affected windows are flagged but still analysed.
- Heuristic HR indicators; emotion categories are not psychological states.
- Robustness to missing or noisy modalities comes from the base model's modality-dropout training and has not been tested by us.

## Repository structure

```
api.py                       FastAPI backend (jobs, SQLite, results)
interview_analyzer.py        Video → windows → model → timeline JSON
hr_scoring.py                HR-style indicator formulas
frontend/                    React + Vite dashboard
app.py                       Streamlit comparison UI
evaluate_ravdess.py          Evaluation through the app pipeline
evaluate_ravdess_variants.py Preprocessing-variant evaluation
predict_modality_test.py     Early console demo (audio / visual / fused per window)
prepare_test_sample_2.py     Prepares face windows for the console demo
model_diagnostic.py, test_checkpoint_load.py, test_face_detection.py   Integrity checks
models/                      MultiModalCNN, EfficientFace, attention (base project)
main.py, train.py, ...       Training code from the base project (not used for inference)
```

## Credits and licences

This project adapts the public implementation of **"Self-attention fusion for audiovisual emotion recognition with incomplete data"** (K. Chumachenko, A. Iosifidis, M. Gabbouj, ICPR 2022): <https://github.com/katerynaCh/multimodal-emotion-recognition> (MIT licence, see `LICENSE-UPSTREAM`; the original README is in `docs/UPSTREAM_README.md`).

Also used: EfficientFace (Zhao et al., AAAI 2021), RAVDESS (Livingstone & Russo, PLoS ONE 2018), AffectNet, facenet-pytorch (MTCNN), PyTorch, librosa, OpenCV, FastAPI, React. Datasets and pretrained models have their own licences.
