# MotionJudge

### Explainable Multimodal Human Motion Preference Evaluation

MotionJudge is a research-oriented machine-learning platform that compares two human motion candidates and predicts which candidate is preferred by a learned preference model.

It provides two inference approaches:

- **Kinematic Preference:** Uses nine movement and temporal features extracted from SMPL motion sequences.
- **Fusion Preference:** Combines eleven visual-temporal features with seven articulation features to form an eighteen-dimensional multimodal representation.

For each comparison, MotionJudge returns a predicted preference, probabilities for Motion A and Motion B, and feature-contribution explanations.

| Resource | Link |
|---|---|
| **Live application** | [motionjudge-frontend.vercel.app](https://motionjudge-frontend.vercel.app/) |
| **Backend API** | [motionjudge-api.onrender.com](https://motionjudge-api.onrender.com) |
| **API documentation** | [Swagger UI](https://motionjudge-api.onrender.com/docs) |
| **Source code** | [GitHub repository](https://github.com/rithiksivakumar07/MotionJudge) |

---

## 1. Project Overview

MotionJudge provides an end-to-end interface for comparing two human motion candidates using machine learning. Users can choose between manually supplied feature representations and automated feature extraction from uploaded files.

### Core capabilities

- Pairwise human-motion preference prediction.
- Kinematic feature extraction from SMPL motion sequences.
- Visual-temporal feature extraction using dense optical flow.
- Articulation feature extraction from joint rotations.
- Multimodal feature integration.
- Feature-contribution explanations.
- Manual and automated inference workflows.
- Input validation and upload-size restrictions.
- REST API integration and an interactive web interface.

---

## 2. System Architecture

MotionJudge separates the user interface, API orchestration, feature extraction, model inference, and explanation generation.

### High-level request flow

```mermaid
flowchart TD
    U[User] --> FE[React + Vite Frontend]
    FE -->|HTTP requests| API[FastAPI Backend]

    API --> ROUTE{Inference workflow}

    ROUTE -->|Manual features| MAN[Validate supplied feature vectors]
    ROUTE -->|Automated upload| FILE[Validate uploaded files]

    FILE --> EXT{Selected model}
    EXT -->|Kinematic| KF[Extract 9 kinematic features]
    EXT -->|Fusion| FF[Extract 11 visual-temporal + 7 articulation features]

    MAN --> MODEL{Preference model}
    KF --> MODEL
    FF --> MODEL

    MODEL -->|Kinematic| KM[Kinematic preference model]
    MODEL -->|Fusion| FM[Fusion preference model]

    KM --> EX[Feature-contribution explanation]
    FM --> EX

    EX --> RESP[Prediction response]
    RESP --> FE
    FE --> OUT[Probabilities, predicted preference and explanations]
```

### Main components

| Component | Responsibility |
|---|---|
| **React + Vite frontend** | Collects inputs, selects the inference approach, and displays predictions and explanations. |
| **FastAPI backend** | Exposes REST endpoints, validates requests, coordinates extraction and inference, and returns structured responses. |
| **Feature extraction** | Converts SMPL motion data and, for Fusion, corresponding MP4 videos into model-ready feature vectors. |
| **Preference models** | Estimate the relative preference between Motion A and Motion B. |
| **Explainability service** | Calculates feature-level contributions for the model prediction. |

### Technology stack

| Layer | Technologies |
|---|---|
| Frontend | React 19, Vite 8 |
| Backend | Python, FastAPI |
| Machine learning | NumPy, SciPy, Scikit-learn |
| Computer vision | OpenCV |
| Data validation | Pydantic |
| Testing | Pytest, pytest-cov |
| Frontend linting | Oxlint |
| Frontend deployment | Vercel |
| Backend deployment | Render |

---

## 3. Machine Learning Approaches

### 3.1 Kinematic Preference

The kinematic pipeline extracts nine features from an SMPL motion sequence.

**Expected input shape:** `(60, 25, 3)`

- The first 24 entries represent axis-angle joint rotations.
- The final entry represents global root translation.

| # | Feature |
|---:|---|
| 1 | `root_path_length` |
| 2 | `root_net_displacement` |
| 3 | `root_step_std` |
| 4 | `root_step_p95` |
| 5 | `joint_angular_step_mean` |
| 6 | `joint_angular_step_std` |
| 7 | `joint_angular_step_p95` |
| 8 | `joint_angular_step_max` |
| 9 | `root_acceleration_proxy_mean` |

These features describe root movement, joint angular displacement, and a root acceleration proxy.

### 3.2 Fusion Preference

The fusion approach combines visual-temporal information extracted from video with articulation information derived from the corresponding SMPL motion sequence.

**Total feature dimension: 18 (11 visual-temporal + 7 articulation)**

#### Visual-temporal features (11)

1. `global_mean_flow`
2. `mean_dynamic_flow`
3. `median_dynamic_flow`
4. `dynamic_flow_std`
5. `dynamic_flow_p95`
6. `dynamic_flow_max`
7. `moving_pixel_ratio_1px`
8. `dynamic_region_fraction`
9. `temporal_flow_variation`
10. `flow_field_change_mean`
11. `background_flow_mean`

These features are extracted using dense optical flow and foreground/dynamic-region measurements.

#### Articulation features (7)

1. `articulation_mean_angle`
2. `articulation_median_angle`
3. `articulation_p95_angle`
4. `articulation_max_angle`
5. `articulation_angle_std`
6. `articulation_moving_joint_ratio`
7. `articulation_temporal_variation`

These features describe joint angular displacement and its temporal variation.

> **Input alignment requirement:** For each candidate, the uploaded video and SMPL motion sequence must represent the same motion.

The angular measurements are per-frame angular displacements, not angular velocities.

---

## 4. Explainability

MotionJudge returns feature-contribution explanations alongside preference predictions.

The prediction response includes:

- Predicted preference (`A` or `B`).
- Probability assigned to Motion A.
- Probability assigned to Motion B.
- Model decision logit.
- Individual feature contributions.
- Contribution direction.

Contribution directions are:

- `supports_A`
- `supports_B`
- `neutral`

These explanations describe how the model's input features contribute to its preference prediction. They are model-level explanations, not proof of objective motion quality or causal relationships.

---

## 5. Input Requirements

| Input | Requirement |
|---|---|
| Motion file | NumPy `.npy` |
| Motion shape | `(60, 25, 3)` |
| Fusion video | MP4 |
| Maximum file size | 100 MB per file |
| Kinematic comparison | Two motion files |
| Fusion comparison | Two motion files and two corresponding videos |

The application validates file extensions, upload sizes, motion dimensions, and numerical values.

---

## 6. Installation and Local Development

### Prerequisites

- Python 3.14 or newer.
- Node.js and npm.
- Git.

### Clone the repository

```bash
git clone https://github.com/rithiksivakumar07/MotionJudge.git
cd MotionJudge
```

### Backend setup

Create and activate a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install the project:

```powershell
python -m pip install --upgrade pip
pip install -e .
```

Start the backend:

```powershell
uvicorn app.main:app --reload
```

The backend runs at `http://127.0.0.1:8000`.

Swagger API documentation: `http://127.0.0.1:8000/docs`

### Frontend setup

Open another terminal:

```powershell
cd frontend
npm install
```

Create a `.env` file in the `frontend` directory:

```env
VITE_API_BASE_URL=http://127.0.0.1:8000
```

Start the frontend development server:

```powershell
npm run dev
```

The frontend runs at `http://localhost:5173`.

---

## 7. API Reference

### `GET /`

Returns API information and the available models.

### `GET /health`

Checks backend health and model-loading status.

### `POST /predict`

Performs manual feature-based prediction.

Example request:

```json
{
  "model": "kinematic",
  "features_a": [0, 0, 0, 0, 0, 0, 0, 0, 0],
  "features_b": [1, 1, 1, 1, 1, 1, 1, 1, 1]
}
```

For the fusion model, provide eighteen features for each candidate.

### `POST /predict/upload`

Performs automated inference using uploaded files.

Required multipart fields:

- `model`
- `motion_a`
- `motion_b`

Additional fields for Fusion:

- `video_a`
- `video_b`

### Prediction response

Example structure (values are illustrative):

```json
{
  "model_name": "kinematic",
  "predicted_preference": "A",
  "probability_A": 0.75,
  "probability_B": 0.25,
  "logit": 1.1,
  "feature_contributions": []
}
```

The numerical values above are illustrative, not measured benchmark results.

---

## 8. Testing

Run the regression suite:

```powershell
python -m pytest --ignore=tests/test_preference_model.py --cov=motionjudge --cov-report=term-missing
```

The documented Day 28 regression result was:

- **131 tests passed.**
- **88% overall coverage** across the measured `motionjudge` package.
- Major inference, feature-extraction, validation, and explainability modules reached 100% coverage.

The preference-model test module was excluded because Windows Application Control blocked required native Scikit-learn extensions in the development environment.

Coverage measures executed code paths; it does not establish model accuracy or scientific generalisation.

---

## 9. Deployment

### Frontend

Hosted on Vercel:

[https://motionjudge-frontend.vercel.app/](https://motionjudge-frontend.vercel.app/)

### Backend

Hosted on Render:

[https://motionjudge-api.onrender.com](https://motionjudge-api.onrender.com)

### Environment configuration

Frontend:

```env
VITE_API_BASE_URL=https://motionjudge-api.onrender.com
```

Backend CORS configuration:

```env
MOTIONJUDGE_CORS_ORIGINS=https://motionjudge-frontend.vercel.app
```

---

## 10. Project Structure

```text
MotionJudge/
├── app/
│   ├── main.py
│   ├── schemas.py
│   ├── services.py
│   └── extraction_service.py
├── src/
│   └── motionjudge/
│       ├── config/
│       ├── dataset/
│       ├── evaluation/
│       ├── explainability/
│       ├── features/
│       ├── models/
│       └── preprocessing/
├── frontend/
│   └── src/
│       ├── services/
│       ├── App.jsx
│       ├── MotionComparison.jsx
│       └── About.jsx
├── tests/
├── artifacts/
├── configs/
├── reports/
├── pyproject.toml
└── README.md
```

---

## 11. Research Limitations

MotionJudge is a research-oriented preference prediction prototype. Its predictions represent learned preferences rather than objective assessments of human motion quality.

Important limitations:

- Prediction probabilities should not be interpreted as verified accuracy.
- Feature contributions explain model behaviour; they do not establish causal relationships.
- Generalisation must be established through independent, leakage-controlled evaluation.
- The current application feature-extraction implementation has not been established as exactly equivalent to every historical research extraction pipeline.
- The preference-model test suite requires execution in an environment where its native Scikit-learn dependencies are permitted.

---

## 12. Future Work

- Broader independent evaluation.
- Additional robustness and generalisation experiments.
- Improved multimodal modelling.
- Expanded explainability analysis.
- Reproducible research benchmarking.
- Further application and deployment improvements.
- IEEE research manuscript preparation.

---

## 13. Author and Repository

**Project:** MotionJudge

**GitHub:** [github.com/rithiksivakumar07/MotionJudge](https://github.com/rithiksivakumar07/MotionJudge)

**Live application:** [motionjudge-frontend.vercel.app](https://motionjudge-frontend.vercel.app/)

---

*MotionJudge — Explainable Intelligence for Human Motion Preference Evaluation.*
