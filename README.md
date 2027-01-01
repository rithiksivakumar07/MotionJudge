\# MotionJudge



\### Explainable Multimodal Human Motion Preference Evaluation Platform



MotionJudge is an explainable machine-learning platform that compares two human motion candidates and predicts which candidate is preferred by a learned preference model.



It provides two inference approaches:



\- \*\*Kinematic Preference:\*\* Uses nine movement and temporal features extracted from SMPL motion sequences.

\- \*\*Fusion Preference:\*\* Combines eleven visual-temporal features with seven articulation features to create an eighteen-dimensional multimodal representation.



The platform returns preference probabilities and feature-contribution explanations to make model predictions more interpretable.



\*\*Live application:\*\* https://motionjudge-frontend.vercel.app/



\*\*Backend API:\*\* https://motionjudge-api.onrender.com



\*\*API documentation:\*\* https://motionjudge-api.onrender.com/docs



\---



\## 1. Project Overview



MotionJudge provides an end-to-end interface for comparing human motion candidates using machine learning.



Users can choose between manual feature input and automated file-based inference.



\### Core capabilities



\- Pairwise human-motion preference prediction.

\- Kinematic feature extraction from SMPL motion sequences.

\- Visual-temporal feature extraction using dense optical flow.

\- Articulation feature extraction using relative joint rotations.

\- Multimodal feature integration.

\- Feature-contribution explanations.

\- Manual and automated inference workflows.

\- Input validation and upload-size restrictions.

\- REST API integration.

\- Interactive web interface.



\## 2. System Architecture



```text

&#x20;                 USER

&#x20;                   |

&#x20;                   v

&#x20;         REACT + VITE FRONTEND

&#x20;                   |

&#x20;             HTTP / REST API

&#x20;                   |

&#x20;                   v

&#x20;             FASTAPI BACKEND

&#x20;                   |

&#x20;         +---------+---------+

&#x20;         |                   |

&#x20;         v                   v

&#x20;   KINEMATIC MODEL      FUSION MODEL

&#x20;         |                   |

&#x20;   9 FEATURES          18 FEATURES

&#x20;         |                   |

&#x20;         v                   v

&#x20;   PREFERENCE          PREFERENCE

&#x20;   PREDICTION          PREDICTION

&#x20;         |                   |

&#x20;         +---------+---------+

&#x20;                   |

&#x20;                   v

&#x20;         EXPLAINABILITY ENGINE

&#x20;                   |

&#x20;                   v

&#x20;         PREDICTION RESPONSE

&#x20;                   |

&#x20;                   v

&#x20;            FRONTEND RESULTS

```



\### Technology stack



| Layer | Technologies |

|---|---|

| Frontend | React 19, Vite 8 |

| Backend | Python, FastAPI |

| Machine Learning | NumPy, SciPy, Scikit-learn |

| Computer Vision | OpenCV |

| Data Validation | Pydantic |

| Testing | Pytest, pytest-cov |

| Frontend Linting | Oxlint |

| Frontend Deployment | Vercel |

| Backend Deployment | Render |



\## 3. Machine Learning Approaches



\### 3.1 Kinematic Preference Model



The kinematic pipeline extracts nine features from an SMPL motion sequence.



\*\*Expected input shape:\*\* `(60, 25, 3)`



\- First 24 entries: axis-angle joint rotations.

\- Final entry: global root translation.



| # | Feature |

|---|---|

| 1 | root\_path\_length |

| 2 | root\_net\_displacement |

| 3 | root\_step\_std |

| 4 | root\_step\_p95 |

| 5 | joint\_angular\_step\_mean |

| 6 | joint\_angular\_step\_std |

| 7 | joint\_angular\_step\_p95 |

| 8 | joint\_angular\_step\_max |

| 9 | root\_acceleration\_proxy\_mean |



The extracted features represent root movement, joint angular displacement and root acceleration proxies.



\### 3.2 Fusion Preference Model



The fusion approach combines visual-temporal and articulation information.



\*\*Total: 18 features\*\*



\#### Visual-temporal features (11)



1\. global\_mean\_flow

2\. mean\_dynamic\_flow

3\. median\_dynamic\_flow

4\. dynamic\_flow\_std

5\. dynamic\_flow\_p95

6\. dynamic\_flow\_max

7\. moving\_pixel\_ratio\_1px

8\. dynamic\_region\_fraction

9\. temporal\_flow\_variation

10\. flow\_field\_change\_mean

11\. background\_flow\_mean



These features are extracted using dense optical flow and foreground estimation.



\#### Articulation features (7)



1\. articulation\_mean\_angle

2\. articulation\_median\_angle

3\. articulation\_p95\_angle

4\. articulation\_max\_angle

5\. articulation\_angle\_std

6\. articulation\_moving\_joint\_ratio

7\. articulation\_temporal\_variation



These features quantify joint angular displacement and its temporal variation.



\*\*Important:\*\* The video and SMPL motion sequence supplied for each candidate must represent the same motion.



The angular measurements are per-frame angular displacements, not angular velocities.



\## 4. Explainability



MotionJudge provides feature-contribution explanations alongside preference predictions.



The response includes:



\- Predicted preference.

\- Probability assigned to Motion A.

\- Probability assigned to Motion B.

\- Model decision logit.

\- Individual feature contributions.

\- Direction of each contribution.



Contribution directions:



\- `supports\_A`

\- `supports\_B`

\- `neutral`



These explanations describe how the model's features contribute to its preference prediction. They should not be interpreted as proof of objective motion quality.



\## 5. Input Requirements



| Input | Requirement |

|---|---|

| Motion file | NumPy `.npy` |

| Motion shape | `(60, 25, 3)` |

| Fusion video | MP4 |

| Maximum file size | 100 MB per file |

| Kinematic candidates | Two motion files |

| Fusion candidates | Two motion files and two corresponding videos |



The application validates file extensions, upload sizes, motion dimensions and numerical values.



\## 6. Installation and Local Development



\### Prerequisites



\- Python 3.14 or newer.

\- Node.js and npm.

\- Git.



\### Clone the repository



```bash

git clone https://github.com/rithiksivakumar07/MotionJudge.git

cd MotionJudge

```



\### Backend setup



Create and activate a virtual environment:



```powershell

python -m venv .venv

.\\.venv\\Scripts\\Activate.ps1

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



Backend:



`http://127.0.0.1:8000`



Swagger API documentation:



`http://127.0.0.1:8000/docs`



\### Frontend setup



Open another terminal:



```powershell

cd frontend

npm install

```



Create a `.env` file in the frontend directory:



```env

VITE\_API\_BASE\_URL=http://127.0.0.1:8000

```



Start the development server:



```powershell

npm run dev

```



Frontend:



`http://localhost:5173`



\## 7. API Reference



\### GET `/`



Returns API information and available models.



\### GET `/health`



Checks backend health and model loading status.



\### POST `/predict`



Performs manual feature-based prediction.



Example request:



```json

{

&#x20; "model": "kinematic",

&#x20; "features\_a": \[0, 0, 0, 0, 0, 0, 0, 0, 0],

&#x20; "features\_b": \[1, 1, 1, 1, 1, 1, 1, 1, 1]

}

```



For the fusion model, provide eighteen features for each candidate.



\### POST `/predict/upload`



Performs automated inference using uploaded files.



Required multipart fields:



\- `model`

\- `motion\_a`

\- `motion\_b`



Additional fields for fusion:



\- `video\_a`

\- `video\_b`



\### Prediction response



```json

{

&#x20; "model\_name": "kinematic",

&#x20; "predicted\_preference": "A",

&#x20; "probability\_A": 0.75,

&#x20; "probability\_B": 0.25,

&#x20; "logit": 1.1,

&#x20; "feature\_contributions": \[]

}

```



The numerical values above are illustrative, not measured benchmark results.



\## 8. Testing



Run the available regression suite:



```powershell

python -m pytest --ignore=tests/test\_preference\_model.py --cov=motionjudge --cov-report=term-missing

```



The documented Day 28 regression result was:



\- 131 tests passed.

\- 88% overall coverage across the measured `motionjudge` package.

\- Major inference, feature extraction, validation and explainability modules reached 100% coverage.



The preference-model test module was excluded because Windows Application Control blocked required native Scikit-learn extensions in the development environment.



Coverage measures executed code paths; it does not establish model accuracy or scientific generalisation.



\## 9. Deployment



\### Frontend



Hosted on Vercel:



https://motionjudge-frontend.vercel.app/



\### Backend



Hosted on Render:



https://motionjudge-api.onrender.com



Configure the frontend environment variable:



```env

VITE\_API\_BASE\_URL=https://motionjudge-api.onrender.com

```



Configure backend CORS origins using:



```env

MOTIONJUDGE\_CORS\_ORIGINS=https://motionjudge-frontend.vercel.app

```



\## 10. Project Structure



```text

MotionJudge/

|

+-- app/

|   +-- main.py

|   +-- schemas.py

|   +-- services.py

|   +-- extraction\_service.py

|

+-- src/

|   +-- motionjudge/

|       +-- config/

|       +-- dataset/

|       +-- evaluation/

|       +-- features/

|       +-- models/

|       +-- preprocessing/

|

+-- frontend/

|   +-- src/

|       +-- services/

|       +-- App.jsx

|       +-- MotionComparison.jsx

|       +-- About.jsx

|

+-- tests/

|

+-- artifacts/

+-- configs/

+-- reports/

+-- pyproject.toml

+-- README.md

```



\## 11. Research Limitations



MotionJudge is a research-oriented preference prediction prototype.



Its predictions represent learned preferences rather than objective assessments of human motion quality.



Important limitations:



\- Prediction probabilities should not be interpreted as verified accuracy.

\- Feature contributions explain model behaviour, not causal relationships.

\- Generalisation must be established through independent, leakage-controlled evaluation.

\- The current application feature-extraction implementation has not been established as exactly equivalent to every historical research extraction pipeline.

\- The preference-model test suite requires execution in an environment where its native Scikit-learn dependencies are permitted.



\## 12. Future Work



\- Broader independent evaluation.

\- Additional robustness and generalisation experiments.

\- Improved multimodal modelling.

\- Expanded explainability analysis.

\- Reproducible research benchmarking.

\- Further application and deployment improvements.

\- IEEE research manuscript preparation.



\## 13. Author and Repository



\*\*Project:\*\* MotionJudge



\*\*GitHub:\*\* https://github.com/rithiksivakumar07/MotionJudge



\*\*Live application:\*\* https://motionjudge-frontend.vercel.app/



\---



\*MotionJudge â€” Explainable Intelligence for Human Motion Preference Evaluation.\*
