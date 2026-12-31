import os
from pathlib import Path
import tempfile

from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware

from app.schemas import PredictionRequest, PredictionResponse
from app.services import service
from app.extraction_service import extraction_service


app = FastAPI(
    title="MotionJudge API",
    description=(
        "Explainable multimodal human motion preference "
        "evaluation platform."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        origin.strip()
        for origin in os.getenv(
            "MOTIONJUDGE_CORS_ORIGINS",
            "http://localhost:5173,http://127.0.0.1:5173",
        ).split(",")
        if origin.strip()
    ],
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)

MAX_UPLOAD_BYTES = 100 * 1024 * 1024


async def save_upload(upload: UploadFile, destination: Path, extension: str):
    filename = upload.filename or ""

    if Path(filename).suffix.lower() != extension:
        raise ValueError(
            f"Uploaded file must have the {extension} extension."
        )

    total_size = 0
    chunk_size = 1024 * 1024  # 1 MB
    has_content = False

    with destination.open("wb") as output_file:
        while True:
            chunk = await upload.read(chunk_size)

            if not chunk:
                break

            has_content = True
            total_size += len(chunk)

            if total_size > MAX_UPLOAD_BYTES:
                raise ValueError(
                    "Each uploaded file must be 100 MB or smaller."
                )

            output_file.write(chunk)

    if not has_content:
        raise ValueError("Uploaded files cannot be empty.")


@app.get("/")
def root():
    return {
        "message": "Welcome to MotionJudge API",
        "available_models": list(service.models.keys()),
        "documentation": "/docs",
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "models": {
            name: "loaded"
            for name in service.models
        },
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest):
    try:
        return service.predict(
            request.model,
            request.features_a,
            request.features_b,
        )
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail="Prediction failed.",
        ) from error


@app.post("/predict/upload", response_model=PredictionResponse)
async def predict_upload(
    model: str = Form(...),
    motion_a: UploadFile = File(...),
    motion_b: UploadFile = File(...),
    video_a: UploadFile | None = File(None),
    video_b: UploadFile | None = File(None),
):
    if model not in {"kinematic", "fusion"}:
        raise HTTPException(
            status_code=422,
            detail="Model must be 'kinematic' or 'fusion'.",
        )

    if model == "fusion" and (video_a is None or video_b is None):
        raise HTTPException(
            status_code=422,
            detail="Fusion requires both video_a and video_b MP4 files.",
        )

    try:
        with tempfile.TemporaryDirectory(prefix="motionjudge_") as temp:
            temp_dir = Path(temp)

            motion_a_path = temp_dir / "motion_a.npy"
            motion_b_path = temp_dir / "motion_b.npy"

            await save_upload(motion_a, motion_a_path, ".npy")
            await save_upload(motion_b, motion_b_path, ".npy")

            if model == "kinematic":
                features_a = extraction_service.extract_kinematic(
                    motion_a_path
                )
                features_b = extraction_service.extract_kinematic(
                    motion_b_path
                )
            else:
                video_a_path = temp_dir / "video_a.mp4"
                video_b_path = temp_dir / "video_b.mp4"

                await save_upload(video_a, video_a_path, ".mp4")
                await save_upload(video_b, video_b_path, ".mp4")

                features_a = extraction_service.extract_fusion(
                    motion_a_path,
                    video_a_path,
                )
                features_b = extraction_service.extract_fusion(
                    motion_b_path,
                    video_b_path,
                )

            return service.predict(
                model,
                features_a,
                features_b,
            )

    except ValueError as error:
        raise HTTPException(
            status_code=422,
            detail=str(error),
        ) from error
    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail="Upload prediction failed.",
        ) from error
    finally:
        await motion_a.close()
        await motion_b.close()
        if video_a is not None:
            await video_a.close()
        if video_b is not None:
            await video_b.close()
