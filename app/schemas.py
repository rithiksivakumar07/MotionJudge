from typing import Annotated, Literal

from pydantic import BaseModel, Field


FiniteFloat = Annotated[float, Field(allow_inf_nan=False)]


class PredictionRequest(BaseModel):
    model: Literal["kinematic", "fusion"] = "kinematic"

    features_a: list[FiniteFloat] = Field(
        ...,
        min_length=9,
        max_length=18,
        description="Feature vector for motion A",
    )

    features_b: list[FiniteFloat] = Field(
        ...,
        min_length=9,
        max_length=18,
        description="Feature vector for motion B",
    )


class FeatureContribution(BaseModel):
    feature: str
    raw_difference: float
    contribution: float
    direction: Literal["supports_A", "supports_B", "neutral"]


class PredictionResponse(BaseModel):
    model_name: str
    predicted_preference: Literal["A", "B"]
    probability_A: float
    probability_B: float
    logit: float
    feature_contributions: list[FeatureContribution]