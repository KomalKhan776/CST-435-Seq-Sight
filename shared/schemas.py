"""Request validation layer: enforces dtype (strict strings, no coercion) and input length."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictStr, field_validator

from shared.tokenizer import MAX_LEN, tokenize

MAX_CHARS = 3000
MAX_BATCH = 32
ModelType = Literal["attention", "lstm"]


def check_text(text: str) -> str:
    if not text.strip():
        raise ValueError("text must not be empty")
    n = len(tokenize(text))
    if n == 0:
        raise ValueError("text contains no words")
    if n > MAX_LEN:
        raise ValueError(f"text has {n} words; the limit is {MAX_LEN}")
    return text


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: StrictStr = Field(..., min_length=1, max_length=MAX_CHARS, description="Free-text survey answer or review")
    model: ModelType = "attention"
    share_tokens: StrictBool = Field(False, description="Opt in to storing the tokens with the prediction "
                                                         "(default: only a keyed hash is stored)")

    _check = field_validator("text")(classmethod(lambda cls, v: check_text(v)))


class BatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    texts: list[StrictStr] = Field(..., min_length=1, max_length=MAX_BATCH)
    model: ModelType = "attention"
    share_tokens: StrictBool = False

    @field_validator("texts")
    @classmethod
    def _check_all(cls, v: list[str]) -> list[str]:
        for i, t in enumerate(v):
            if len(t) > MAX_CHARS:
                raise ValueError(f"texts[{i}] is longer than {MAX_CHARS} characters")
            try:
                check_text(t)
            except ValueError as e:
                raise ValueError(f"texts[{i}]: {e}") from None
        return v


class Attention(BaseModel):
    labels: list[str]
    matrix: list[list[float]]
    cls: list[float]


class PredictResponse(BaseModel):
    label: str
    p_positive: float
    confidence: float
    uncertain: bool
    model_type: str
    run_id: str | None
    n_tokens: int
    tokens: list[str]
    attention: Attention | None
    input_hash: str
    prediction_id: int | None
    logged: bool
    latency_ms: float


class BatchResponse(BaseModel):
    predictions: list[PredictResponse]


class TrainRequest(BaseModel):
    """POST /train: retrain both models on a subset read from Supabase (free-tier sized)."""
    model_config = ConfigDict(extra="forbid")
    limit: int = Field(2000, ge=200, le=5000, description="Rows to read from `sequences` (all splits)")
    epochs: int = Field(2, ge=1, le=6)
    seed: int | None = None
