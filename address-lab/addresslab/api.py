"""FastAPI endpoints. Prepare one estimator per server process."""
from contextlib import asynccontextmanager
import os
from typing import Literal

from fastapi import FastAPI, HTTPException, Request, Response, UploadFile
from pydantic import BaseModel, ConfigDict, Field, field_validator

from .batch import MAX_BYTES, MAX_LENGTH, check_address, parse_upload, results_csv
from .model import VERSION, AddressModel
from .saved import SavedModel


class Address(BaseModel):
    model_config = ConfigDict(extra="forbid")
    property_address: str = Field(
        min_length=1, max_length=MAX_LENGTH,
        examples=["Flat 204, Cedar Heights, Lakeview Road"],
    )

    @field_validator("property_address")
    @classmethod
    def validate_address(cls, value):
        return check_address(value)


class Result(BaseModel):
    categories: str
    confidence: float = Field(ge=0, le=1, description="Top probability on the demo model")
    needs_review: bool


class Prediction(Result):
    probabilities: dict[str, float]
    signals: list[str]


class BatchRow(Result):
    id: str


class BatchOutput(BaseModel):
    total: int
    review_count: int
    rows: list[BatchRow]


@asynccontextmanager
async def lifespan(app: FastAPI):
    folder = os.getenv("ADDRESSLAB_TRUSTED_PROJECT")
    app.state.model = SavedModel(folder) if folder else AddressModel()
    yield


app = FastAPI(
    title="Address Lab",
    description="Classify one address or a CSV. Check /model for the active model and evaluation data.",
    version=VERSION, lifespan=lifespan,
)


@app.get("/health", tags=["Service"])
def health():
    return {"status": "ok", "version": VERSION}


@app.get("/model", tags=["Service"])
def model_report(request: Request):
    """Evaluation scores when available. Matrix rows are true classes, columns are predictions."""
    return request.app.state.model.metrics


@app.post("/predict", response_model=Prediction, tags=["Predictions"])
def predict(data: Address, request: Request):
    """Score one address, including all classes and supporting words."""
    return request.app.state.model.classify([data.property_address], explain=True)[0]


@app.post(
    "/predict/batch", tags=["Predictions"], response_model=BatchOutput,
    responses={200: {"content": {"text/csv": {}}}, 413: {"description": "File too large"}},
)
def predict_batch(file: UploadFile, request: Request, output: Literal["json", "csv", "labels"] = "json"):
    """Upload UTF-8 CSV with id and property_address. Choose JSON, full CSV or labels only."""
    raw = file.file.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise HTTPException(413, "The CSV exceeds the 2 MB limit.")
    try:
        records = parse_upload(raw)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc

    # Bound the size of each temporary feature matrix, even for long files.
    rows = []
    for start in range(0, len(records), 256):
        chunk = records[start:start + 256]
        labels = request.app.state.model.classify([address for _, address in chunk])
        rows.extend({"id": record[0], **item} for record, item in zip(chunk, labels, strict=True))
    if output != "json":
        return Response(
            results_csv(rows, labels_only=output == "labels"), media_type="text/csv",
            headers={"Content-Disposition": 'attachment; filename="predictions.csv"'},
        )
    return {"total": len(rows), "review_count": sum(r["needs_review"] for r in rows), "rows": rows}
