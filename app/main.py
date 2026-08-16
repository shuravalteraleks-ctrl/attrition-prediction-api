from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.exceptions import RequestValidationError

from .schemas import EmployeeFeatures, PredictionResponse, ErrorResponse
from .model_service import model_service

app = FastAPI(title="Attrition Prediction API", version="1.0.0")

# на время разработки открыто всем; на проде сузь до конкретных origin'ов
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    # превращаем стандартную ошибку валидации Pydantic в наш ErrorResponse-контракт
    first_error = exc.errors()[0]
    field = ".".join(str(p) for p in first_error["loc"] if p != "body")
    return JSONResponse(
        status_code=400,
        content=ErrorResponse(
            error="validation_error",
            message=first_error["msg"],
            field=field,
        ).model_dump(),
    )


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict", response_model=PredictionResponse)
def predict(payload: EmployeeFeatures):
    try:
        probability = model_service.predict_proba(payload.model_dump())
    except Exception:
        return JSONResponse(
            status_code=500,
            content=ErrorResponse(
                error="server_error",
                message="prediction failed",
            ).model_dump(),
        )

    return PredictionResponse(
        probability=round(probability, 4),
        risk_level=model_service.risk_level(probability),
    )
