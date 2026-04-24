from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .engine import EquiVaultEngine
from .models import AuditConfig

app = FastAPI(title="EquiVault", version="0.1.0")
static_dir = Path(__file__).resolve().parent / "static"
app.mount("/static", StaticFiles(directory=static_dir), name="static")


@lru_cache(maxsize=1)
def get_engine() -> EquiVaultEngine:
    return EquiVaultEngine()


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/", response_class=FileResponse)
def root() -> FileResponse:
    return FileResponse(static_dir / "index.html")


@app.post("/api/audit")
async def audit_dataset(
    file: UploadFile = File(...),
    target_column: str = Form(...),
    protected_column: str = Form(...),
    quasi_identifiers: str = Form(...),
    sensitive_column: str | None = Form(default=None),
    k_value: int = Form(default=5),
    l_value: int = Form(default=3),
    t_threshold: float = Form(default=0.2),
    epsilon: float = Form(default=1.0),
    utility_weight: float = Form(default=0.4),
    fairness_weight: float = Form(default=0.35),
    privacy_weight: float = Form(default=0.25),
) -> dict:
    if not file.filename:
        raise HTTPException(status_code=400, detail="Please upload a CSV file.")

    columns = [column.strip() for column in quasi_identifiers.split(",") if column.strip()]
    if not columns:
        raise HTTPException(status_code=400, detail="At least one quasi-identifier is required.")

    try:
        payload = await file.read()
        report = get_engine().analyze_csv(
            payload,
            AuditConfig(
                target_column=target_column,
                protected_column=protected_column,
                quasi_identifiers=columns,
                sensitive_column=sensitive_column or None,
                k_value=k_value,
                l_value=l_value,
                t_threshold=t_threshold,
                epsilon=epsilon,
                utility_weight=utility_weight,
                fairness_weight=fairness_weight,
                privacy_weight=privacy_weight,
            ),
        )
        return report.model_dump()
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
