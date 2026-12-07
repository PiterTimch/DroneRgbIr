import asyncio
from functools import lru_cache
from pathlib import Path

from fastapi import Form, HTTPException

from thermal_audit.config import Settings, get_settings
from thermal_audit.detectors.factory import DetectorFactory
from thermal_audit.reporting.llm_chain import LLMReportGenerator
from thermal_audit.reporting.pdf_renderer import PdfRenderer
from thermal_audit.reporting.service import ReportService
from thermal_audit.services.audit_service import AuditService
from thermal_audit.weight_registry import WeightRegistry

GPU_LOCK=asyncio.Lock()


def list_weights() -> list[dict]:
    settings=get_settings()
    return [weight.as_dict() for weight in WeightRegistry(settings).list()]


@lru_cache(maxsize=1)
def _service_for_path(path: str, modified_ns: int, size: int, model_type: str) -> AuditService:
    settings=get_settings()
    detector=DetectorFactory.create(settings,Path(path))
    return AuditService(detector,ReportService(LLMReportGenerator(settings)))


def get_audit_service(weight_id: str = Form(..., description="ID ваги зі списку GET /weights")) -> AuditService:
    settings=get_settings()
    try:
        weight=WeightRegistry(settings).resolve(weight_id)
    except KeyError as exc:
        raise HTTPException(status_code=404,detail=str(exc)) from exc
    try:
        stat=weight.path.stat()
        return _service_for_path(str(weight.path),stat.st_mtime_ns,stat.st_size,settings.model_type)
    except Exception as exc:
        raise HTTPException(status_code=422,detail=f"Вагу '{weight_id}' не вдалося завантажити: {exc}") from exc


def get_pdf_renderer()->PdfRenderer: return PdfRenderer()


def reset_dependencies():
    _service_for_path.cache_clear()
