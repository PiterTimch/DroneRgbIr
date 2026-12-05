import asyncio
from functools import lru_cache

from thermal_audit.config import Settings, get_settings
from thermal_audit.detectors.factory import DetectorFactory
from thermal_audit.reporting.llm_chain import LLMReportGenerator
from thermal_audit.reporting.pdf_renderer import PdfRenderer
from thermal_audit.reporting.service import ReportService
from thermal_audit.services.audit_service import AuditService

GPU_LOCK=asyncio.Lock()


@lru_cache
def get_audit_service()->AuditService:
    settings=get_settings()
    return AuditService(DetectorFactory.create(settings),ReportService(LLMReportGenerator(settings)))


def get_pdf_renderer()->PdfRenderer: return PdfRenderer()


def reset_dependencies():
    get_audit_service.cache_clear()
