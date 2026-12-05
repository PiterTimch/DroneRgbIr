from fastapi.testclient import TestClient

from thermal_audit.api.app import create_app
from thermal_audit.api.dependencies import get_audit_service, reset_dependencies
from thermal_audit.config import get_settings
from thermal_audit.detectors.supervised_pt import SupervisedPtDetector
from thermal_audit.reporting.llm_chain import LLMReportGenerator
from thermal_audit.reporting.service import ReportService
from thermal_audit.services.audit_service import AuditService
from test_detectors import DummyModel


def client_with_mock():
    get_settings.cache_clear()
    settings=get_settings()
    service=AuditService(SupervisedPtDetector(settings,DummyModel()),ReportService(LLMReportGenerator(settings)))
    app=create_app(); app.dependency_overrides[get_audit_service]=lambda:service
    return TestClient(app)


def test_health():
    with TestClient(create_app()) as client:
        assert client.get("/health").json()["status"]=="ok"


def test_api_json_and_reports(image_pair_bytes):
    rgb,ir=image_pair_bytes
    with client_with_mock() as client:
        data={"rgb_file":("rgb.png",rgb,"image/png"),"ir_file":("ir.png",ir,"image/png")}
        response=client.post("/analyze/json",files=data)
        assert response.status_code==200 and "quant_metrics" in response.json()
        response=client.post("/report/markdown",files=data)
        assert response.status_code==200 and "## 1" in response.text
        response=client.post("/report/pdf",files=data)
        assert response.status_code==200 and response.content.startswith(b"%PDF")


def test_api_rejects_empty_file(image_pair_bytes):
    with client_with_mock() as client:
        assert client.post("/analyze/json",files={"rgb_file":("rgb.png",b"","image/png"),"ir_file":("ir.png",image_pair_bytes[1],"image/png")}).status_code==400
