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


def test_web_client_is_served():
    with TestClient(create_app()) as client:
        response=client.get("/")
        assert response.status_code==200
        assert "RGB + IR" in response.text and "report/batch" in response.text and "data-kind=\"rgb\"" in response.text


def test_swagger_report_forms_expose_weight_id():
    with TestClient(create_app()) as client:
        schema=client.get("/openapi.json").json()
        request_schema=schema["paths"]["/report/markdown"]["post"]["requestBody"]["content"]["multipart/form-data"]["schema"]
        component=schema["components"]["schemas"][request_schema["$ref"].rsplit("/",1)[-1]]
        assert "weight_id" in component["properties"]


def test_api_json_and_reports(image_pair_bytes):
    rgb,ir=image_pair_bytes
    with client_with_mock() as client:
        data={"rgb_file":("rgb.png",rgb,"image/png"),"ir_file":("ir.png",ir,"image/png")}
        response=client.post("/analyze/json",files=data,data={"weight_id":"fixture.pt"})
        assert response.status_code==200 and "quant_metrics" in response.json()
        response=client.post("/report/markdown",files=data,data={"weight_id":"fixture.pt"})
        assert response.status_code==200 and "## 1" in response.text
        response=client.post("/report/pdf",files=data,data={"weight_id":"fixture.pt"})
        assert response.status_code==200 and response.content.startswith(b"%PDF")


def test_api_rejects_empty_file(image_pair_bytes):
    with client_with_mock() as client:
        assert client.post("/analyze/json",files={"rgb_file":("rgb.png",b"","image/png"),"ir_file":("ir.png",image_pair_bytes[1],"image/png")},data={"weight_id":"fixture.pt"}).status_code==400


def test_batch_report_returns_markdown_and_pdf(image_pair_bytes):
    rgb,ir=image_pair_bytes
    files=[("rgb_files",("rgb.png",rgb,"image/png")),("ir_files",("ir.png",ir,"image/png"))]
    with client_with_mock() as client:
        response=client.post("/report/batch",files=files,data={"weight_id":"fixture.pt","sample_ids":"sample"})
        assert response.status_code==200
        body=response.json()
        import base64
        assert "## КАДР 1: sample" in body["markdown"]
        assert base64.b64decode(body["pdf_base64"]).startswith(b"%PDF")
