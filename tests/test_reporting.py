from thermal_audit.config import Settings
from thermal_audit.domain.models import AnalysisResult, QuantMetrics
from thermal_audit.reporting.fallback import generate_fallback
from thermal_audit.reporting.llm_chain import LLMReportGenerator, clean_text
from thermal_audit.reporting.pdf_renderer import PdfRenderer
import numpy as np


def sample_result():
    metrics=QuantMetrics(condition_category="ЛОКАЛЬНІ ВІДХИЛЕННЯ",thermal_defect_area_percent=1,thermal_zones_count=1,thermal_largest_zone_percent=1,thermal_anomaly_score=.8,thermal_score_to_normal_ratio=1.2,ir_thermal_contrast_z=.4,ir_anomaly_minus_background_norm=.1,ir_mean_norm=.4,ir_std_norm=.2,ir_p95_norm=.8,visual_defect_area_percent=1,visual_anomaly_score=.7,visual_score_to_normal_ratio=1)
    import matplotlib.pyplot as plt
    from io import BytesIO
    b=BytesIO(); plt.imsave(b,np.zeros((32,32,3),dtype=np.uint8),format="png")
    return AnalysisResult.create(sample_id="test",amap_ir=np.zeros((32,32)),amap_rgb=np.zeros((32,32)),mask_ir=np.zeros((32,32),bool),mask_rgb=np.zeros((32,32),bool),quant_metrics=metrics,panel_png_bytes=b.getvalue())


def test_fallback_report_has_required_sections_and_limits():
    text=generate_fallback(sample_result())
    assert all(h in text for h in ("## 1","## 2","## 3","## 4"))
    assert "не температури" in text


def test_llm_falls_back_without_keys():
    text,model=LLMReportGenerator(Settings()).generate(sample_result())
    assert "## 1" in text and model=="deterministic-engineering-fallback"


def test_clean_text_removes_think_block():
    assert clean_text("<think>hidden</think>\nvisible")=="visible"


def test_pdf_renderer_returns_pdf_bytes():
    result=sample_result(); text=generate_fallback(result)
    assert PdfRenderer().render(text,result,"test").startswith(b"%PDF")


def test_multiclass_report_describes_findings_and_limits_heat_loss_claims():
    result=sample_result()
    result.analysis_kind="multiclass"
    result.class_findings=[{"class_id":1,"class_name":"class_1","area_percent":1.2,"zone_count":2,
                            "mean_confidence":.91,"relative_ir_contrast":.02,
                            "zones":[{"area_percent":.7,"bounds_percent":[10,20,30,40]}]}]
    text,model=LLMReportGenerator(Settings()).generate(result)
    assert model=="deterministic-multiclass-engineering-report"
    assert "Cracks" in text and "class_1" not in text and "тепловтрат" in text and "не є каліброваною температурою" in text
    assert PdfRenderer().render(text,result,model).startswith(b"%PDF")
