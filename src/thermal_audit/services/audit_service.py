from thermal_audit.domain.interfaces import BaseDetector
from thermal_audit.domain.models import AnalysisResult
from thermal_audit.reporting.service import ReportService


class AuditService:
    def __init__(self, detector: BaseDetector, reports: ReportService): self.detector,self.reports=detector,reports
    def analyze(self,rgb:bytes,ir:bytes,sample_id:str)->AnalysisResult: return self.detector.predict(rgb,ir,sample_id)
    def markdown(self,result:AnalysisResult): return self.reports.generate(result)
