from thermal_audit.domain.models import AnalysisResult
from thermal_audit.reporting.llm_chain import LLMReportGenerator


class ReportService:
    def __init__(self, generator: LLMReportGenerator): self.generator=generator
    def generate(self,result:AnalysisResult): return self.generator.generate(result)
