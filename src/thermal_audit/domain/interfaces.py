from abc import ABC, abstractmethod

from thermal_audit.domain.models import AnalysisResult


class BaseDetector(ABC):
    @abstractmethod
    def predict(self, rgb_bytes: bytes, ir_bytes: bytes, sample_id: str) -> AnalysisResult: ...


class BaseReportGenerator(ABC):
    @abstractmethod
    def generate(self, result: AnalysisResult) -> tuple[str, str]: ...


class BasePdfRenderer(ABC):
    @abstractmethod
    def render(self, markdown: str, result: AnalysisResult, model_used: str) -> bytes: ...


class BaseVisualizer(ABC):
    @abstractmethod
    def render(self, *args, **kwargs) -> bytes: ...
