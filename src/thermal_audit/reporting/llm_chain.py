import os
import re
import json
from urllib.request import Request, urlopen

from openai import OpenAI

from thermal_audit.config import Settings
from thermal_audit.domain.models import AnalysisResult

_PROVIDERS=(
 ("groq","https://api.groq.com/openai/v1","groq_api_key","GROQ_MODEL"),
 ("gemini","https://generativelanguage.googleapis.com/v1beta/openai/","gemini_api_key","GEMINI_MODEL"),
 ("openrouter","https://openrouter.ai/api/v1","openrouter_api_key","OPENROUTER_MODEL"),
 ("deepseek","https://api.deepseek.com/v1","deepseek_api_key","DEEPSEEK_MODEL"),)
_NON_TEXT=("whisper","guard","tts","embed","image","audio","vision","moderation","robotics")


def _models(provider: str, base_url: str, key: str, model_env: str) -> list[str]:
    forced=os.getenv(model_env,"").strip()
    if forced: return [forced]
    try:
        request=Request(base_url.rstrip("/")+"/models",headers={"Authorization":f"Bearer {key}"})
        with urlopen(request,timeout=10) as response: data=json.loads(response.read().decode("utf-8"))
        ids=[str(item.get("id","")) for item in data.get("data",[]) if isinstance(item,dict)]
        ids=[m for m in ids if m and not any(word in m.lower() for word in _NON_TEXT)]
        if provider=="openrouter": ids=[m for m in ids if m.endswith(":free")]
        preference=("70b","120b","versatile","llama","qwen") if provider=="groq" else ("flash","pro") if provider=="gemini" else ("deepseek","llama","qwen")
        return sorted(ids,key=lambda m:("preview" in m.lower() or "exp" in m.lower(),next((i for i,p in enumerate(preference) if p in m.lower()),len(preference)),m))[:3]
    except Exception: return []


def clean_text(text: str) -> str:
    text=re.sub(r"(?m)^```[^\r\n]*\r?\n?|^```[ \t]*$","",text)
    return re.sub(r"<think>.*?</think>","",text,flags=re.S).strip()


class LLMReportGenerator:
    def __init__(self, settings: Settings): self.settings=settings

    def generate(self,result: AnalysisResult)->tuple[str,str]:
        system="""Напиши українською інженерний звіт з розділами ## 1, ## 2, ## 3. Не вигадуй даних. ir_*_norm — нормовані 0–1, не температури. Контраст нижче 1.0 σ означає слабкий контраст. Індекс нижче 1.0 — у межах еталона. Аномалії є приводом для інструментальної перевірки, не підтвердженими дефектами. Не посилюй condition_category."""
        for name,url,key_name,model_env in _PROVIDERS:
            key=getattr(self.settings,key_name)
            if not key: continue
            for model in _models(name,url,key,model_env):
                try:
                    response=OpenAI(api_key=key,base_url=url,timeout=30,max_retries=0).chat.completions.create(model=model,temperature=.2,max_tokens=2000,messages=[{"role":"system","content":system},{"role":"user","content":str(result.quant_metrics.model_dump())}])
                    text=clean_text(response.choices[0].message.content or "")
                    if all(h in text for h in ("## 1","## 2","## 3")): return text+"\n",f"{name}/{model}"
                except Exception: continue
        from thermal_audit.reporting.fallback import generate_fallback
        return generate_fallback(result,"AI-провайдери недоступні або не задано модель; використано резервний генератор."),"deterministic-engineering-fallback"
