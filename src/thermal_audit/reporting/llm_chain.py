import os
import re
import json
import logging
from urllib.request import Request, urlopen

from openai import OpenAI

from thermal_audit.config import Settings
from thermal_audit.domain.models import AnalysisResult

logger = logging.getLogger(__name__)

_PROVIDERS=(
 ("groq","https://api.groq.com/openai/v1","groq_api_key","GROQ_MODEL"),
 ("gemini","https://generativelanguage.googleapis.com/v1beta/openai/","gemini_api_key","GEMINI_MODEL"),
 ("openrouter","https://openrouter.ai/api/v1","openrouter_api_key","OPENROUTER_MODEL"),
 ("deepseek","https://api.deepseek.com/v1","deepseek_api_key","DEEPSEEK_MODEL"),)
_NON_TEXT=("whisper","guard","tts","embed","image","audio","vision","moderation","robotics")


def _models(provider: str, base_url: str, key: str, model_env: str) -> list[str]:
    forced=os.getenv(model_env,"").strip()
    if forced: return [forced]
    if provider == "deepseek":
        # Keep the demo's known chat model as the default; model discovery is
        # not required for DeepSeek's OpenAI-compatible chat endpoint.
        return ["deepseek-chat"]
    try:
        request=Request(base_url.rstrip("/")+"/models",headers={"Authorization":f"Bearer {key}"})
        with urlopen(request,timeout=10) as response: data=json.loads(response.read().decode("utf-8"))
        ids=[str(item.get("id","")).removeprefix("models/") for item in data.get("data",[]) if isinstance(item,dict)]
        ids=[m for m in ids if m and not any(word in m.lower() for word in _NON_TEXT)]
        if provider=="openrouter": ids=[m for m in ids if m.endswith(":free")]
        preference=("120b","70b","versatile","llama","qwen") if provider=="groq" else ("3.5-flash-lite","3.5-flash","flash","pro") if provider=="gemini" else ("deepseek","llama","qwen")
        selected=sorted(ids,key=lambda m:("preview" in m.lower() or "exp" in m.lower(),next((i for i,p in enumerate(preference) if p in m.lower()),len(preference)),m))[:3]
        if provider == "gemini":
            selected = ["gemini-3.5-flash-lite"] + [m for m in selected if m != "gemini-3.5-flash-lite"]
        if provider == "openrouter" and not selected:
            selected=["deepseek/deepseek-r1:free","qwen/qwen3-235b-a22b:free","mistralai/mistral-small-3.2-24b-instruct:free"]
        logger.info("LLM %s: знайдено моделей=%d; до перевірки: %s", provider, len(ids), ", ".join(selected) or "немає")
        return selected
    except Exception as exc:
        logger.warning("LLM %s: не вдалося отримати /models: %s", provider, exc)
        if provider == "openrouter":
            return ["deepseek/deepseek-r1:free","qwen/qwen3-235b-a22b:free","mistralai/mistral-small-3.2-24b-instruct:free"]
        if provider == "gemini":
            return ["gemini-3.5-flash-lite","gemini-3.5-flash"]
        if provider == "groq":
            return ["openai/gpt-oss-120b","openai/gpt-oss-20b"]
        return []


def clean_text(text: str) -> str:
    text=re.sub(r"(?m)^```[^\r\n]*\r?\n?|^```[ \t]*$","",text)
    return re.sub(r"<think>.*?</think>","",text,flags=re.S).strip()


class LLMReportGenerator:
    def __init__(self, settings: Settings): self.settings=settings

    def generate(self,result: AnalysisResult)->tuple[str,str]:
        if result.analysis_kind == "multiclass":
            from thermal_audit.reporting.fallback import generate_multiclass_fallback
            return generate_multiclass_fallback(result),"deterministic-multiclass-engineering-report"
        configured=[name for name,_,key_name,_ in _PROVIDERS if getattr(self.settings,key_name)]
        if not configured:
            logger.warning("LLM: жоден API-ключ не налаштований")
        system="""Підготуй українською формальний звіт за результатами термовізійного та візуального обстеження, стилістично подібний до інженерного висновку у звіті з тепловізійної зйомки будівлі. Дотримуйся цієї структури:
# ЗВІТ ЗА РЕЗУЛЬТАТАМИ ТЕРМОВІЗІЙНОГО ТА ВІЗУАЛЬНОГО ОБСТЕЖЕННЯ (RGB + IR)
**Ідентифікатор зразка:** <значення з даних>
**Дата аналізу (UTC):** <значення з даних>
**Об'єкт / адреса:** не надано, якщо цих даних немає у вхідних даних
**Категорія технічного стану:** <condition_category дослівно>
## 1. Мета та методика обстеження
## 2. Результати аналізу термограми та RGB-зображення
Включи Markdown-таблицю: Показник | Значення | Пояснення. Після таблиці дай окремо короткий аналіз IR та RGB.
## 3. Висновок
## 4. Рекомендації
## 5. Обмеження

Правила достовірності:
- Не вигадуй адресу, тип об'єкта, місце зони на будівлі, температуру, умови зйомки, причину дефекту або вимірювання, яких немає у вхідних даних.
- Цей сервіс отримує одну пару RGB та IR. Не стверджуй, що кадр показує зовнішню чи внутрішню конструкцію, якщо цього не задано.
- Усі ir_*_norm — нормована інтенсивність 0-1, а не температура в °C. Не називай це температурним відхиленням чи тепловтратою.
- Називай позначені ділянки «зонами відхилень/кандидатами для перевірки», а не підтвердженими дефектами.
- ir_thermal_contrast_z нижче 1.0 σ означає слабкий контраст; thermal_score_to_normal_ratio або visual_score_to_normal_ratio нижче 1.0 означає значення в межах відповідного еталона.
- Скопіюй condition_category без змін і не роби сильніших висновків, ніж вона дозволяє.
- Пиши лаконічно, у стилі технічного акта. Не додавай вступу від себе та не дублюй ідентифікатор. Для інтервалів використовуй звичайний дефіс ASCII, не типографічне тире."""
        attempted=[]
        for name,url,key_name,model_env in _PROVIDERS:
            key=getattr(self.settings,key_name)
            if not key: continue
            models=_models(name,url,key,model_env)
            if not models:
                logger.warning("LLM %s: ключ задано, але моделей для запиту не знайдено", name)
            for model in models:
                attempted.append(f"{name}/{model}")
                try:
                    input_data={"sample_id":result.sample_id,"analysis_date_utc":result.generated_at_utc,"object_or_address":"not provided","quant_metrics":result.quant_metrics.model_dump()}
                    response=OpenAI(api_key=key,base_url=url,timeout=30,max_retries=0).chat.completions.create(model=model,temperature=.2,max_tokens=3000,messages=[{"role":"system","content":system},{"role":"user","content":json.dumps(input_data,ensure_ascii=False,indent=2)}])
                    text=clean_text(response.choices[0].message.content or "")
                    if all(h in text for h in ("## 1","## 2","## 3","## 4","## 5")):
                        logger.info("LLM звіт згенеровано провайдером %s моделлю %s",name,model)
                        return text+"\n",f"{name}/{model}"
                    logger.warning("LLM %s/%s повернула порожню або неповну структуру звіту",name,model)
                except Exception as exc:
                    logger.warning("LLM %s/%s запит не пройшов: %s",name,model,exc)
        from thermal_audit.reporting.fallback import generate_fallback
        if not configured:
            note="не налаштовано API-ключі провайдерів (GROQ_API_KEY, GEMINI_API_KEY, OPENROUTER_API_KEY, DEEPSEEK_API_KEY); використано резервний генератор"
        elif not attempted:
            note="ключі задані, але жодна модель не пройшла discovery; перевірте ключі, доступ до /models або задайте *_MODEL; використано резервний генератор"
        else:
            note="усі перевірені LLM-моделі відхилили запит або повернули некоректний звіт ("+", ".join(attempted)+"); використано резервний генератор"
        return generate_fallback(result,note),"deterministic-engineering-fallback"
