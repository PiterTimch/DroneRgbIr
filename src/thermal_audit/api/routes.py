import asyncio
import base64
import logging
import pathlib
from pathlib import Path

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse, Response

from thermal_audit.api.dependencies import GPU_LOCK, get_audit_service, get_pdf_renderer, list_weights
from thermal_audit.config import get_settings
from thermal_audit.services.audit_service import AuditService

router=APIRouter()
logger=logging.getLogger(__name__)


@router.get("/", response_class=HTMLResponse, include_in_schema=False)
async def web_client():
    page = Path(__file__).resolve().parent.parent / "web" / "index.html"
    return HTMLResponse(page.read_text(encoding="utf-8"))


async def _process(rgb_file:UploadFile,ir_file:UploadFile,sample_id:str|None,service:AuditService):
    rgb,ir=await rgb_file.read(),await ir_file.read()
    if not rgb or not ir: raise HTTPException(400,"Обидва файли (rgb_file та ir_file) мають бути непорожніми.")
    sid=sample_id or pathlib.Path(rgb_file.filename or ir_file.filename or "sample").stem
    try:
        async with GPU_LOCK: result=await asyncio.to_thread(service.analyze,rgb,ir,sid)
    except ValueError as exc: raise HTTPException(400,str(exc)) from exc
    markdown,model=await asyncio.to_thread(service.markdown,result)
    weight_path=getattr(service.detector,"weights_path",None)
    if weight_path:
        weight_id=pathlib.Path(weight_path).resolve().relative_to(get_settings().weights_dir.resolve()).as_posix()
    else:
        weight_id="injected-model"
    return result,markdown,model,weight_id


@router.get("/health")
async def health():
    s=get_settings(); device=s.device
    if device=="auto":
        try:
            import torch
            device="cuda" if torch.cuda.is_available() else "cpu"
        except ImportError: device="cpu"
    return {"status":"ok","model_type":s.model_type,"weights_dir":str(s.weights_dir),"available_weights":len(list_weights()),"device":device}


@router.get("/weights",summary="Список ваг у папці weights")
async def weights():
    return {"weights_dir":str(get_settings().weights_dir),"items":list_weights()}


@router.post("/analyze/json")
async def analyze(rgb_file:UploadFile=File(...),ir_file:UploadFile=File(...),sample_id:str|None=Form(None),service:AuditService=Depends(get_audit_service)):
    result,_,_,weight_id=await _process(rgb_file,ir_file,sample_id,service)
    return {"sample_id":result.sample_id,"generated_at_utc":result.generated_at_utc,"weight_id":weight_id,
            "analysis_kind":result.analysis_kind,"class_findings":result.class_findings,
            "quant_metrics":result.quant_metrics.model_dump()}


@router.post("/report/markdown",response_class=PlainTextResponse)
async def markdown(rgb_file:UploadFile=File(...),ir_file:UploadFile=File(...),sample_id:str|None=Form(None),service:AuditService=Depends(get_audit_service)):
    _,text,model,weight_id=await _process(rgb_file,ir_file,sample_id,service)
    return PlainTextResponse(text,media_type="text/markdown; charset=utf-8",headers={"X-AI-Model-Used":model,"X-Weights-ID":weight_id})


@router.post("/report/pdf")
async def pdf(rgb_file:UploadFile=File(...),ir_file:UploadFile=File(...),sample_id:str|None=Form(None),service:AuditService=Depends(get_audit_service),renderer=Depends(get_pdf_renderer)):
    result,text,model,weight_id=await _process(rgb_file,ir_file,sample_id,service)
    try:
        data=await asyncio.to_thread(renderer.render,text,result,model)
    except Exception as exc:
        logger.exception("PDF generation failed for sample %s",result.sample_id)
        raise HTTPException(status_code=500,detail=f"Не вдалося сформувати PDF: {type(exc).__name__}: {exc}") from exc
    return Response(data,media_type="application/pdf",headers={"Content-Disposition":f'attachment; filename="energy_audit_{result.sample_id}.pdf"',"X-AI-Model-Used":model,"X-Weights-ID":weight_id})


async def _process_batch(rgb_files: list[UploadFile], ir_files: list[UploadFile], sample_ids: list[str] | None,
                         service: AuditService):
    if not rgb_files or len(rgb_files) != len(ir_files):
        raise HTTPException(400, "Додайте однакову кількість RGB та IR файлів у тому самому порядку.")
    if len(rgb_files) > 50:
        raise HTTPException(413, "За один запит можна передати не більше 50 пар кадрів.")
    results, reports, models = [], [], []
    for index, (rgb_file, ir_file) in enumerate(zip(rgb_files, ir_files)):
        rgb, ir = await rgb_file.read(), await ir_file.read()
        if not rgb or not ir:
            raise HTTPException(400, f"Пара кадрів {index + 1}: обидва файли мають бути непорожніми.")
        sid = (sample_ids[index].strip() if sample_ids and index < len(sample_ids) and sample_ids[index].strip()
               else pathlib.Path(rgb_file.filename or f"sample_{index + 1}").stem)
        try:
            async with GPU_LOCK:
                result = await asyncio.to_thread(service.analyze, rgb, ir, sid)
        except ValueError as exc:
            raise HTTPException(400, f"Пара кадрів {index + 1}: {exc}") from exc
        report, model = await asyncio.to_thread(service.markdown, result)
        results.append(result); reports.append(report); models.append(model)
    combined = "\n\n---\n\n".join(f"## КАДР {i + 1}: {result.sample_id}\n\n{report}"
                                            for i, (result, report) in enumerate(zip(results, reports)))
    weight_path = getattr(service.detector, "weights_path", None)
    try:
        weight_id = pathlib.Path(weight_path).resolve().relative_to(get_settings().weights_dir.resolve()).as_posix() if weight_path else "injected-model"
    except ValueError:
        weight_id = pathlib.Path(weight_path).name if weight_path else "injected-model"
    return results, combined, ", ".join(dict.fromkeys(models)), weight_id


@router.post("/report/batch/markdown", response_class=PlainTextResponse)
async def batch_markdown(rgb_files: list[UploadFile] = File(...), ir_files: list[UploadFile] = File(...),
                         sample_ids: list[str] | None = Form(None), service: AuditService = Depends(get_audit_service)):
    _, text, model, weight_id = await _process_batch(rgb_files, ir_files, sample_ids, service)
    return PlainTextResponse(text, media_type="text/markdown; charset=utf-8",
                             headers={"X-AI-Model-Used": model, "X-Weights-ID": weight_id})


@router.post("/report/batch/pdf")
async def batch_pdf(rgb_files: list[UploadFile] = File(...), ir_files: list[UploadFile] = File(...),
                    sample_ids: list[str] | None = Form(None), service: AuditService = Depends(get_audit_service),
                    renderer=Depends(get_pdf_renderer)):
    results, text, model, weight_id = await _process_batch(rgb_files, ir_files, sample_ids, service)
    try:
        data = await asyncio.to_thread(renderer.render_batch, text, results, model)
    except Exception as exc:
        logger.exception("Batch PDF generation failed")
        raise HTTPException(status_code=500, detail=f"Не вдалося сформувати PDF: {type(exc).__name__}: {exc}") from exc
    return Response(data, media_type="application/pdf",
                    headers={"Content-Disposition": 'attachment; filename="thermal_audit_batch.pdf"',
                             "X-AI-Model-Used": model, "X-Weights-ID": weight_id})


@router.post("/report/batch")
async def batch_artifacts(rgb_files: list[UploadFile] = File(...), ir_files: list[UploadFile] = File(...),
                          sample_ids: list[str] | None = Form(None), service: AuditService = Depends(get_audit_service),
                          renderer=Depends(get_pdf_renderer)):
    results, text, model, weight_id = await _process_batch(rgb_files, ir_files, sample_ids, service)
    try:
        pdf_bytes = await asyncio.to_thread(renderer.render_batch, text, results, model)
    except Exception as exc:
        logger.exception("Batch PDF generation failed")
        raise HTTPException(status_code=500, detail=f"Не вдалося сформувати PDF: {type(exc).__name__}: {exc}") from exc
    return JSONResponse({"markdown": text, "pdf_base64": base64.b64encode(pdf_bytes).decode("ascii"),
                         "sample_count": len(results), "weight_id": weight_id, "model_used": model})
