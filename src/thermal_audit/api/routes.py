import asyncio
from pathlib import Path

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from fastapi.responses import PlainTextResponse, Response

from thermal_audit.api.dependencies import GPU_LOCK, get_audit_service, get_pdf_renderer
from thermal_audit.config import get_settings
from thermal_audit.services.audit_service import AuditService

router=APIRouter()


async def _process(rgb_file:UploadFile,ir_file:UploadFile,sample_id:str|None,service:AuditService):
    rgb,ir=await rgb_file.read(),await ir_file.read()
    if not rgb or not ir: raise HTTPException(400,"Обидва файли (rgb_file та ir_file) мають бути непорожніми.")
    sid=sample_id or Path(rgb_file.filename or ir_file.filename or "sample").stem
    try:
        async with GPU_LOCK: result=await asyncio.to_thread(service.analyze,rgb,ir,sid)
    except ValueError as exc: raise HTTPException(400,str(exc)) from exc
    markdown,model=await asyncio.to_thread(service.markdown,result)
    return result,markdown,model


@router.get("/health")
async def health():
    s=get_settings(); device=s.device
    if device=="auto":
        try:
            import torch
            device="cuda" if torch.cuda.is_available() else "cpu"
        except ImportError: device="cpu"
    return {"status":"ok","model_type":s.model_type,"weights_path":str(s.supervised_weights_path if s.model_type=="supervised_pt" else s.patchcore_weights_path),"device":device}


@router.post("/analyze/json")
async def analyze(rgb_file:UploadFile=File(...),ir_file:UploadFile=File(...),sample_id:str|None=Form(None),service:AuditService=Depends(get_audit_service)):
    result,_,_=await _process(rgb_file,ir_file,sample_id,service)
    return {"sample_id":result.sample_id,"generated_at_utc":result.generated_at_utc,"quant_metrics":result.quant_metrics.model_dump()}


@router.post("/report/markdown",response_class=PlainTextResponse)
async def markdown(rgb_file:UploadFile=File(...),ir_file:UploadFile=File(...),sample_id:str|None=Form(None),service:AuditService=Depends(get_audit_service)):
    _,text,model=await _process(rgb_file,ir_file,sample_id,service)
    return PlainTextResponse(text,media_type="text/markdown; charset=utf-8",headers={"X-AI-Model-Used":model})


@router.post("/report/pdf")
async def pdf(rgb_file:UploadFile=File(...),ir_file:UploadFile=File(...),sample_id:str|None=Form(None),service:AuditService=Depends(get_audit_service),renderer=Depends(get_pdf_renderer)):
    result,text,model=await _process(rgb_file,ir_file,sample_id,service)
    data=await asyncio.to_thread(renderer.render,text,result,model)
    return Response(data,media_type="application/pdf",headers={"Content-Disposition":f'attachment; filename="energy_audit_{result.sample_id}.pdf"',"X-AI-Model-Used":model})
