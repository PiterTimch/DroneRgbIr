import base64
from pathlib import Path, PurePath
from urllib.parse import urlparse

import httpx
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse

from thermal_audit_client.pairing import pair_by_name

app = FastAPI(title="Thermal Audit Client")


def normalize_server_url(value: str) -> str:
    url = value.strip().rstrip("/")
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc or parsed.username or parsed.password:
        raise HTTPException(400, "Вкажіть коректну адресу API з http:// або https://.")
    return url


def report_form_data(weight_id: str, pairs: list[tuple[str, str]]) -> dict[str, str | list[str]]:
    return {"weight_id": weight_id, "sample_ids": [PurePath(rgb_name).stem for rgb_name, _ in pairs]}


async def fetch_weights(server_url: str) -> dict:
    url = normalize_server_url(server_url)
    try:
        async with httpx.AsyncClient(timeout=30, follow_redirects=False) as client:
            response = await client.get(f"{url}/weights")
    except httpx.HTTPError as exc:
        raise HTTPException(502, f"Не вдалося з’єднатися з API: {type(exc).__name__}.") from exc
    if not response.is_success:
        raise HTTPException(502, f"API повернув помилку {response.status_code} для /weights.")
    try:
        data = response.json()
    except ValueError as exc:
        raise HTTPException(502, "API повернув некоректну відповідь зі списком ваг.") from exc
    if not isinstance(data, dict) or not isinstance(data.get("items"), list):
        raise HTTPException(502, "У відповіді API немає списку ваг.")
    return data


@app.get("/", response_class=HTMLResponse)
async def home():
    return HTMLResponse((Path(__file__).parent / "index.html").read_text(encoding="utf-8"))


@app.get("/api/weights")
async def weights(server_url: str):
    return await fetch_weights(server_url)


@app.post("/api/report")
async def report(
    server_url: str = Form(...),
    weight_id: str = Form(...),
    rgb_files: list[UploadFile] = File(...),
    ir_files: list[UploadFile] = File(...),
):
    url = normalize_server_url(server_url)
    try:
        pairs = pair_by_name([file.filename or "" for file in rgb_files], [file.filename or "" for file in ir_files])
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    if len(pairs) > 50:
        raise HTTPException(413, "За один запит можна передати не більше 50 пар кадрів.")
    rgb_by_name = {file.filename or "": file for file in rgb_files}
    ir_by_name = {file.filename or "": file for file in ir_files}
    files = []
    for rgb_name, ir_name in pairs:
        rgb_data, ir_data = await rgb_by_name[rgb_name].read(), await ir_by_name[ir_name].read()
        if not rgb_data or not ir_data:
            raise HTTPException(400, f"Пара {PurePath(rgb_name).stem}: обидва файли мають бути непорожніми.")
        files.extend([
            ("rgb_files", (rgb_name, rgb_data, rgb_by_name[rgb_name].content_type or "application/octet-stream")),
            ("ir_files", (ir_name, ir_data, ir_by_name[ir_name].content_type or "application/octet-stream")),
        ])
    data = report_form_data(weight_id, pairs)
    try:
        async with httpx.AsyncClient(timeout=900, follow_redirects=False) as client:
            response = await client.post(f"{url}/report/batch", data=data, files=files)
    except httpx.HTTPError as exc:
        raise HTTPException(502, f"Не вдалося виконати запит до API: {type(exc).__name__}.") from exc
    if not response.is_success:
        try:
            detail = response.json().get("detail", "")
        except (ValueError, AttributeError):
            detail = ""
        raise HTTPException(response.status_code if response.status_code < 500 else 502,
                            detail or f"API повернув помилку {response.status_code}.")
    try:
        result = response.json()
        pdf = base64.b64decode(result["pdf_base64"], validate=True)
        if not pdf.startswith(b"%PDF"):
            raise ValueError
    except (ValueError, KeyError, TypeError) as exc:
        raise HTTPException(502, "API повернув некоректний PDF звіт.") from exc
    return {"markdown": result.get("markdown", ""), "pdf_base64": base64.b64encode(pdf).decode("ascii"),
            "sample_count": result.get("sample_count", len(pairs)), "weight_id": result.get("weight_id", weight_id)}
