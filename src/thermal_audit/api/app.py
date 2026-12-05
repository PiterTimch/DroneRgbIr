from fastapi import FastAPI

from thermal_audit.api.routes import router


def create_app()->FastAPI:
    app=FastAPI(title="Thermal and Visual Audit API",description="RGB + IR building audit",version="0.1.0")
    app.include_router(router)
    return app


app=create_app()
