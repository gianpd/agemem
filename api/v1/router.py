"""
api/v1/router.py
─────────────────
V1 API router — aggregates all V1 sub-routers.
"""

from fastapi import APIRouter

from api.v1.chat import router as chat_router
from api.v1.chat_stream import router as chat_stream_router
from api.v1.documents import router as documents_router
from api.v1.quick_chat import router as quick_chat_router
from api.v1.retrieval import router as retrieval_router
from api.v1.embed import router as embed_router
from api.v1.tenant_chat import router as tenant_chat_router

v1_router = APIRouter()
v1_router.include_router(documents_router)
v1_router.include_router(retrieval_router)
v1_router.include_router(chat_router)
v1_router.include_router(chat_stream_router)
v1_router.include_router(quick_chat_router)
v1_router.include_router(tenant_chat_router)
v1_router.include_router(embed_router)
