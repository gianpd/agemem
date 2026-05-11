"""
api/v1/embed.py
───────────────
Embedding search endpoint — finds the top-k nearest prezziari entries
for a given natural-language description using FAISS cosine search.
"""

from __future__ import annotations

import asyncio
import logging

from fastapi import APIRouter, HTTPException

from api.v1.schemas import EmbedRequest, EmbedResponse, EmbedResult
from memory.prezziari_search import PrezziariSearcher, get_prezziari_searcher

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/embed", tags=["embed"])


@router.post("", response_model=EmbedResponse)
async def embed_search(request: EmbedRequest) -> EmbedResponse:
    """
    Embed a text description and return the top-k nearest prezziari entries.

    Uses the same Qwen3-Embedding-0.6B model as the prezziari embed script
    and FAISS IndexFlatIP for exact cosine similarity search.
    """
    try:
        if request.prezziario_path:
            searcher = PrezziariSearcher(request.prezziario_path)
        else:
            searcher = get_prezziari_searcher()

        loop = asyncio.get_running_loop()
        matches = await loop.run_in_executor(
            None,
            lambda: searcher.search(request.text, request.top_k),
        )
        results = [EmbedResult(**m.to_dict()) for m in matches]
        return EmbedResponse(
            query=request.text,
            results=results,
            index_size=searcher.ntotal,
        )
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception:
        logger.exception("Embed search failed for query: %.100s...", request.text)
        raise HTTPException(status_code=500, detail="Internal server error")
