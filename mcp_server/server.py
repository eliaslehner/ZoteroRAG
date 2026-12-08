"""MCP server exposing the RAG index to Claude Desktop.

Tools:
    - search_papers:    Semantic search across the whole library
    - verify_claim:     Check if a claim is supported by a specific paper
    - get_paper_context: Expand a hit with surrounding chunks
    - list_papers:      Show what's indexed
    - reindex:          Update the index in the background or check its status

Run with:
    python -m mcp_server.server
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import sys
import threading
import time
from typing import Any

import psutil
from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import TextContent, Tool

from indexer.config import Config
from indexer.locking import _safe_close

from .reindex import ReindexJob
from .search import HYBRID_SCORE_TYPES, SearchEngine, SearchHit

logger = logging.getLogger("zotero_rag_mcp")


# --- Output formatters ----------------------------------------------------

def _format_hit(hit: SearchHit, include_full_text: bool = True) -> dict[str, Any]:
    """Format a SearchHit for Claude. Balance detail vs token usage."""
    out = {
        "score": round(hit.score, 4),
        "reference": hit.short_reference(),
        "zotero_key": hit.zotero_key,
        "page": hit.page,
        "page_end": hit.page_end,
        "chunk_idx": hit.chunk_idx,
    }
    if hit.title:
        out["title"] = hit.title
    if hit.authors:
        out["authors"] = hit.authors
    if hit.year:
        out["year"] = hit.year
    if hit.citation_key:
        out["citation_key"] = hit.citation_key
    if include_full_text:
        out["text"] = hit.text
    else:
        # Truncate for listing
        out["text_preview"] = hit.text[:200] + ("…" if len(hit.text) > 200 else "")
    return out


def _text_response(data: Any) -> list[TextContent]:
    """MCP expects TextContent — we serialize data as pretty JSON."""
    return [TextContent(type="text", text=json.dumps(data, ensure_ascii=False, indent=2))]


# --- Server setup ---------------------------------------------------------

cfg = Config.load()
engine: SearchEngine
reindex_job: ReindexJob

app: Server = Server(
    "zotero-rag-mcp",
    instructions=(
        "When the source is unknown, use search_papers. For a known paper, use "
        "verify_claim with its attachment key. Use list_papers to find the key if needed. "
        "If the wording is ambiguous, read the surrounding text with get_paper_context. "
        "Search scores rank passages by relevance to the query. Quote the relevant text and cite the "
        "paper and PDF page or range returned. Explain whether the text supports, qualifies, "
        "or contradicts the claim, or whether the evidence is insufficient."
    ),
)


@app.list_tools()
async def list_tools() -> list[Tool]:
    return [
        Tool(
            name="reindex",
            description=(
                "Update the index from local Zotero storage in the background. "
                "Search remains available. Use status_only to check the latest build."
            ),
            inputSchema={"type": "object", "properties": {
                "status_only": {"type": "boolean", "default": False},
            }},
        ),
        Tool(
            name="search_papers",
            description=(
                "Search your indexed Zotero library for passages relevant to your query. "
                "Year filters exclude papers without a recorded publication year."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Natural-language description of what you're looking for.",
                    },
                    "top_k": {
                        "type": "integer",
                        "description": f"How many results to return (default {cfg.mcp.default_top_k}, max {cfg.mcp.max_top_k}).",
                        "default": cfg.mcp.default_top_k,
                    },
                    "year_min": {
                        "type": "integer",
                        "description": "Optional: only papers published at or after this year.",
                    },
                    "year_max": {
                        "type": "integer",
                        "description": "Optional: only papers published at or before this year.",
                    },
                },
                "required": ["query"],
            },
        ),
        Tool(
            name="verify_claim",
            description=(
                "Retrieve passages in one paper to check a proposed citation. Read the "
                "ranked passages in context to judge whether they support, qualify or "
                "contradict the claim. Scores rank passages for review."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "claim": {
                        "type": "string",
                        "description": "The exact claim being made — quote it faithfully from your draft.",
                    },
                    "zotero_key": {
                        "type": "string",
                        "description": "The 8-char Zotero item key of the paper being cited.",
                    },
                    "top_k": {
                        "type": "integer",
                        "description": f"Number of passages to return (default {cfg.mcp.verify_top_k}, max {cfg.mcp.max_top_k}).",
                        "default": cfg.mcp.verify_top_k,
                    },
                },
                "required": ["claim", "zotero_key"],
            },
        ),
        Tool(
            name="get_paper_context",
            description=(
                "Expand around a specific passage in a paper by returning the surrounding chunks. "
                "Use this after verify_claim or search_papers when you need more context to "
                "judge whether a passage really supports a claim, or to understand the "
                "argument around a citation."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "zotero_key": {
                        "type": "string",
                        "description": "The 8-char Zotero item key of the paper.",
                    },
                    "chunk_idx": {
                        "type": "integer",
                        "description": "The chunk index to center on (from previous search results).",
                    },
                    "page": {
                        "type": "integer",
                        "description": "Alternative to chunk_idx: center on a specific page.",
                    },
                    "radius": {
                        "type": "integer",
                        "description": "How many chunks before and after to include (default 2).",
                        "default": 2,
                    },
                },
                "required": ["zotero_key"],
            },
        ),
        Tool(
            name="list_papers",
            description=(
                "List all papers currently indexed in the RAG store, with their metadata. "
                "Useful for getting an overview, finding a Zotero key for a specific paper, "
                "or confirming whether a paper is indexed before calling verify_claim on it."
            ),
            inputSchema={"type": "object", "properties": {}},
        ),
    ]


@app.call_tool()
async def call_tool(name: str, arguments: dict[str, Any]) -> list[TextContent]:
    return await asyncio.to_thread(_handle_tool, name, arguments)


def _bounded_top_k(requested: int) -> int:
    return max(1, min(requested, cfg.mcp.max_top_k))


def _handle_tool(name: str, arguments: dict[str, Any]) -> list[TextContent]:
    try:
        if name == "reindex":
            return _text_response(reindex_job.run(status_only=arguments.get("status_only", False)))
        elif name == "search_papers":
            top_k = _bounded_top_k(arguments.get("top_k", cfg.mcp.default_top_k))
            year_min = arguments.get("year_min")
            year_max = arguments.get("year_max")
            hits = engine.search(
                query=arguments["query"],
                top_k=top_k,
                year_min=year_min,
                year_max=year_max,
            )
            response = {
                "query": arguments["query"],
                "results_count": len(hits),
                "hits": [_format_hit(h) for h in hits],
            }
            if cfg.qdrant.retrieval_mode in HYBRID_SCORE_TYPES:
                response["score_type"] = HYBRID_SCORE_TYPES[cfg.qdrant.retrieval_mode]
            if not hits and (year_min is not None or year_max is not None):
                if not engine.has_publication_years():
                    response["message"] = (
                        "No indexed paper has a recorded publication year. Omit the year filter "
                        "or reindex after adding publication years to the source metadata."
                    )
            return _text_response(response)

        elif name == "verify_claim":
            top_k = _bounded_top_k(arguments.get("top_k", cfg.mcp.verify_top_k))
            hits = engine.search(
                query=arguments["claim"],
                top_k=top_k,
                zotero_key=arguments["zotero_key"],
            )

            if not hits:
                assessment = "NOT_INDEXED"
                interpretation = (
                    "No passages found for this Zotero key. The paper may not be in the index, "
                    "or the key is wrong. Use list_papers to check."
                )
            else:
                assessment = "REVIEW_PASSAGES"
                interpretation = (
                    "Read the retrieved passages and surrounding text to judge whether the "
                    "source supports, qualifies, or contradicts the claim. Check the PDF "
                    "page before citing it."
                )

            response = {
                "claim": arguments["claim"],
                "zotero_key": arguments["zotero_key"],
                "assessment": assessment,
                "interpretation": interpretation,
                "supporting_passages": [_format_hit(h) for h in hits],
            }
            top_score = hits[0].score if hits else None
            if cfg.qdrant.retrieval_mode in HYBRID_SCORE_TYPES:
                response["top_score"] = top_score
                response["score_type"] = HYBRID_SCORE_TYPES[cfg.qdrant.retrieval_mode]
            else:
                response["top_similarity"] = top_score
            return _text_response(response)

        elif name == "get_paper_context":
            hits = engine.get_paper_neighborhood(
                zotero_key=arguments["zotero_key"],
                around_chunk_idx=arguments.get("chunk_idx"),
                around_page=arguments.get("page"),
                radius=arguments.get("radius", 2),
            )
            return _text_response({
                "zotero_key": arguments["zotero_key"],
                "chunks": [_format_hit(h) for h in hits],
            })

        elif name == "list_papers":
            papers = engine.list_papers()
            return _text_response({
                "count": len(papers),
                "papers": papers,
            })

        else:
            return _text_response({"error": f"Unknown tool: {name}"})

    except Exception as e:
        logger.exception("Tool %s failed", name)
        return _text_response({"error": str(e), "tool": name})


def _parent_watchdog(client, poll_interval: float = 2.0) -> None:
    """Exit the MCP subprocess if Claude Desktop (our parent) disappears.

    On Windows, stdio MCP servers are not always reaped when the parent is
    force-quit; the resulting orphan keeps holding the Qdrant file lock and
    blocks the next session. This watchdog guarantees a cleanup within ~4s.
    """
    parent_pid = os.getppid()
    consecutive_failures = 0
    while True:
        time.sleep(poll_interval)
        if psutil.pid_exists(parent_pid):
            consecutive_failures = 0
            continue
        consecutive_failures += 1
        if consecutive_failures >= 2:
            logger.warning("Parent process %d gone — shutting down", parent_pid)
            # _safe_close is idempotent and swallows/logs close failures, so we
            # cooperate with any concurrent atexit/signal-handler shutdown on
            # the main thread (both paths share the _closed guard) before the
            # unconditional os._exit below.
            _safe_close(client)
            os._exit(0)


async def _run():
    async with stdio_server() as (read, write):
        await app.run(read, write, app.create_initialization_options())


def main():
    global engine, reindex_job
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        stream=sys.stderr,  # MCP uses stdout for protocol — log to stderr
    )
    engine = SearchEngine(cfg)
    engine.embedder.warmup()
    reindex_job = ReindexJob(cfg, engine.store, engine.embedder)
    watchdog = threading.Thread(
        target=_parent_watchdog,
        args=(engine.store,),
        name="parent-watchdog",
        daemon=True,
    )
    watchdog.start()
    asyncio.run(_run())


if __name__ == "__main__":
    main()
