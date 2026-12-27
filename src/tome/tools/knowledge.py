"""Dynamic search_knowledge tool backed by HybridRetriever."""

from __future__ import annotations

from typing import Any

from tome.config import DEFAULT_TOOLS, KBProfile
from tome.kb.retriever import HybridRetriever
from tome.tools.registry import ToolSpec


def create_search_knowledge_tool(
    retriever: HybridRetriever,
    kb_profile: KBProfile,
    source_tracker: list[dict[str, Any]],
    *,
    tools_cfg: dict[str, Any] | None = None,
) -> ToolSpec:
    """Build search_knowledge ToolSpec with live collection enum and descriptions."""
    effective_tools = tools_cfg if tools_cfg is not None else DEFAULT_TOOLS
    tool_cfg = effective_tools.get("search_knowledge") or {}
    default_top_k = int(tool_cfg.get("default_top_k", 5))
    max_top_k = int(tool_cfg.get("max_top_k", 12))
    snippet_limit = int(kb_profile.retrieval.get("per_snippet_chars", 1000))

    col_counts = retriever.store.list_collections()
    collection_names = ["all", *sorted(col_counts.keys())]

    desc_lines = [
        f"Search the '{kb_profile.name}' knowledge base ({kb_profile.domain}) using hybrid BM25 + dense retrieval.",
        "Use this tool when initial context is insufficient, to double-check a specific option, definition, formula, or edge case.",
    ]
    if col_counts:
        desc_lines.append("Available collections:")
        for cname in sorted(col_counts.keys()):
            c_desc = kb_profile.collection_config(cname).description
            label = f"- {cname} ({col_counts[cname]} items)"
            if c_desc:
                label += f": {c_desc}"
            desc_lines.append(label)

    def _handler(query: str, top_k: int = default_top_k, collection: str = "all") -> dict[str, Any]:
        q = str(query or "").strip()
        if not q:
            return {"results": [], "error": "query must not be empty"}
        col = str(collection or "all").strip()
        if col not in collection_names:
            col = "all"
        k = max(1, min(int(top_k or default_top_k), max_top_k))

        hits = retriever.retrieve(q, top_k=k, collection=col)
        results: list[dict[str, Any]] = []
        seen_ids = {str(s.get("chunk_id", "")) for s in source_tracker}

        for hit in hits:
            src_dict = hit.to_source_dict()
            if src_dict["chunk_id"] not in seen_ids:
                source_tracker.append(src_dict)
                seen_ids.add(src_dict["chunk_id"])

            content = hit.chunk.body
            if hit.neighbors:
                nb_text = "\n".join(
                    f"[邻近 {nb.title or nb.seq}] {nb.body[: max(120, snippet_limit // 4)]}"
                    for nb in hit.neighbors[:2]
                )
                content = f"{content}\n{nb_text}"
            if len(content) > snippet_limit:
                content = content[: snippet_limit - 1] + "…"

            results.append(
                {
                    "chunk_id": hit.chunk.chunk_id,
                    "collection": hit.chunk.collection,
                    "title": hit.chunk.title,
                    "source": hit.chunk.source,
                    "score": round(float(hit.score), 6),
                    "via": hit.via,
                    "content": content,
                }
            )
        return {"query": q, "collection": col, "count": len(results), "results": results}

    return ToolSpec(
        name="search_knowledge",
        description="\n".join(desc_lines),
        parameters={
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Focused search query (concept, formula, API, clause, or option claim).",
                },
                "top_k": {
                    "type": "integer",
                    "description": f"Number of results to return (1-{max_top_k}, default {default_top_k}).",
                    "default": default_top_k,
                    "minimum": 1,
                    "maximum": max_top_k,
                },
                "collection": {
                    "type": "string",
                    "enum": collection_names,
                    "description": "Optional collection filter. Use 'all' to search across every collection.",
                    "default": "all",
                },
            },
            "required": ["query"],
        },
        handler=_handler,
    )
