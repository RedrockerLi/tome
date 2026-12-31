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
    seen_chunk_ids: set[str] | None = None,
) -> ToolSpec:
    """Build search_knowledge ToolSpec with live collection enum and descriptions."""
    effective_tools = tools_cfg if tools_cfg is not None else kb_profile.tools
    tool_cfg = effective_tools.get("search_knowledge") or {}
    default_top_k = int(tool_cfg.get("default_top_k", 5))
    max_top_k = int(tool_cfg.get("max_top_k", 12))
    snippet_limit = int(kb_profile.retrieval.get("per_snippet_chars", 1000))
    default_max_output_chars = int(DEFAULT_TOOLS["search_knowledge"]["max_output_chars"])
    raw_max_output_chars = tool_cfg.get("max_output_chars")
    if raw_max_output_chars is None:
        raw_max_output_chars = tool_cfg.get("tool_char_budget")
    if raw_max_output_chars is None:
        raw_max_output_chars = kb_profile.retrieval.get("tool_char_budget")
    if raw_max_output_chars is None:
        raw_max_output_chars = default_max_output_chars
    tool_char_budget = max(200, int(raw_max_output_chars))

    delivered_ids: set[str] = seen_chunk_ids if seen_chunk_ids is not None else set()
    for src in source_tracker:
        cid = str(src.get("chunk_id", ""))
        if cid:
            delivered_ids.add(cid)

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
        cand_k = min(max_top_k * 2, max(k * 2, k + 4))

        hits = retriever.retrieve(q, top_k=cand_k, collection=col)
        results: list[dict[str, Any]] = []
        seen_tracker_ids = {str(s.get("chunk_id", "")) for s in source_tracker}
        skipped_duplicates = 0
        skipped_titles: list[str] = []
        truncated_by_budget = False
        remaining_budget = tool_char_budget

        for hit in hits:
            if len(results) >= k:
                break
            cid = hit.chunk.chunk_id
            if cid in delivered_ids:
                skipped_duplicates += 1
                title = hit.chunk.title
                if title and len(skipped_titles) < 5 and title not in skipped_titles:
                    skipped_titles.append(title)
                continue

            content = hit.chunk.body
            if hit.neighbors:
                nb_text = "\n".join(
                    f"[邻近 {nb.title or nb.seq}] {nb.body[: max(120, snippet_limit // 4)]}"
                    for nb in hit.neighbors[:2]
                )
                content = f"{content}\n{nb_text}"
            if len(content) > snippet_limit:
                content = content[: snippet_limit - 1] + "…"

            if len(content) > remaining_budget:
                if results:
                    truncated_by_budget = True
                    break
                content = content[: max(200, remaining_budget) - 1] + "…"
                truncated_by_budget = True

            delivered_ids.add(cid)
            src_dict = hit.to_source_dict()
            if cid not in seen_tracker_ids:
                source_tracker.append(src_dict)
                seen_tracker_ids.add(cid)

            results.append(
                {
                    "chunk_id": cid,
                    "collection": hit.chunk.collection,
                    "title": hit.chunk.title,
                    "source": hit.chunk.source,
                    "score": round(float(hit.score), 6),
                    "via": hit.via,
                    "content": content,
                }
            )
            remaining_budget -= len(content)

        payload: dict[str, Any] = {
            "query": q,
            "collection": col,
            "count": len(results),
            "results": results,
        }
        if skipped_duplicates > 0:
            payload["skipped_duplicates"] = skipped_duplicates
            if skipped_titles:
                payload["skipped_titles"] = skipped_titles
            payload["note"] = (
                f"Skipped {skipped_duplicates} duplicate chunk(s) already provided earlier "
                "in this conversation; avoid repeating similar queries if you already have enough evidence."
            )
        if truncated_by_budget:
            payload["truncated_by_budget"] = True
        return payload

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
