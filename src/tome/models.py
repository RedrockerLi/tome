"""Core strongly-typed data models shared across the harness."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class DocumentChunk:
    chunk_id: str
    content_hash: str
    collection: str
    doc_id: str
    seq: int
    title: str
    body: str
    source: str
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def embed_text(self) -> str:
        text = f"{self.title}\n{self.body}".strip() if self.title else self.body.strip()
        return text[:1200]

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "collection": self.collection,
            "doc_id": self.doc_id,
            "seq": self.seq,
            "title": self.title,
            "source": self.source,
        }


@dataclass
class RetrievalHit:
    chunk: DocumentChunk
    score: float
    via: str = "hybrid"
    neighbors: list[DocumentChunk] = field(default_factory=list)

    def to_source_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk.chunk_id,
            "collection": self.chunk.collection,
            "title": self.chunk.title,
            "source": self.chunk.source,
            "score": round(float(self.score), 6),
            "via": self.via,
        }


@dataclass
class ToolCall:
    id: str
    name: str
    arguments_json: str

    def to_openai_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "type": "function",
            "function": {
                "name": self.name,
                "arguments": self.arguments_json,
            },
        }


@dataclass
class ChatUsage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0

    def add(self, other: ChatUsage) -> None:
        self.prompt_tokens += int(other.prompt_tokens or 0)
        self.completion_tokens += int(other.completion_tokens or 0)
        self.total_tokens += int(other.total_tokens or 0)

    def to_dict(self) -> dict[str, int]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
        }


@dataclass
class ChatResponse:
    content: str = ""
    reasoning: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    finish_reason: str = "stop"
    usage: ChatUsage = field(default_factory=ChatUsage)
    truncated_by_deadline: bool = False


@dataclass
class ParsedOption:
    letter: str
    text: str


@dataclass
class ParsedQuestion:
    raw_text: str
    stem: str
    options: list[ParsedOption] = field(default_factory=list)
    is_choice: bool = False
    select_false: bool = False

    @property
    def labels(self) -> str:
        return "".join(opt.letter for opt in self.options)


@dataclass
class ToolTraceEntry:
    round_index: int
    tool_call_id: str
    name: str
    arguments_json: str
    result_preview: str
    ok: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "round": self.round_index,
            "tool_call_id": self.tool_call_id,
            "name": self.name,
            "arguments": self.arguments_json,
            "result_preview": self.result_preview,
            "ok": self.ok,
        }


@dataclass
class SolveResult:
    status: str
    answer: str
    pick: str = ""
    reasoning: str = ""
    warning: str = ""
    prefetch_sources: list[dict[str, Any]] = field(default_factory=list)
    tool_sources: list[dict[str, Any]] = field(default_factory=list)
    tool_calls: list[ToolTraceEntry] = field(default_factory=list)
    tool_rounds: int = 0
    usage: ChatUsage = field(default_factory=ChatUsage)
    elapsed_sec: float = 0.0
    error: str = ""
    wrapup_reason: str = ""
    python_calc_exposed: bool = False
    wrap_up_triggered: bool = False
    retrieval_attempted: bool = False
    retrieval_hit_count: int = 0
    retrieval_top_score: float | None = None
    answer_extraction_method: str = ""
    tool_error_count: int = 0
    tool_retry_count: int = 0
    raw_trailing_json: dict[str, Any] | None = None

    def all_sources(self) -> list[dict[str, Any]]:
        seen: set[str] = set()
        out: list[dict[str, Any]] = []
        for item in (*self.prefetch_sources, *self.tool_sources):
            cid = str(item.get("chunk_id", ""))
            if cid and cid in seen:
                continue
            if cid:
                seen.add(cid)
            out.append(item)
        return out

    def diagnostics_dict(self) -> dict[str, Any]:
        return {
            "wrap_up_triggered": self.wrap_up_triggered,
            "wrapup_reason": self.wrapup_reason,
            "retrieval_attempted": self.retrieval_attempted,
            "retrieval_hit_count": self.retrieval_hit_count,
            "retrieval_top_score": self.retrieval_top_score,
            "answer_extraction_method": self.answer_extraction_method,
            "tool_error_count": self.tool_error_count,
            "tool_retry_count": self.tool_retry_count,
            "tool_rounds": self.tool_rounds,
            "warning": self.warning,
            "raw_trailing_json": dict(self.raw_trailing_json) if self.raw_trailing_json is not None else None,
        }


@dataclass
class BenchmarkItem:
    id: str
    question: str
    answer: str
    options: list[str] = field(default_factory=list)
    suite: str = "default"
    kind: str = "choice"
    points: float = 1.0
    tags: list[str] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)
