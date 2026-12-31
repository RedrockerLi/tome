"""Extensible tool registry for OpenAI function/tool calling."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Callable


@dataclass
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any]
    handler: Callable[..., Any]
    prompt_hint: str = ""

    def to_openai_dict(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


class ToolRegistry:
    """Registers tools, exports OpenAI schemas, and executes calls safely."""

    def __init__(self) -> None:
        self._tools: dict[str, ToolSpec] = {}

    def register(self, spec: ToolSpec) -> None:
        self._tools[spec.name] = spec

    def names(self) -> list[str]:
        return list(self._tools.keys())

    def openai_tools(self) -> list[dict[str, Any]]:
        return [spec.to_openai_dict() for spec in self._tools.values()]

    def prompt_hints(self) -> list[str]:
        return [spec.prompt_hint.strip() for spec in self._tools.values() if spec.prompt_hint.strip()]

    def execute(self, name: str, arguments_json: str) -> tuple[str, bool]:
        """Execute a registered tool and return (json_string_result, ok_flag)."""
        spec = self._tools.get(name)
        if spec is None:
            return json.dumps({"error": f"Unknown tool: {name}"}, ensure_ascii=False), False

        try:
            args = json.loads(arguments_json) if arguments_json and arguments_json.strip() else {}
            if not isinstance(args, dict):
                return json.dumps({"error": "Tool arguments must be a JSON object."}, ensure_ascii=False), False
        except json.JSONDecodeError as exc:
            return json.dumps({"error": f"Invalid JSON arguments: {exc}"}, ensure_ascii=False), False

        try:
            result = spec.handler(**args)
            return json.dumps(result, ensure_ascii=False), True
        except TypeError as exc:
            return json.dumps({"error": f"Invalid arguments for '{name}': {exc}"}, ensure_ascii=False), False
        except Exception as exc:
            return json.dumps({"error": f"Tool '{name}' failed: {type(exc).__name__}: {exc}"}, ensure_ascii=False), False
