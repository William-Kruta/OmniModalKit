"""Explicit tool registration and execution helpers."""

from __future__ import annotations

import importlib.util
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from omnimodalkit.text.types import ToolCall


class ToolError(RuntimeError):
    """Raised when a registered tool cannot be loaded or executed."""


@dataclass(slots=True)
class RegisteredTool:
    """A callable plus its OpenAI-compatible tool schema."""

    name: str
    description: str
    parameters: dict[str, Any]
    function: Callable[..., Any]

    def schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


class ToolRegistry:
    """Registry for explicitly approved tool callables."""

    def __init__(self) -> None:
        self._tools: dict[str, RegisteredTool] = {}

    def register(
        self,
        *,
        name: str,
        description: str,
        parameters: dict[str, Any],
        function: Callable[..., Any],
    ) -> RegisteredTool:
        if not callable(function):
            raise ToolError(f"Tool function is not callable: {name}")

        tool = RegisteredTool(
            name=name,
            description=description,
            parameters=parameters,
            function=function,
        )
        self._tools[name] = tool
        return tool

    def register_from_path(
        self,
        *,
        path: str | Path,
        function_name: str,
        description: str,
        parameters: dict[str, Any],
        name: str | None = None,
    ) -> RegisteredTool:
        function = load_function_from_path(path, function_name)
        return self.register(
            name=name or function_name,
            description=description,
            parameters=parameters,
            function=function,
        )

    def schemas(self) -> list[dict[str, Any]]:
        return [tool.schema() for tool in self._tools.values()]

    def run(self, tool_call: ToolCall | dict[str, Any]) -> Any:
        parsed_call = _coerce_tool_call(tool_call)
        tool = self._tools.get(parsed_call.name)
        if tool is None:
            raise ToolError(f"Unknown tool: {parsed_call.name}")

        try:
            arguments = json.loads(parsed_call.arguments or "{}")
        except json.JSONDecodeError as exc:
            raise ToolError(
                f"Tool call arguments are not valid JSON: {parsed_call.arguments}"
            ) from exc
        if not isinstance(arguments, dict):
            raise ToolError("Tool call arguments must decode to an object.")

        return tool.function(**arguments)

    def tool_result_message(
        self,
        tool_call: ToolCall | dict[str, Any],
        result: Any,
    ) -> dict[str, str]:
        parsed_call = _coerce_tool_call(tool_call)
        content = result if isinstance(result, str) else json.dumps(result)
        return {
            "role": "tool",
            "tool_call_id": parsed_call.id,
            "content": content,
        }


def load_function_from_path(path: str | Path, function_name: str) -> Callable[..., Any]:
    tool_path = Path(path)
    if not tool_path.exists():
        raise ToolError(f"Tool file does not exist: {tool_path}")
    if not tool_path.is_file():
        raise ToolError(f"Tool path is not a file: {tool_path}")

    module_name = f"_omnimodalkit_tool_{tool_path.stem}_{abs(hash(tool_path))}"
    spec = importlib.util.spec_from_file_location(module_name, tool_path)
    if spec is None or spec.loader is None:
        raise ToolError(f"Could not load tool file: {tool_path}")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    function = getattr(module, function_name, None)
    if not callable(function):
        raise ToolError(f"Tool function is not callable: {function_name}")
    return function


def _coerce_tool_call(tool_call: ToolCall | dict[str, Any]) -> ToolCall:
    if isinstance(tool_call, ToolCall):
        return tool_call
    return ToolCall.from_openai_payload(tool_call)
