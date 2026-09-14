"""Tool interface shared by every tool the agent can call.

A tool declares a name, a one paragraph description and a JSON schema for its arguments, which is
exactly what gets shown to the language model. ``run`` validates arguments against that schema
before doing any work, so a malformed call from the model becomes a structured error the agent can
recover from instead of an exception.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any, Callable

import jsonschema


@dataclass
class ToolResult:
    tool: str
    ok: bool
    data: dict[str, Any] = field(default_factory=dict)
    error: str | None = None
    seconds: float = 0.0
    cached: bool = False

    def for_model(self) -> str:
        """The observation text the model sees."""
        if self.ok:
            return json.dumps(self.data)
        return json.dumps({"error": self.error})


class Tool:
    name: str = ""
    description: str = ""
    parameters: dict[str, Any] = {"type": "object", "properties": {}, "required": []}

    def schema(self) -> dict[str, Any]:
        """OpenAI style function schema, the format chat templates accept for ``tools=``."""
        return {"type": "function", "function": {"name": self.name, "description": self.description,
                                                 "parameters": self.parameters}}

    def _run(self, **kwargs) -> dict[str, Any]:  # pragma: no cover - implemented by subclasses
        raise NotImplementedError

    def run(self, args: dict[str, Any]) -> ToolResult:
        t0 = time.perf_counter()
        try:
            jsonschema.validate(args, self.parameters)
        except jsonschema.ValidationError as exc:
            return ToolResult(self.name, False, error=f"invalid arguments: {exc.message}",
                              seconds=time.perf_counter() - t0)
        try:
            data = self._run(**args)
        except ToolError as exc:
            return ToolResult(self.name, False, error=str(exc), seconds=time.perf_counter() - t0)
        return ToolResult(self.name, True, data=data, seconds=time.perf_counter() - t0)


class ToolError(Exception):
    """An expected failure the model should see, such as an unknown case id."""


class CachedTool(Tool):
    """Memoises a deterministic tool by its arguments.

    Segmentation of a CT volume takes seconds; the evaluation asks about the same cases many times.
    Results are identical for identical arguments, so caching changes latency, never answers.
    Cached calls are flagged so latency can be reported with and without them.
    """

    def __init__(self, inner: Tool):
        self.inner = inner
        self.name, self.description, self.parameters = inner.name, inner.description, inner.parameters
        self._cache: dict[str, ToolResult] = {}

    def run(self, args: dict[str, Any]) -> ToolResult:
        key = json.dumps(args, sort_keys=True)
        if key in self._cache:
            hit = self._cache[key]
            return ToolResult(hit.tool, hit.ok, dict(hit.data), hit.error, 0.0, cached=True)
        res = self.inner.run(args)
        if res.ok:
            self._cache[key] = res
        return res


class ReplayTool(Tool):
    """Answers from saved outputs of a real tool and only builds the real tool on a miss.

    The evaluation warms this store once with the imaging models, so a language model can then be
    evaluated without sharing the GPU with a 3D segmentation network. Errors are never stored:
    validation and unknown ids are checked live every time.
    """

    def __init__(self, name: str, description: str, parameters: dict[str, Any], store: dict[str, dict],
                 factory: Callable[[], Tool] | None = None):
        self.name, self.description, self.parameters = name, description, parameters
        self.store, self.factory, self._inner = store, factory, None
        self.misses = 0

    def run(self, args: dict[str, Any]) -> ToolResult:
        t0 = time.perf_counter()
        try:
            jsonschema.validate(args, self.parameters)
        except jsonschema.ValidationError as exc:
            return ToolResult(self.name, False, error=f"invalid arguments: {exc.message}", seconds=time.perf_counter() - t0)
        key = json.dumps(args, sort_keys=True)
        if key in self.store:
            return ToolResult(self.name, True, dict(self.store[key]), None, 0.0, cached=True)
        if self.factory is None:
            return ToolResult(self.name, False, error="tool unavailable", seconds=time.perf_counter() - t0)
        if self._inner is None:
            self._inner = self.factory()
        self.misses += 1
        res = self._inner.run(args)
        if res.ok:
            self.store[key] = res.data
        return res


class ToolRegistry:
    def __init__(self, tools: list[Tool] | None = None):
        self._tools: dict[str, Tool] = {}
        for t in tools or []:
            self.register(t)

    def register(self, tool: Tool) -> None:
        if tool.name in self._tools:
            raise ValueError(f"duplicate tool {tool.name}")
        self._tools[tool.name] = tool

    def names(self) -> list[str]:
        return list(self._tools)

    def schemas(self) -> list[dict[str, Any]]:
        return [t.schema() for t in self._tools.values()]

    def run(self, name: str, args: dict[str, Any]) -> ToolResult:
        tool = self._tools.get(name)
        if tool is None:
            return ToolResult(name, False, error=f"unknown tool {name!r}; available: {', '.join(self._tools)}")
        if not isinstance(args, dict):
            return ToolResult(name, False, error="arguments must be a JSON object")
        return tool.run(args)


def make_tool(name: str, description: str, parameters: dict[str, Any], fn: Callable[..., dict[str, Any]]) -> Tool:
    """Small helper for tests and simple tools."""
    t = Tool()
    t.name, t.description, t.parameters = name, description, parameters
    t._run = fn  # type: ignore[method-assign]
    return t
