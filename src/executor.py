"""Restricted AST-validated Python/Pandas/Plotly code executor for InsightIQ."""

from __future__ import annotations

import ast
import contextlib
import ctypes
import io
import re
import threading
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

BLOCKED_NAMES = frozenset(
    {
        "open",
        "exec",
        "eval",
        "compile",
        "__import__",
        "input",
        "breakpoint",
        "globals",
        "locals",
        "vars",
        "dir",
        "getattr",
        "setattr",
        "delattr",
        "memoryview",
        "exit",
        "quit",
        "help",
        "os",
        "sys",
        "subprocess",
        "shutil",
        "pathlib",
        "socket",
        "urllib",
        "requests",
        "http",
        "builtins",
        "__builtins__",
    }
)

SAFE_BUILTINS: dict[str, Any] = {
    "abs": abs,
    "all": all,
    "any": any,
    "bool": bool,
    "dict": dict,
    "enumerate": enumerate,
    "filter": filter,
    "float": float,
    "int": int,
    "isinstance": isinstance,
    "len": len,
    "list": list,
    "map": map,
    "max": max,
    "min": min,
    "print": print,
    "range": range,
    "reversed": reversed,
    "round": round,
    "set": set,
    "slice": slice,
    "sorted": sorted,
    "str": str,
    "sum": sum,
    "tuple": tuple,
    "zip": zip,
    "True": True,
    "False": False,
    "None": None,
}


class SecurityViolationError(ValueError):
    """Raised when generated code violates sandbox AST restrictions."""


@dataclass
class ExecutionResult:
    """Outcome of running generated analysis code inside the restricted sandbox."""

    success: bool
    code: str
    result: Any = None
    fig: go.Figure | None = None
    stdout: str = ""
    error: str | None = None


def clean_generated_code(raw_code: str) -> str:
    """Strip markdown code fences and surrounding whitespace from LLM code output."""
    text = raw_code.strip()
    fence_match = re.search(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if fence_match:
        return fence_match.group(1).strip()
    if text.startswith("```") and text.endswith("```"):
        return text.strip("`").strip()
    return text


def validate_code_ast(code: str) -> ast.Module:
    """Parse code and reject unsafe imports, dunder attribute access, or blocked calls."""
    if not code.strip():
        raise SecurityViolationError("Generated code is empty.")

    try:
        tree = ast.parse(code, mode="exec")
    except SyntaxError as exc:
        raise SyntaxError(f"Syntax error at line {exc.lineno}: {exc.msg}") from exc

    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            raise SecurityViolationError("Import statements are not allowed in sandboxed code.")

        if isinstance(node, (ast.Global, ast.Nonlocal)):
            raise SecurityViolationError("global/nonlocal statements are not allowed.")

        if isinstance(node, ast.Name) and node.id in BLOCKED_NAMES:
            raise SecurityViolationError(f"Usage of '{node.id}' is blocked in the sandbox.")

        if isinstance(node, ast.Attribute) and node.attr.startswith("_"):
            raise SecurityViolationError(
                f"Access to private/dunder attribute '{node.attr}' is blocked."
            )

    return tree


def _interrupt_thread(thread: threading.Thread) -> None:
    """Best-effort async TimeoutError injection to stop a runaway Python worker thread."""
    if thread.ident is None:
        return
    try:
        ctypes.pythonapi.PyThreadState_SetAsyncExc(
            ctypes.c_ulong(thread.ident),
            ctypes.py_object(TimeoutError),
        )
    except Exception:
        pass


def execute_analysis_code(
    raw_code: str,
    df: pd.DataFrame,
    timeout_seconds: float = 10.0,
) -> ExecutionResult:
    """Validate and execute generated pandas/plotly code in a restricted namespace with timeout."""
    code = clean_generated_code(raw_code)
    try:
        tree = validate_code_ast(code)
    except Exception as exc:
        return ExecutionResult(success=False, code=code, error=f"{type(exc).__name__}: {exc}")

    namespace: dict[str, Any] = {
        "__builtins__": SAFE_BUILTINS,
        "pd": pd,
        "np": np,
        "px": px,
        "go": go,
        "df": df.copy(),
    }

    stdout_buffer = io.StringIO()
    exec_error: list[str] = []

    try:
        compiled = compile(tree, filename="<insightiq_sandbox>", mode="exec")
    except Exception as exc:
        return ExecutionResult(
            success=False,
            code=code,
            stdout="",
            error=f"{type(exc).__name__}: {exc}",
        )

    def _run() -> None:
        try:
            with contextlib.redirect_stdout(stdout_buffer):
                exec(compiled, namespace, namespace)  # noqa: S102
        except Exception as exc:
            exec_error.append(f"{type(exc).__name__}: {exc}")

    worker = threading.Thread(target=_run, daemon=True)
    worker.start()
    worker.join(timeout=timeout_seconds)

    if worker.is_alive():
        _interrupt_thread(worker)
        worker.join(timeout=0.5)
        return ExecutionResult(
            success=False,
            code=code,
            stdout=stdout_buffer.getvalue(),
            error=(
                f"Execution timed out after {timeout_seconds:g} seconds. "
                "Please avoid infinite loops or overly expensive operations."
            ),
        )

    if exec_error:
        return ExecutionResult(
            success=False,
            code=code,
            stdout=stdout_buffer.getvalue(),
            error=exec_error[0],
        )

    result = namespace.get("result")
    fig = namespace.get("fig")
    if fig is not None and not isinstance(fig, go.Figure):
        fig = None

    if result is None and fig is None:
        return ExecutionResult(
            success=False,
            code=code,
            stdout=stdout_buffer.getvalue(),
            error="Code executed but did not assign `result` (or `fig`).",
        )

    return ExecutionResult(
        success=True,
        code=code,
        result=result,
        fig=fig,
        stdout=stdout_buffer.getvalue(),
    )
