"""Calm, scannable terminal UI for HerAgent deployment and evaluation runs."""

from __future__ import annotations

import os
import re
import shutil
import sys
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import TextIO

_ANSI_ESCAPE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
_SPINNER_FRAMES = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"

_RESET = "\x1b[0m"
_BOLD = "\x1b[1m"
_DIM = "\x1b[2m"
_RED = "\x1b[31m"
_GREEN = "\x1b[32m"
_YELLOW = "\x1b[33m"
_CYAN = "\x1b[36m"

_LEVEL_STYLE = {
    "ok": ("✓", _GREEN),
    "info": ("●", _CYAN),
    "warn": ("▲", _YELLOW),
    "error": ("✗", _RED),
}


def format_duration(seconds: float) -> str:
    """Format elapsed seconds into a compact human-readable duration."""
    if seconds < 10:
        return f"{seconds:.1f}s"
    total = int(seconds)
    if total < 60:
        return f"{total}s"
    minutes, rem = divmod(total, 60)
    if minutes < 60:
        return f"{minutes}m {rem:02d}s"
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h {minutes:02d}m"


def _clean_line(text: str) -> str:
    stripped = _ANSI_ESCAPE.sub("", text).replace("\r", " ").replace("\n", " ")
    return " ".join(stripped.split())


def _truncate(text: str, max_width: int) -> str:
    if max_width <= 1:
        return text[: max(0, max_width)]
    if len(text) <= max_width:
        return text
    return text[: max_width - 1].rstrip() + "…"


class _PhaseHandle:
    """Thread-safe handle for updating a live phase's single-line preview."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._detail = ""

    def update(self, line: str) -> None:
        cleaned = _clean_line(line)
        if not cleaned:
            return
        with self._lock:
            self._detail = cleaned

    def detail(self) -> str:
        with self._lock:
            return self._detail


class Console:
    """Writes structured progress and errors to stderr while keeping stdout pure."""

    def __init__(
        self,
        stream: TextIO | None = None,
        *,
        verbose: bool | None = None,
        heartbeat_seconds: float = 30.0,
        tick_seconds: float = 0.25,
        width: int | None = None,
    ) -> None:
        self._stream = stream
        self._verbose = verbose
        self._heartbeat_seconds = heartbeat_seconds
        self._tick_seconds = tick_seconds
        self._width_override = width

    @property
    def verbose(self) -> bool:
        if self._verbose is not None:
            return self._verbose
        return os.getenv("PHERAGENT_VERBOSE", "").lower() in {"1", "true", "yes"}

    @property
    def _out(self) -> TextIO:
        return self._stream if self._stream is not None else sys.stderr

    def _is_tty(self) -> bool:
        return bool(getattr(self._out, "isatty", lambda: False)()) and os.getenv("TERM") != "dumb"

    def _use_color(self) -> bool:
        return self._is_tty() and not os.getenv("NO_COLOR")

    def _use_spinner(self) -> bool:
        return self._is_tty() and os.getenv("PHERAGENT_NO_SPINNER", "").lower() not in {
            "1",
            "true",
            "yes",
        }

    def _width(self) -> int:
        if self._width_override is not None:
            return max(20, self._width_override)
        return max(20, shutil.get_terminal_size((80, 24)).columns)

    def _paint(self, text: str, code: str) -> str:
        return f"{code}{text}{_RESET}" if self._use_color() else text

    def _write(self, text: str) -> None:
        self._out.write(text)
        self._out.flush()

    def header(self, title: str, subtitle: str = "") -> None:
        width = self._width()
        clean_title = _truncate(_clean_line(title), width)
        self._write(f"\n{self._paint(clean_title, _BOLD)}\n")
        if subtitle:
            clean_sub = _truncate(_clean_line(subtitle), width)
            self._write(f"{self._paint(clean_sub, _DIM)}\n")
        self._write(f"{self._paint('─' * min(width, 72), _DIM)}\n")

    @contextmanager
    def phase(self, label: str) -> Iterator[_PhaseHandle]:
        handle = _PhaseHandle()
        clean_label = _clean_line(label)
        started = time.monotonic()
        stop = threading.Event()

        if self._use_spinner():

            def spin() -> None:
                index = 0
                while not stop.is_set():
                    elapsed = format_duration(time.monotonic() - started)
                    detail = handle.detail()
                    body = f"{clean_label} · {detail}" if detail else clean_label
                    limit = max(10, self._width() - 2)
                    suffix = f" ({elapsed})"
                    body_limit = max(4, limit - len(suffix) - 2)
                    clamped = _truncate(body, body_limit)
                    glyph = self._paint(_SPINNER_FRAMES[index % len(_SPINNER_FRAMES)], _CYAN)
                    line = f"\r{glyph} {clamped}{self._paint(suffix, _DIM)}\x1b[K"
                    self._write(line)
                    index += 1
                    stop.wait(self._tick_seconds)

            worker = threading.Thread(target=spin, daemon=True)
            worker.start()
            try:
                yield handle
            finally:
                stop.set()
                worker.join(timeout=1.0)
                self._write("\r\x1b[K")
            return

        def heartbeat() -> None:
            while not stop.wait(self._heartbeat_seconds):
                elapsed = format_duration(time.monotonic() - started)
                detail = handle.detail()
                body = f"{clean_label} · {detail}" if detail else clean_label
                limit = max(10, self._width() - 2)
                suffix = f" ({elapsed})"
                clamped = _truncate(body, max(4, limit - len(suffix) - 6))
                self._write(f"  ... {clamped}{suffix}\n")

        worker = threading.Thread(target=heartbeat, daemon=True)
        worker.start()
        try:
            yield handle
        finally:
            stop.set()
            worker.join(timeout=1.0)

    def step(
        self,
        cycle: int,
        max_cycles: int,
        kind: str,
        summary: str,
        *,
        ok: bool = True,
        warn: bool = False,
        info: bool = False,
        substep: bool = False,
        duration: float | None = None,
        meta: str | None = None,
        detail: str | None = None,
        log_path: str | Path | None = None,
    ) -> None:
        level = "info" if info else ("ok" if ok else ("warn" if warn else "error"))
        glyph, color = _LEVEL_STYLE[level]
        digits = max(2, len(str(max_cycles)))
        counter = f"[{cycle:>{digits}}/{max_cycles}]"
        tag = f"{kind:<6}"
        duration_text = format_duration(duration) if duration is not None else None
        notes = [part for part in (meta, duration_text) if part]
        suffix = f" ({' · '.join(notes)})" if notes else ""
        if substep:
            prefix = f"{' ' * (len(counter) + 1)}{self._paint(glyph, color)} "
            prefix_len = len(counter) + 3
        else:
            prefix = (
                f"{self._paint(counter, _DIM)} "
                f"{self._paint(glyph, color)} "
                f"{self._paint(tag, _BOLD)}  "
            )
            prefix_len = len(counter) + len(tag) + 5
        summary_limit = max(12, self._width() - prefix_len - len(suffix) - 1)
        clean_summary = _truncate(_clean_line(summary), summary_limit)
        self._write(f"{prefix}{clean_summary}{self._paint(suffix, _DIM)}\n")
        if not ok and not info:
            indent = " " * (len(counter) + 3)
            line_limit = max(20, self._width() - len(indent) - 1)
            if detail:
                lines = [_clean_line(item) for item in detail.splitlines()]
                non_empty = [item for item in lines if item][-6:]
                for item in non_empty:
                    self._write(f"{indent}{self._paint(_truncate(item, line_limit), _DIM)}\n")
            if log_path:
                self._write(
                    f"{indent}{self._paint(_truncate(f'log: {log_path}', line_limit), _DIM)}\n"
                )

    def notice(self, level: str, message: str, *, hint: str | None = None) -> None:
        glyph, color = _LEVEL_STYLE.get(level, _LEVEL_STYLE["info"])
        clean_msg = _clean_line(message)
        self._write(f"{self._paint(glyph, color)} {clean_msg}\n")
        if hint:
            self._write(f"  {self._paint(f'Next: {_clean_line(hint)}', _DIM)}\n")

    def summary(self, status: str, fields: dict[str, str]) -> None:
        upper = status.upper()
        if upper in {"SUCCESS", "PASS", "VERIFIED PASS"}:
            level = "ok"
        elif upper in {"PARTIAL_SUCCESS", "WAITING_FOR_INPUT", "BUDGET_EXHAUSTED"}:
            level = "warn"
        else:
            level = "error"
        glyph, color = _LEVEL_STYLE[level]
        details = " · ".join(f"{key}: {value}" for key, value in fields.items() if value)
        tail = f"  {self._paint(details, _DIM)}" if details else ""
        self._write(f"{self._paint(glyph, color)} {self._paint(status, _BOLD)}{tail}\n")


console = Console()
