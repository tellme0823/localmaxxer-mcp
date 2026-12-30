"""Async IPC client for LocalMaxxer's native lmx-engine binary."""

from __future__ import annotations

import asyncio
import collections
import contextlib
import csv
import io
import json
import logging
import os
import struct
import subprocess
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

MAX_FRAME = 16 * 1024 * 1024

VARIANT_DIR_TO_ID: dict[str, str] = {
    "unsloth-UD-Q5_K_M": "ud_q5_k_m",
    "ggml-org-Q4_K_M": "q4_k_m",
    "unsloth-UD-IQ2_XXS": "ud_iq2_xxs",
    "ggml-org-Q8_0": "q8_0",
    "LiquidAI-Q4_K_M": "LiquidAI-Q4_K_M",
    "unsloth-UD-IQ1_S": "ud_iq1_s",
}

_HEADER_STRUCT = struct.Struct("<I")


def encode_frame(msg: dict[str, Any]) -> bytes:
    """Encode a JSON message with a 4-byte little-endian length prefix."""
    body = json.dumps(msg, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    if len(body) > MAX_FRAME:
        raise ValueError(f"IPC frame exceeds MAX_FRAME ({len(body)} > {MAX_FRAME})")
    return _HEADER_STRUCT.pack(len(body)) + body


async def read_frame(reader: asyncio.StreamReader) -> dict[str, Any] | None:
    """Read one length-prefixed JSON frame. Returns None on clean EOF."""
    try:
        header = await reader.readexactly(_HEADER_STRUCT.size)
    except asyncio.IncompleteReadError as exc:
        if not exc.partial:
            return None
        raise RuntimeError(
            f"Truncated IPC frame header from lmx-engine ({len(exc.partial)} bytes)"
        ) from exc

    (length,) = _HEADER_STRUCT.unpack(header)
    if length > MAX_FRAME:
        raise ValueError(f"lmx-engine sent oversized frame ({length} > {MAX_FRAME})")

    try:
        body = await reader.readexactly(length)
    except asyncio.IncompleteReadError as exc:
        raise RuntimeError(
            f"Truncated IPC frame body from lmx-engine "
            f"({len(exc.partial)} / {length} bytes)"
        ) from exc

    data = json.loads(body.decode("utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object from lmx-engine, got {type(data).__name__}")
    return data


def resolve_engine_path() -> Path:
    """Locate lmx-engine executable using env override or default install path."""
    override = os.environ.get("LMX_ENGINE", "").strip()
    if override:
        return Path(override).expanduser()
    local_app_data = os.environ.get("LOCALAPPDATA", "")
    if local_app_data:
        return Path(local_app_data) / "Programs" / "LocalMaxxer" / "resources" / "engine" / "lmx-engine.exe"
    return Path("lmx-engine.exe")


def resolve_models_dir() -> Path:
    """Locate LocalMaxxer models directory via env, settings.json, or default."""
    override = os.environ.get("LMX_MODELS", "").strip()
    if override:
        return Path(override).expanduser()

    app_data = os.environ.get("APPDATA", "")
    if app_data:
        settings_path = Path(app_data) / "LocalMaxxer" / "settings.json"
        if settings_path.is_file():
            try:
                settings = json.loads(settings_path.read_text(encoding="utf-8"))
                models_dir = settings.get("modelsDir")
                if isinstance(models_dir, str) and models_dir.strip():
                    return Path(models_dir).expanduser()
            except (OSError, json.JSONDecodeError) as exc:
                logger.debug("Could not read LocalMaxxer settings.json: %s", exc)

    local_app_data = os.environ.get("LOCALAPPDATA", "")
    if local_app_data:
        return Path(local_app_data) / "LocalMaxxer" / "models"
    return Path("models")


def discover_local_models(models_dir: Path) -> dict[str, dict[str, Any]]:
    """Scan `<models_dir>/<model_id>/<variant_dir>/manifest.json`."""
    discovered: dict[str, dict[str, Any]] = {}
    if not models_dir.is_dir():
        return discovered

    for model_entry in sorted(models_dir.iterdir()):
        if not model_entry.is_dir():
            continue
        variants: list[dict[str, Any]] = []
        has_turbo = False

        for variant_entry in sorted(model_entry.iterdir()):
            if not variant_entry.is_dir():
                continue
            manifest_path = variant_entry / "manifest.json"
            if not manifest_path.is_file():
                continue

            if variant_entry.name == "turbo":
                has_turbo = True
                continue

            variant_id = VARIANT_DIR_TO_ID.get(variant_entry.name, variant_entry.name)
            total_bytes = 0
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
                files = manifest.get("files")
                if isinstance(files, list):
                    total_bytes = sum(
                        int(f.get("bytes", 0)) for f in files if isinstance(f, dict)
                    )
            except (OSError, json.JSONDecodeError, ValueError):
                pass

            variants.append(
                {
                    "id": variant_id,
                    "dir": variant_entry.name,
                    "path": str(variant_entry),
                    "bytes": total_bytes,
                }
            )

        if variants or has_turbo:
            discovered[model_entry.name] = {
                "variants": variants,
                "default_variant": variants[0]["id"] if variants else None,
                "has_turbo": has_turbo,
            }

    return discovered


def _parse_tasklist_mem_mb(raw_mem: str) -> float | None:
    digits = "".join(ch for ch in raw_mem if ch.isdigit())
    if not digits:
        return None
    # Windows tasklist reports working set in KB.
    return round(int(digits) / 1024.0, 1)


def check_gui_engine_conflict(own_pid: int | None = None) -> dict[str, Any]:
    """Best-effort check for another lmx-engine.exe using >500 MB RAM (likely loaded model)."""
    if os.name != "nt":
        return {"conflict": False, "others": []}

    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        proc = subprocess.run(
            ["tasklist", "/FI", "IMAGENAME eq lmx-engine.exe", "/FO", "CSV", "/NH"],
            capture_output=True,
            text=True,
            timeout=5,
            creationflags=creationflags,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return {"conflict": False, "others": []}

    others: list[dict[str, Any]] = []
    for row in csv.reader(io.StringIO(proc.stdout)):
        if len(row) < 5:
            continue
        image_name = row[0].strip().lower()
        if image_name != "lmx-engine.exe":
            continue
        try:
            pid = int(row[1].strip())
        except ValueError:
            continue
        if own_pid is not None and pid == own_pid:
            continue
        mem_mb = _parse_tasklist_mem_mb(row[4])
        if mem_mb is not None and mem_mb > 500.0:
            others.append({"pid": pid, "ram_mb": mem_mb})

    warning = None
    if others:
        desc = ", ".join(f"PID {o['pid']} ({o['ram_mb']} MB)" for o in others)
        warning = (
            f"Another lmx-engine.exe instance is using significant RAM ({desc}). "
            "It may hold a model in VRAM; avoid running heavy models in both "
            "the LocalMaxxer GUI and MCP simultaneously on an 8 GB GPU."
        )
    return {"conflict": bool(others), "others": others, "warning": warning}


class TokenAccumulator:
    """Accumulates lmx-engine `tokens` frames matching UI chat.js semantics."""

    def __init__(self) -> None:
        self.text_parts: list[str] = []
        self.reasoning_parts: list[str] = []

    def feed(self, msg: dict[str, Any]) -> None:
        chunk = msg.get("text")
        piece = chunk if isinstance(chunk, str) else ""
        if msg.get("redo"):
            self.text_parts = [piece] if piece else []
        elif msg.get("think"):
            if piece:
                self.reasoning_parts.append(piece)
        else:
            if piece:
                self.text_parts.append(piece)

    @property
    def text(self) -> str:
        return "".join(self.text_parts)

    @property
    def reasoning(self) -> str:
        return "".join(self.reasoning_parts)


@dataclass
class EngineConfig:
    """Configuration for spawning and managing lmx-engine."""

    engine_path: Path = field(default_factory=resolve_engine_path)
    models_dir: Path = field(default_factory=resolve_models_dir)
    idle_unload_secs: int = field(
        default_factory=lambda: int(os.environ.get("LMX_IDLE_UNLOAD_SECS", "300"))
    )
    all_cores: bool = field(
        default_factory=lambda: os.environ.get("LMX_NOPIPE", "") != "1"
    )
    debug: bool = field(
        default_factory=lambda: os.environ.get("LMX_DEBUG", "") in {"1", "true", "yes"}
    )


@dataclass
class GenerationResult:
    """Completed output from an lmx-engine generate call."""

    text: str
    reasoning: str
    model: str
    variant: str | None
    stats: dict[str, Any]
    elapsed_s: float
    cancelled: bool = False


class LocalMaxxerEngine:
    """Single-process async IPC client for `lmx-engine serve`."""

    def __init__(self, config: EngineConfig | None = None) -> None:
        self.config = config or EngineConfig()
        self._proc: asyncio.subprocess.Process | None = None
        self._stdout_task: asyncio.Task[None] | None = None
        self._stderr_task: asyncio.Task[None] | None = None
        self._op_lock = asyncio.Lock()
        self._subscribers: list[asyncio.Queue[dict[str, Any] | None]] = []
        self._stderr_logs: collections.deque[str] = collections.deque(maxlen=80)

        self.engine_info: dict[str, Any] = {}
        self.downloaded: list[str] = []
        self.model_state: dict[str, Any] = {"loaded": False, "model": None}
        self.last_memory: dict[str, Any] | None = None

    @property
    def running(self) -> bool:
        return self._proc is not None and self._proc.returncode is None

    @property
    def pid(self) -> int | None:
        return self._proc.pid if self._proc is not None else None

    @contextlib.contextmanager
    def _subscribe(self):
        queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
        self._subscribers.append(queue)
        try:
            yield queue
        finally:
            with contextlib.suppress(ValueError):
                self._subscribers.remove(queue)

    def _broadcast(self, msg: dict[str, Any] | None) -> None:
        for queue in list(self._subscribers):
            queue.put_nowait(msg)

    async def _send_raw(self, msg: dict[str, Any]) -> None:
        if self._proc is None or self._proc.stdin is None or self._proc.returncode is not None:
            raise RuntimeError("lmx-engine process is not running")
        frame = encode_frame(msg)
        self._proc.stdin.write(frame)
        await self._proc.stdin.drain()

    async def _stdout_loop(self, proc: asyncio.subprocess.Process) -> None:
        assert proc.stdout is not None
        try:
            while True:
                msg = await read_frame(proc.stdout)
                if msg is None:
                    break
                msg_type = msg.get("type")
                if msg_type == "hello":
                    self.engine_info = {
                        k: v for k, v in msg.items() if k not in {"downloaded", "id"}
                    }
                    if isinstance(msg.get("downloaded"), list):
                        self.downloaded = [str(x) for x in msg["downloaded"]]
                elif msg_type == "model_state":
                    self.model_state = dict(msg)
                elif msg_type == "memory":
                    self.last_memory = {
                        "ram_mb": msg.get("ram_mb"),
                        "vram_mb": msg.get("vram_mb"),
                    }
                if self.config.debug and msg_type not in {"tokens", "load_progress", "gen_progress"}:
                    logger.debug("lmx <- %s", msg)
                self._broadcast(msg)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self._stderr_logs.append(f"[ipc-reader-error] {exc}")
            logger.warning("lmx-engine stdout reader stopped: %s", exc)
        finally:
            self._broadcast(None)

    async def _stderr_loop(self, proc: asyncio.subprocess.Process) -> None:
        assert proc.stderr is not None
        try:
            while True:
                line = await proc.stderr.readline()
                if not line:
                    break
                text = line.decode("utf-8", errors="replace").rstrip()
                if text:
                    self._stderr_logs.append(text)
                    if self.config.debug:
                        logger.debug("[lmx-engine] %s", text)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.debug("lmx-engine stderr reader stopped: %s", exc)

    async def _wait_for_message(
        self,
        queue: asyncio.Queue[dict[str, Any] | None],
        predicate,
        timeout: float,
    ) -> dict[str, Any]:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout
        while True:
            remaining = deadline - loop.time()
            if remaining <= 0:
                raise asyncio.TimeoutError(f"Timed out after {timeout:.1f}s waiting for lmx-engine")
            msg = await asyncio.wait_for(queue.get(), timeout=remaining)
            if msg is None:
                recent = "\n".join(list(self._stderr_logs)[-5:])
                raise RuntimeError(
                    f"lmx-engine exited unexpectedly.{(' Logs:\n' + recent) if recent else ''}"
                )
            if predicate(msg):
                return msg

    async def _ensure_started_unlocked(self) -> None:
        if self.running:
            return
        await self._cleanup_dead_process_unlocked()

        if not self.config.engine_path.is_file():
            raise FileNotFoundError(
                f"lmx-engine executable not found at {self.config.engine_path}. "
                "Set LMX_ENGINE if LocalMaxxer is installed elsewhere."
            )

        env = os.environ.copy()
        env["LMX_MODELS"] = str(self.config.models_dir)
        if self.config.all_cores:
            env["LMX_ALLCORES"] = "1"
        else:
            env.pop("LMX_ALLCORES", None)
            env["LMX_NOPIPE"] = "1"

        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
        self._stderr_logs.clear()
        self.model_state = {"loaded": False, "model": None}

        proc = await asyncio.create_subprocess_exec(
            str(self.config.engine_path),
            "serve",
            "--parent-pid",
            str(os.getpid()),
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=env,
            limit=MAX_FRAME + 4,
            creationflags=creationflags,
        )
        self._proc = proc
        self._stdout_task = asyncio.create_task(self._stdout_loop(proc), name="lmx-stdout")
        self._stderr_task = asyncio.create_task(self._stderr_loop(proc), name="lmx-stderr")

        with self._subscribe() as queue:
            # Wait briefly for unsolicited initial hello frame.
            with contextlib.suppress(asyncio.TimeoutError):
                await self._wait_for_message(
                    queue, lambda m: m.get("type") == "hello", timeout=3.0
                )

            if self.config.idle_unload_secs >= 0:
                await self._send_raw(
                    {"type": "config", "idle_unload_secs": int(self.config.idle_unload_secs)}
                )

            await self._send_raw({"type": "hello"})
            await self._wait_for_message(
                queue,
                lambda m: m.get("type") == "hello" and "downloaded" in m,
                timeout=10.0,
            )

    async def _cleanup_dead_process_unlocked(self) -> None:
        for task in (self._stdout_task, self._stderr_task):
            if task is not None and not task.done():
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await task
        self._stdout_task = None
        self._stderr_task = None
        self._proc = None
        self.model_state = {"loaded": False, "model": None}

    async def _reset_process_unlocked(self) -> None:
        proc = self._proc
        if proc is not None and proc.returncode is None:
            with contextlib.suppress(ProcessLookupError, OSError):
                proc.kill()
            with contextlib.suppress(asyncio.TimeoutError, Exception):
                await asyncio.wait_for(proc.wait(), timeout=3.0)
        await self._cleanup_dead_process_unlocked()

    async def ensure_started(self) -> None:
        async with self._op_lock:
            await self._ensure_started_unlocked()

    def _resolve_model_params(
        self,
        model: str = "",
        variant: str = "",
        turbo: bool | None = None,
    ) -> tuple[str, str | None, bool]:
        discovered = discover_local_models(self.config.models_dir)

        chosen_model = model.strip()
        if not chosen_model:
            if self.downloaded:
                chosen_model = self.downloaded[0]
            elif discovered:
                chosen_model = next(iter(discovered.keys()))
            else:
                raise RuntimeError(
                    f"No downloaded models found in {self.config.models_dir}."
                )

        info = discovered.get(chosen_model, {})
        chosen_variant: str | None = variant.strip() or info.get("default_variant")
        if turbo is None:
            chosen_turbo = bool(info.get("has_turbo", False))
        else:
            chosen_turbo = bool(turbo) if info.get("has_turbo", True) else False

        return chosen_model, chosen_variant, chosen_turbo

    async def status(self) -> dict[str, Any]:
        async with self._op_lock:
            await self._ensure_started_unlocked()
            with self._subscribe() as queue:
                await self._send_raw({"type": "hello"})
                with contextlib.suppress(asyncio.TimeoutError):
                    await self._wait_for_message(
                        queue,
                        lambda m: m.get("type") == "hello" and "downloaded" in m,
                        timeout=5.0,
                    )
                await self._send_raw({"type": "memory"})
                with contextlib.suppress(asyncio.TimeoutError):
                    await self._wait_for_message(
                        queue, lambda m: m.get("type") == "memory", timeout=5.0
                    )

            discovered = discover_local_models(self.config.models_dir)
            conflict = check_gui_engine_conflict(self.pid)
            return {
                "running": self.running,
                "pid": self.pid,
                "engine_path": str(self.config.engine_path),
                "engine_info": self.engine_info,
                "models_dir": str(self.config.models_dir),
                "downloaded": list(self.downloaded),
                "discovered_models": discovered,
                "model_state": dict(self.model_state),
                "memory": self.last_memory,
                "idle_unload_secs": self.config.idle_unload_secs,
                "gui_conflict": conflict,
                "recent_logs": list(self._stderr_logs)[-20:],
            }

    async def _load_unlocked(
        self,
        model: str = "",
        variant: str = "",
        context: int = 16384,
        turbo: bool | None = None,
        timeout_secs: float = 120.0,
    ) -> dict[str, Any]:
        await self._ensure_started_unlocked()
        chosen_model, chosen_variant, chosen_turbo = self._resolve_model_params(
            model=model, variant=variant, turbo=turbo
        )

        cur = self.model_state
        if (
            cur.get("loaded") is True
            and cur.get("model") == chosen_model
            and cur.get("variant") == chosen_variant
            and cur.get("context") == context
            and bool(cur.get("turbo")) == chosen_turbo
        ):
            return dict(cur)

        payload: dict[str, Any] = {
            "type": "load",
            "model": chosen_model,
            "context": int(context),
            "turbo": chosen_turbo,
        }
        if chosen_variant:
            payload["variant"] = chosen_variant

        with self._subscribe() as queue:
            await self._send_raw(payload)
            msg = await self._wait_for_message(
                queue,
                lambda m: (
                    (m.get("type") == "model_state" and m.get("loaded") is True)
                    or m.get("type") == "error"
                ),
                timeout=timeout_secs,
            )

        if msg.get("type") == "error":
            raise RuntimeError(f"Failed to load model '{chosen_model}': {msg.get('message') or msg}")
        return dict(msg)

    async def load(
        self,
        model: str = "",
        variant: str = "",
        context: int = 16384,
        turbo: bool | None = True,
        timeout_secs: float = 120.0,
    ) -> dict[str, Any]:
        async with self._op_lock:
            return await self._load_unlocked(
                model=model,
                variant=variant,
                context=context,
                turbo=turbo,
                timeout_secs=timeout_secs,
            )

    async def unload(self, timeout_secs: float = 15.0) -> dict[str, Any]:
        async with self._op_lock:
            if not self.running:
                return {"loaded": False, "model": None, "note": "engine not started"}
            if self.model_state.get("loaded") is not True:
                return dict(self.model_state)

            with self._subscribe() as queue:
                await self._send_raw({"type": "unload"})
                msg = await self._wait_for_message(
                    queue,
                    lambda m: (
                        (m.get("type") == "model_state" and m.get("loaded") is False)
                        or m.get("type") == "error"
                    ),
                    timeout=timeout_secs,
                )
            if msg.get("type") == "error":
                raise RuntimeError(f"Failed to unload model: {msg.get('message') or msg}")
            return dict(msg)

    async def generate(
        self,
        messages: list[dict[str, str]],
        *,
        model: str = "",
        variant: str = "",
        context: int = 16384,
        turbo: bool | None = None,
        thinking: bool = False,
        think_limit: int = 3000,
        max_tokens: int = 4096,
        timeout_secs: float = 240.0,
    ) -> GenerationResult:
        async with self._op_lock:
            await self._ensure_started_unlocked()
            chosen_model, chosen_variant, chosen_turbo = self._resolve_model_params(
                model=model, variant=variant, turbo=turbo
            )
            await self._load_unlocked(
                model=chosen_model,
                variant=chosen_variant or "",
                context=context,
                turbo=chosen_turbo,
                timeout_secs=max(120.0, min(timeout_secs, 180.0)),
            )

            req_id = f"mcp-{uuid.uuid4().hex[:12]}"
            payload: dict[str, Any] = {
                "type": "generate",
                "id": req_id,
                "chat": req_id,
                "messages": messages,
                "effort": "high" if thinking else "off",
                "model": chosen_model,
                "context": int(context),
                "turbo": chosen_turbo,
                "think_limit": int(think_limit) if thinking else 0,
                "plain": True,
                "max_tokens": int(max_tokens),
            }
            if chosen_variant:
                payload["variant"] = chosen_variant

            acc = TokenAccumulator()
            started = time.monotonic()
            loop = asyncio.get_running_loop()
            deadline = loop.time() + timeout_secs

            with self._subscribe() as queue:
                await self._send_raw(payload)
                try:
                    while True:
                        remaining = deadline - loop.time()
                        if remaining <= 0:
                            raise asyncio.TimeoutError(
                                f"Generation timed out after {timeout_secs:.1f}s"
                            )
                        msg = await asyncio.wait_for(queue.get(), timeout=remaining)
                        if msg is None:
                            recent = "\n".join(list(self._stderr_logs)[-5:])
                            raise RuntimeError(
                                f"lmx-engine exited during generation.{(' Logs:\n' + recent) if recent else ''}"
                            )
                        msg_id = msg.get("id")
                        if msg_id is not None and msg_id != req_id:
                            continue

                        msg_type = msg.get("type")
                        if msg_type == "tokens":
                            acc.feed(msg)
                        elif msg_type == "done":
                            stats = msg.get("stats") if isinstance(msg.get("stats"), dict) else {}
                            return GenerationResult(
                                text=acc.text,
                                reasoning=acc.reasoning,
                                model=chosen_model,
                                variant=chosen_variant,
                                stats=stats,
                                elapsed_s=time.monotonic() - started,
                                cancelled=bool(msg.get("cancelled", False)),
                            )
                        elif msg_type == "error":
                            raise RuntimeError(
                                f"lmx-engine generation error: {msg.get('message') or msg}"
                            )
                except (asyncio.TimeoutError, asyncio.CancelledError):
                    await self._cancel_and_recover_unlocked(queue, req_id)
                    raise

    async def _cancel_and_recover_unlocked(
        self,
        queue: asyncio.Queue[dict[str, Any] | None],
        req_id: str,
    ) -> None:
        try:
            if self.running:
                await self._send_raw({"type": "cancel", "id": req_id})
                await self._wait_for_message(
                    queue,
                    lambda m: (
                        (m.get("type") in {"done", "error"})
                        and (m.get("id") in {None, req_id})
                    ),
                    timeout=3.0,
                )
        except Exception:
            logger.warning("Cancel did not settle within 3s; restarting lmx-engine")
            await self._reset_process_unlocked()

    async def shutdown(self) -> None:
        async with self._op_lock:
            proc = self._proc
            if proc is None:
                return
            if proc.returncode is None:
                with contextlib.suppress(Exception):
                    await self._send_raw({"type": "shutdown"})
                if proc.stdin is not None:
                    with contextlib.suppress(Exception):
                        proc.stdin.close()
                try:
                    await asyncio.wait_for(proc.wait(), timeout=2.0)
                except asyncio.TimeoutError:
                    with contextlib.suppress(ProcessLookupError, OSError):
                        proc.terminate()
                    try:
                        await asyncio.wait_for(proc.wait(), timeout=2.0)
                    except asyncio.TimeoutError:
                        with contextlib.suppress(ProcessLookupError, OSError):
                            proc.kill()
                        with contextlib.suppress(Exception):
                            await asyncio.wait_for(proc.wait(), timeout=2.0)
            await self._cleanup_dead_process_unlocked()
