"""FastMCP stdio server exposing LocalMaxxer's native lmx-engine IPC."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import subprocess
import sys
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from mcp.server.fastmcp import Context, FastMCP

from .engine import GenerationResult, LocalMaxxerEngine

# Always keep logs strictly on stderr so MCP stdio JSON-RPC on stdout stays clean.
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    stream=sys.stderr,
)
logger = logging.getLogger(__name__)

CODE_SYSTEM_PROMPT = (
    "You are a focused local coding worker collaborating with a senior software engineer "
    "who will review and integrate your output. Produce complete, clean, directly runnable "
    "code that strictly satisfies the requested task, signatures, language, and constraints. "
    "Do not include filler, apologies, or redundant preamble. Output code in a single fenced "
    "code block (or clearly separated blocks if multiple files are requested), followed by at "
    "most a few short bullet notes only when a key assumption or edge case matters."
)


DEFAULT_GUIDELINES_PATH = (
    Path.home() / ".gemini" / "config" / "skills" / "karpathy-guidelines" / "SKILL.md"
)
_FRONTMATTER_RE = re.compile(
    r"^\ufeff?---[ \t]*\r?\n.*?\r?\n---[ \t]*(?:\r?\n|$)", re.DOTALL
)
_DISABLED_VALUES = {"none", "off", "0", "false"}
MAX_SOURCE_BYTES = 256 * 1024
MAX_VERIFY_RETRIES = 2
MIN_VERIFY_TIMEOUT = 5
MAX_VERIFY_TIMEOUT = 120
VERIFY_PROMPT_OUTPUT_CHARS = 3000
VERIFY_SUMMARY_OUTPUT_CHARS = 1200

SUMMARIZE_SYSTEM_PROMPT = (
    "You are a concise technical analyst. Extract only high-signal facts, root causes, "
    "exact error lines, file paths, symbols, ports, and actionable bullet points. "
    "Omit filler, greetings, and repetition."
)


@dataclass
class VerifyResult:
    ok: bool
    returncode: int
    output: str
    elapsed_s: float
    timed_out: bool = False


def validate_verify_args(
    verify_cmd: str, verify_cwd: str, target: Path | None
) -> Path | None:
    """Validate local verification arguments before calling the GPU."""
    if not verify_cmd.strip():
        return None
    if target is None:
        raise ValueError("verify_cmd requires output_path to be set.")
    if verify_cwd.strip():
        cwd = Path(verify_cwd).expanduser().resolve()
        if not cwd.is_dir():
            raise ValueError(f"verify_cwd is not an existing directory: {cwd}")
        return cwd
    return target.parent


async def run_verify_command(
    command: str, cwd: Path, timeout_secs: int = 30
) -> VerifyResult:
    """Run a local verification command and capture combined stdout/stderr."""
    timeout = max(MIN_VERIFY_TIMEOUT, min(MAX_VERIFY_TIMEOUT, int(timeout_secs)))
    cwd.mkdir(parents=True, exist_ok=True)
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
    started = time.monotonic()

    proc = await asyncio.create_subprocess_shell(
        command,
        cwd=str(cwd),
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
        creationflags=creationflags,
    )
    try:
        raw_out, _ = await asyncio.wait_for(proc.communicate(), timeout=timeout)
        elapsed = time.monotonic() - started
        rc = proc.returncode if proc.returncode is not None else -1
        output = (raw_out or b"").decode("utf-8", errors="replace").strip()
        return VerifyResult(ok=(rc == 0), returncode=rc, output=output, elapsed_s=elapsed)
    except asyncio.TimeoutError:
        if os.name == "nt" and proc.pid is not None:
            killer = await asyncio.create_subprocess_exec(
                "taskkill",
                "/T",
                "/F",
                "/PID",
                str(proc.pid),
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
                creationflags=creationflags,
            )
            await killer.wait()
        else:
            try:
                proc.kill()
            except ProcessLookupError:
                pass
        try:
            await asyncio.wait_for(proc.wait(), timeout=3.0)
        except asyncio.TimeoutError:
            pass
        elapsed = time.monotonic() - started
        return VerifyResult(
            ok=False,
            returncode=-1,
            output=f"Command timed out after {timeout}s",
            elapsed_s=elapsed,
            timed_out=True,
        )


def read_file_excerpt(
    file_path: str, max_chars: int = 48000, tail_mode: bool = False
) -> tuple[str, dict[str, Any]]:
    """Read a UTF-8 text file from disk with binary guard and safe truncation."""
    src = Path(file_path).expanduser().resolve()
    if not src.is_file():
        raise FileNotFoundError(f"file_path not found: {src}")

    with src.open("rb") as fh:
        sample = fh.read(8192)
    if b"\x00" in sample:
        raise ValueError(f"Binary file is not supported: {src}")

    text = src.read_text(encoding="utf-8-sig", errors="replace").replace("\r\n", "\n")
    total_chars = len(text)
    total_lines = len(text.splitlines())
    limit = max(1000, min(120000, int(max_chars)))

    if total_chars <= limit:
        return text, {
            "path": str(src),
            "total_chars": total_chars,
            "total_lines": total_lines,
            "shown_chars": total_chars,
            "truncated": False,
            "mode": "full",
        }

    if tail_mode:
        omitted = total_chars - limit
        excerpt = f"[... truncated first {omitted} chars of {total_chars} ...]\n" + text[-limit:]
        mode = "tail"
    else:
        head_len = int(limit * 0.7)
        tail_len = limit - head_len
        omitted = total_chars - head_len - tail_len
        excerpt = (
            text[:head_len]
            + f"\n[... omitted {omitted} chars of {total_chars} ...]\n"
            + text[-tail_len:]
        )
        mode = "head_tail"

    return excerpt, {
        "path": str(src),
        "total_chars": total_chars,
        "total_lines": total_lines,
        "shown_chars": limit,
        "truncated": True,
        "mode": mode,
    }
_FENCE_RE = re.compile(
    r"^```[^\r\n`]*\r?\n(.*?)^```[ \t]*(?:\r?\n|$)", re.DOTALL | re.MULTILINE
)


def extract_primary_code_block(raw_text: str) -> tuple[str, str, bool, int]:
    """Extract the primary fenced code block and outside prose notes.

    Returns `(code, notes, from_fence, block_count)`.
    """
    matches = list(_FENCE_RE.finditer(raw_text))
    if not matches:
        normalized = raw_text.replace("\r\n", "\n").replace("\r", "\n").strip()
        return (f"{normalized}\n" if normalized else "", "", False, 0)

    primary = max(matches, key=lambda m: len(m.group(1)))
    code = primary.group(1).replace("\r\n", "\n").replace("\r", "\n").rstrip() + "\n"
    notes = _FENCE_RE.sub("", raw_text).replace("\r\n", "\n").strip()
    return code, notes, True, len(matches)


def validate_output_target(output_path: str, overwrite: bool) -> Path:
    """Validate destination file path before spending GPU time generating."""
    target = Path(output_path).expanduser().resolve()
    if target.exists() and target.is_dir():
        raise ValueError(f"output_path points to a directory, not a file: {target}")
    if target.exists() and not overwrite:
        raise FileExistsError(
            f"Refusing to overwrite existing file without overwrite=True: {target}"
        )
    return target


def read_source_file(source_path: str) -> str:
    """Read an existing source file from disk for prompt context (max 256 KB)."""
    src = Path(source_path).expanduser().resolve()
    if not src.is_file():
        raise FileNotFoundError(f"source_path not found: {src}")
    size = src.stat().st_size
    if size > MAX_SOURCE_BYTES:
        raise ValueError(
            f"source_path exceeds {MAX_SOURCE_BYTES} bytes limit ({size} bytes): {src}"
        )
    return src.read_text(encoding="utf-8-sig", errors="replace")


def write_code_file(target: Path, code: str) -> tuple[int, int]:
    """Write UTF-8 LF code file, creating parent directories if needed."""
    normalized = code.replace("\r\n", "\n").replace("\r", "\n")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(normalized, encoding="utf-8", newline="\n")
    line_count = len(normalized.splitlines())
    byte_count = len(normalized.encode("utf-8"))
    return line_count, byte_count


def strip_yaml_frontmatter(text: str) -> str:
    """Remove a leading YAML frontmatter block if present."""
    cleaned = text.lstrip("\ufeff")
    match = _FRONTMATTER_RE.match(cleaned)
    return cleaned[match.end() :] if match else cleaned


def resolve_guidelines_path() -> Path | None:
    """Resolve coding guidelines SKILL.md path via LMX_GUIDELINES_PATH or default."""
    override = os.environ.get("LMX_GUIDELINES_PATH", "").strip()
    if override.lower() in _DISABLED_VALUES:
        return None
    if override:
        return Path(override).expanduser()
    return DEFAULT_GUIDELINES_PATH


def load_coding_guidelines(path: Path | None = None) -> tuple[str, Path | None]:
    """Load coding guidelines markdown body without YAML frontmatter."""
    target = resolve_guidelines_path() if path is None else path
    if target is None or not target.is_file():
        return "", None
    try:
        raw = target.read_text(encoding="utf-8-sig")
    except OSError as exc:
        logger.warning("Could not read coding guidelines at %s: %s", target, exc)
        return "", None
    body = strip_yaml_frontmatter(raw).strip()
    return (body, target) if body else ("", None)


def build_code_system_prompt(
    apply_guidelines: bool = True,
    guidelines_path: Path | None = None,
) -> str:
    """Build the code-generation system prompt, optionally appending Karpathy Guidelines."""
    if not apply_guidelines:
        return CODE_SYSTEM_PROMPT
    guidelines, _ = load_coding_guidelines(guidelines_path)
    if not guidelines:
        return CODE_SYSTEM_PROMPT
    return (
        f"{CODE_SYSTEM_PROMPT}\n\n"
        "## Coding Guidelines (Strictly Follow)\n"
        f"{guidelines}\n\n"
        "## Correctness Guardrails\n"
        "- Prefer standard library or existing project utilities; do not invent dependencies or APIs.\n"
        "- Handle boundary/edge cases cleanly (empty, zero, null/None, off-by-one); when two solutions have equal simplicity, choose the edge-case-safe one.\n"
        "- Never drop trust-boundary input validation, error handling that prevents data loss, or security checks; never silently swallow errors.\n\n"
        "Note: Apply Simplicity First and Surgical Changes strictly. "
        "If an assumption is required because the prompt omits a detail, list it briefly "
        "in a bullet after the code block rather than guessing silently."
    )


@dataclass
class AppContext:
    engine: LocalMaxxerEngine


@asynccontextmanager
async def app_lifespan(_server: FastMCP) -> AsyncIterator[AppContext]:
    engine = LocalMaxxerEngine()
    try:
        yield AppContext(engine=engine)
    finally:
        await engine.shutdown()


mcp = FastMCP(
    "localmaxxer",
    instructions=(
        "Delegate simple, self-contained coding tasks (helper functions, boilerplate, "
        "unit tests, docstrings, regex, SQL, small scripts, refactoring drafts) to the "
        "local LocalMaxxer engine (lmx-engine IPC). Prefer output_path + verify_cmd for "
        "direct-to-disk generation with local self-check/repair, and use "
        "localmaxxer_summarize_file to distill large logs or docs before reading them into "
        "cloud context. Always review generated code before integrating it."
    ),
    lifespan=app_lifespan,
)


def _engine(ctx: Context) -> LocalMaxxerEngine:
    return ctx.request_context.lifespan_context.engine


def _format_footer(result: GenerationResult, context: int) -> str:
    s = result.stats or {}
    tokens = s.get("tokens", "?")
    tok_s = s.get("tok_s")
    tok_s_str = f"{tok_s:.2f}" if isinstance(tok_s, (int, float)) else "?"
    ttft = s.get("ttft_ms")
    ttft_str = f"{ttft:.0f}ms" if isinstance(ttft, (int, float)) else "?"
    ctx_used = s.get("context_used", "?")
    ctx_full = s.get("context_full", False)

    parts = [
        f"model={result.model}",
        f"variant={result.variant or 'default'}",
        f"tokens={tokens}",
        f"tok_s={tok_s_str}",
        f"ttft={ttft_str}",
        f"elapsed={result.elapsed_s:.2f}s",
        f"context={ctx_used}/{context}",
        f"context_full={ctx_full}",
    ]
    if result.cancelled:
        parts.append("cancelled=True")
    return "\n\n---\n[localmaxxer] " + " | ".join(parts)


async def _generate_code_impl(
    engine: LocalMaxxerEngine,
    *,
    task: str,
    language: str = "",
    existing_code: str = "",
    constraints: str = "",
    output_path: str = "",
    overwrite: bool = False,
    source_path: str = "",
    verify_cmd: str = "",
    verify_cwd: str = "",
    max_retries: int = 1,
    verify_timeout_secs: int = 30,
    thinking: bool = False,
    apply_guidelines: bool = True,
    max_tokens: int = 4096,
    context: int = 16384,
    model: str = "",
    variant: str = "",
    timeout_secs: int = 240,
) -> str:
    target: Path | None = None
    if output_path.strip():
        target = validate_output_target(output_path.strip(), overwrite)

    cmd = verify_cmd.strip()
    resolved_verify_cwd = validate_verify_args(cmd, verify_cwd, target)

    code_context = existing_code
    if source_path.strip() and not code_context.strip():
        code_context = read_source_file(source_path.strip())

    sections: list[str] = [f"## Task\n{task.strip()}"]
    if language.strip():
        sections.append(f"## Language\n{language.strip()}")
    if constraints.strip():
        sections.append(f"## Constraints\n{constraints.strip()}")
    if target is not None:
        sections.append(
            f"## Output Target\nOutput a single complete fenced code block ready to be saved directly as `{target.name}`."
        )
    if code_context.strip():
        fence_lang = language.strip().lower()
        sections.append(f"## Existing Code\n```{fence_lang}\n{code_context}\n```")

    system_prompt = build_code_system_prompt(apply_guidelines=apply_guidelines)
    user_prompt = "\n\n".join(sections)
    messages: list[dict[str, str]] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]

    result = await engine.generate(
        messages,
        model=model,
        variant=variant,
        context=context,
        thinking=thinking,
        max_tokens=max_tokens,
        timeout_secs=float(timeout_secs),
    )
    if target is None:
        return result.text.strip() + _format_footer(result, context)

    code, notes, from_fence, block_count = extract_primary_code_block(result.text)
    if not code.strip():
        raise RuntimeError("LocalMaxxer returned empty output; nothing was written.")

    lines, byte_count = write_code_file(target, code)
    attempt = 1
    clamped_retries = max(0, min(MAX_VERIFY_RETRIES, int(max_retries)))
    total_allowed = 1 + clamped_retries
    verify_res: VerifyResult | None = None

    if cmd:
        cwd = resolved_verify_cwd or target.parent
        verify_res = await run_verify_command(cmd, cwd=cwd, timeout_secs=verify_timeout_secs)
        fence_lang = language.strip().lower()
        while not verify_res.ok and attempt <= clamped_retries:
            attempt += 1
            err_tail = verify_res.output[-VERIFY_PROMPT_OUTPUT_CHARS:] or "(no output)"
            repair_messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
                {"role": "assistant", "content": f"```{fence_lang}\n{code}```"},
                {
                    "role": "user",
                    "content": (
                        f"Verification command failed (exit {verify_res.returncode}):\n"
                        f"`{cmd}`\n\n"
                        f"Output:\n```\n{err_tail}\n```\n\n"
                        "Read the full error/traceback carefully, identify the root cause instead of patching symptoms, "
                        f"and apply the smallest complete fix. Return the complete corrected code for `{target.name}` "
                        "in a single fenced code block."
                    ),
                },
            ]
            result = await engine.generate(
                repair_messages,
                model=model,
                variant=variant,
                context=context,
                thinking=thinking,
                max_tokens=max_tokens,
                timeout_secs=float(timeout_secs),
            )
            repaired_code, repaired_notes, repaired_fence, repaired_count = (
                extract_primary_code_block(result.text)
            )
            if not repaired_code.strip():
                break
            code, notes, from_fence, block_count = (
                repaired_code,
                repaired_notes,
                repaired_fence,
                repaired_count,
            )
            lines, byte_count = write_code_file(target, code)
            verify_res = await run_verify_command(cmd, cwd=cwd, timeout_secs=verify_timeout_secs)

    summary_parts = [f"Wrote {lines} lines ({byte_count} bytes) to {target}"]
    if verify_res is not None:
        if verify_res.ok:
            summary_parts.append(
                f"Verify: PASSED (attempt {attempt}/{total_allowed}, {verify_res.elapsed_s:.2f}s) — `{cmd}`"
            )
        else:
            tail = verify_res.output[-VERIFY_SUMMARY_OUTPUT_CHARS:] or "(no output)"
            summary_parts.append(
                f"Verify: FAILED after {attempt} attempt(s) (exit {verify_res.returncode}, {verify_res.elapsed_s:.2f}s) — `{cmd}`\n"
                f"Output:\n{tail}"
            )
    if not from_fence:
        summary_parts.append("Warning: no fenced code block detected; wrote raw output.")
    elif block_count > 1:
        summary_parts.append(
            f"Warning: {block_count} fenced blocks detected; wrote the largest block — inspect carefully."
        )
    if notes:
        clipped = notes if len(notes) <= 600 else notes[:597].rstrip() + "..."
        summary_parts.append(f"Notes:\n{clipped}")
    summary_parts.append("Next: inspect with read_file before integrating or running tests.")
    return "\n\n".join(summary_parts) + _format_footer(result, context)


@mcp.tool()
async def localmaxxer_generate_code(
    task: str,
    ctx: Context,
    language: str = "",
    existing_code: str = "",
    constraints: str = "",
    output_path: str = "",
    overwrite: bool = False,
    source_path: str = "",
    verify_cmd: str = "",
    verify_cwd: str = "",
    max_retries: int = 1,
    verify_timeout_secs: int = 30,
    thinking: bool = False,
    apply_guidelines: bool = True,
    max_tokens: int = 4096,
    context: int = 16384,
    model: str = "",
    variant: str = "",
    timeout_secs: int = 240,
) -> str:
    """Generate code for a scoped task using LocalMaxxer's local model via IPC.

    Args:
        task: Clear specification of the code to write or modify.
        language: Target programming language (e.g. "python", "typescript", "rust").
        existing_code: Optional existing code or signature to match/modify.
        constraints: Optional requirements, edge cases, libraries, or style rules.
        output_path: Optional destination file path; extracts code, writes it directly to disk, and returns only a compact summary (saves cloud tokens; review with read_file).
        overwrite: Allow overwriting an existing file at output_path.
        source_path: Optional file path to read existing code from disk when existing_code is empty (max 256 KB).
        verify_cmd: Optional local command (requires output_path) to verify written code and auto-repair locally on failure.
        verify_cwd: Optional working directory for verify_cmd (defaults to output_path's parent directory).
        max_retries: Maximum local repair retries after verify_cmd fails (clamped 0..2).
        verify_timeout_secs: Timeout in seconds for each verify_cmd run (clamped 5..120).
        thinking: Enable reasoning mode before emitting code (slower).
        apply_guidelines: Inject karpathy-guidelines SKILL.md into the system prompt to avoid redundant/overengineered code.
        max_tokens: Maximum tokens to generate.
        context: Context window size for loading/running the model.
        model: Optional model ID override (auto-selects first downloaded model).
        variant: Optional quantization variant ID override (e.g. "ud_q5_k_m").
        timeout_secs: Request timeout in seconds.
    """
    return await _generate_code_impl(
        _engine(ctx),
        task=task,
        language=language,
        existing_code=existing_code,
        constraints=constraints,
        output_path=output_path,
        overwrite=overwrite,
        source_path=source_path,
        verify_cmd=verify_cmd,
        verify_cwd=verify_cwd,
        max_retries=max_retries,
        verify_timeout_secs=verify_timeout_secs,
        thinking=thinking,
        apply_guidelines=apply_guidelines,
        max_tokens=max_tokens,
        context=context,
        model=model,
        variant=variant,
        timeout_secs=timeout_secs,
    )


@mcp.tool()
async def localmaxxer_summarize_file(
    file_path: str,
    ctx: Context,
    focus: str = "",
    max_input_chars: int = 48000,
    tail_mode: bool = False,
    thinking: bool = False,
    max_tokens: int = 1024,
    context: int = 16384,
    model: str = "",
    variant: str = "",
    timeout_secs: int = 240,
) -> str:
    """Summarize a large text/log/doc file locally from disk to save cloud input tokens.

    Args:
        file_path: Path to the text/log/doc file to inspect locally.
        focus: Optional question or aspect to focus on (e.g. root error, API endpoints).
        max_input_chars: Maximum characters read into the local prompt (clamped 1000..120000).
        tail_mode: When truncating, keep only the end of the file (best for logs).
        thinking: Enable reasoning mode before summarizing (slower).
        max_tokens: Maximum tokens for the summary.
        context: Context window size for loading/running the model.
        model: Optional model ID override.
        variant: Optional quantization variant ID override.
        timeout_secs: Request timeout in seconds.
    """
    excerpt, meta = read_file_excerpt(
        file_path, max_chars=max_input_chars, tail_mode=tail_mode
    )
    user_parts = [f"## File\n{meta['path']}"]
    if focus.strip():
        user_parts.append(f"## Focus\n{focus.strip()}")
    user_parts.append(f"## Content\n```\n{excerpt}\n```")

    messages = [
        {"role": "system", "content": SUMMARIZE_SYSTEM_PROMPT},
        {"role": "user", "content": "\n\n".join(user_parts)},
    ]
    result = await _engine(ctx).generate(
        messages,
        model=model,
        variant=variant,
        context=context,
        thinking=thinking,
        max_tokens=max_tokens,
        timeout_secs=float(timeout_secs),
    )
    header = (
        f"File: {meta['path']} ({meta['total_lines']} lines, "
        f"{meta['total_chars']} chars, mode={meta['mode']})"
    )
    return f"{header}\n\n{result.text.strip()}" + _format_footer(result, context)


@mcp.tool()
async def localmaxxer_chat(
    prompt: str,
    ctx: Context,
    system_prompt: str = "",
    thinking: bool = False,
    max_tokens: int = 2048,
    context: int = 16384,
    model: str = "",
    variant: str = "",
    timeout_secs: int = 240,
) -> str:
    """Run a general text/drafting prompt on LocalMaxxer (tests, docstrings, SQL, regex, summaries).

    Args:
        prompt: User prompt to send to the local model.
        system_prompt: Optional system instruction.
        thinking: Enable reasoning mode before replying (slower).
        max_tokens: Maximum tokens to generate.
        context: Context window size for loading/running the model.
        model: Optional model ID override.
        variant: Optional quantization variant ID override.
        timeout_secs: Request timeout in seconds.
    """
    messages: list[dict[str, str]] = []
    if system_prompt.strip():
        messages.append({"role": "system", "content": system_prompt.strip()})
    messages.append({"role": "user", "content": prompt})

    result = await _engine(ctx).generate(
        messages,
        model=model,
        variant=variant,
        context=context,
        thinking=thinking,
        max_tokens=max_tokens,
        timeout_secs=float(timeout_secs),
    )
    return result.text.strip() + _format_footer(result, context)


@mcp.tool()
async def localmaxxer_status(ctx: Context) -> str:
    """Return LocalMaxxer engine health, downloaded models, loaded state, RAM/VRAM usage, guidelines status, and warnings."""
    info = await _engine(ctx).status()
    guidelines_text, guidelines_path = load_coding_guidelines()
    info["coding_guidelines"] = {
        "loaded": bool(guidelines_text),
        "path": str(guidelines_path) if guidelines_path else None,
        "chars": len(guidelines_text),
    }
    return json.dumps(info, indent=2, ensure_ascii=False)


@mcp.tool()
async def localmaxxer_load_model(
    ctx: Context,
    model: str = "",
    variant: str = "",
    context: int = 16384,
    turbo: bool = True,
    timeout_secs: int = 120,
) -> str:
    """Pre-load a local model into VRAM/RAM so subsequent generation calls start immediately."""
    state = await _engine(ctx).load(
        model=model,
        variant=variant,
        context=context,
        turbo=turbo,
        timeout_secs=float(timeout_secs),
    )
    return json.dumps(state, indent=2, ensure_ascii=False)


@mcp.tool()
async def localmaxxer_unload_model(ctx: Context) -> str:
    """Immediately offload the currently loaded model from VRAM/RAM."""
    state = await _engine(ctx).unload()
    return json.dumps(state, indent=2, ensure_ascii=False)


def main() -> None:
    if len(sys.argv) > 1:
        from .installer import run_cli

        raise SystemExit(run_cli(sys.argv[1:]))
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
