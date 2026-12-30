from __future__ import annotations

import asyncio
import json
import os
import struct
import sys
from pathlib import Path

import pytest
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from localmaxxer_mcp.engine import (
    MAX_FRAME,
    GenerationResult,
    TokenAccumulator,
    discover_local_models,
    encode_frame,
    read_frame,
)
from localmaxxer_mcp.installer import install_mcp_config, uninstall_mcp_config
from localmaxxer_mcp.server import (
    CODE_SYSTEM_PROMPT,
    DEFAULT_GUIDELINES_PATH,
    MAX_SOURCE_BYTES,
    _generate_code_impl,
    build_code_system_prompt,
    extract_primary_code_block,
    load_coding_guidelines,
    read_file_excerpt,
    read_source_file,
    run_verify_command,
    strip_yaml_frontmatter,
    validate_output_target,
    validate_verify_args,
    write_code_file,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_encode_and_read_frame_roundtrip_chunked() -> None:
    payload = {"type": "hello", "note": "Xin chào LocalMaxxer 🚀"}
    frame = encode_frame(payload)
    assert len(frame) > 4
    (length,) = struct.unpack("<I", frame[:4])
    assert length == len(frame) - 4

    async def _run() -> dict | None:
        reader = asyncio.StreamReader()
        # Deliver 1 byte at a time to verify partial framing works.
        for i in range(len(frame)):
            reader.feed_data(frame[i : i + 1])
        reader.feed_eof()
        first = await read_frame(reader)
        second = await read_frame(reader)
        assert second is None
        return first

    assert asyncio.run(_run()) == payload


def test_read_frame_clean_eof() -> None:
    async def _run() -> dict | None:
        reader = asyncio.StreamReader()
        reader.feed_eof()
        return await read_frame(reader)

    assert asyncio.run(_run()) is None


def test_read_frame_rejects_oversized_length() -> None:
    async def _run() -> None:
        reader = asyncio.StreamReader()
        reader.feed_data(struct.pack("<I", MAX_FRAME + 1))
        reader.feed_eof()
        await read_frame(reader)

    with pytest.raises(ValueError, match="oversized"):
        asyncio.run(_run())


def test_read_frame_rejects_truncated_header() -> None:
    async def _run() -> None:
        reader = asyncio.StreamReader()
        reader.feed_data(b"\x01\x02")
        reader.feed_eof()
        await read_frame(reader)

    with pytest.raises(RuntimeError, match="Truncated IPC frame header"):
        asyncio.run(_run())


def test_discover_local_models(tmp_path: Path) -> None:
    model_dir = tmp_path / "qwen4-35b-a3b"
    q5_dir = model_dir / "unsloth-UD-Q5_K_M"
    turbo_dir = model_dir / "turbo"
    q5_dir.mkdir(parents=True)
    turbo_dir.mkdir(parents=True)

    (q5_dir / "manifest.json").write_text(
        json.dumps(
            {
                "repo": "unsloth/Qwen4-35B-A3B-GGUF",
                "revision": "abc",
                "files": [
                    {"file": "shard1.gguf", "bytes": 1000, "sha256": "aaa"},
                    {"file": "shard2.gguf", "bytes": 2500, "sha256": "bbb"},
                ],
            }
        ),
        encoding="utf-8",
    )
    (turbo_dir / "manifest.json").write_text(
        json.dumps({"repo": "RadixArk/Dflash2", "revision": "def", "files": []}),
        encoding="utf-8",
    )

    found = discover_local_models(tmp_path)
    assert "qwen4-35b-a3b" in found
    info = found["qwen4-35b-a3b"]
    assert info["has_turbo"] is True
    assert info["default_variant"] == "ud_q5_k_m"
    assert len(info["variants"]) == 1
    assert info["variants"][0]["bytes"] == 3500


def test_token_accumulator_normal_think_and_redo() -> None:
    acc = TokenAccumulator()
    acc.feed({"type": "tokens", "think": True, "text": "let me think..."})
    acc.feed({"type": "tokens", "text": "def foo(): "})
    acc.feed({"type": "tokens", "text": "pass"})
    assert acc.reasoning == "let me think..."
    assert acc.text == "def foo(): pass"

    acc.feed({"type": "tokens", "redo": True, "text": "def bar(): return 1"})
    assert acc.text == "def bar(): return 1"
    assert acc.reasoning == "let me think..."


def test_strip_yaml_frontmatter_and_load_guidelines(tmp_path: Path) -> None:
    lf_doc = "---\nname: test\ndescription: demo\n---\n# Title\nBody text"
    crlf_doc = "\ufeff---\r\nname: test\r\n---\r\n# Title\r\nBody CRLF"
    assert strip_yaml_frontmatter(lf_doc).strip() == "# Title\nBody text"
    assert strip_yaml_frontmatter(crlf_doc).strip() == "# Title\r\nBody CRLF"
    assert strip_yaml_frontmatter("# Plain doc") == "# Plain doc"

    custom = tmp_path / "SKILL.md"
    custom.write_text(lf_doc, encoding="utf-8")
    body, used_path = load_coding_guidelines(custom)
    assert body == "# Title\nBody text"
    assert used_path == custom

    missing_body, missing_path = load_coding_guidelines(tmp_path / "missing.md")
    assert missing_body == ""
    assert missing_path is None

    if DEFAULT_GUIDELINES_PATH.is_file():
        default_body, default_path = load_coding_guidelines()
        assert default_path is not None
        assert "Simplicity First" in default_body
        assert "Surgical Changes" in default_body


def test_build_code_system_prompt_toggle(tmp_path: Path) -> None:
    custom = tmp_path / "SKILL.md"
    custom.write_text(
        "---\nname: karpathy\n---\n## 2. Simplicity First\nMinimum code.",
        encoding="utf-8",
    )
    enabled = build_code_system_prompt(apply_guidelines=True, guidelines_path=custom)
    disabled = build_code_system_prompt(apply_guidelines=False, guidelines_path=custom)
    assert "Simplicity First" in enabled
    assert "Coding Guidelines (Strictly Follow)" in enabled
    assert "Correctness Guardrails" in enabled
    assert "edge-case-safe" in enabled
    assert "never silently swallow errors" in enabled
    assert disabled == CODE_SYSTEM_PROMPT
    assert "Simplicity First" not in disabled
    assert "Correctness Guardrails" not in disabled


def test_extract_primary_code_block() -> None:
    single = "```python\r\ndef add(a: int, b: int) -> int:\r\n    return a + b\r\n```\r\n\r\n- Pure helper."
    code, notes, from_fence, count = extract_primary_code_block(single)
    assert from_fence is True
    assert count == 1
    assert code == "def add(a: int, b: int) -> int:\n    return a + b\n"
    assert notes == "- Pure helper."

    multi = "Intro note.\n```python\nx = 1\n```\n```python\ndef bigger(n):\n    return n * 2\n```"
    code, notes, from_fence, count = extract_primary_code_block(multi)
    assert from_fence is True
    assert count == 2
    assert "def bigger(n):" in code
    assert "Intro note." in notes

    raw = "def plain():\r\n    return 42"
    code, notes, from_fence, count = extract_primary_code_block(raw)
    assert from_fence is False
    assert count == 0
    assert code == "def plain():\n    return 42\n"
    assert notes == ""


def test_output_target_and_source_file_helpers(tmp_path: Path) -> None:
    nested = tmp_path / "a" / "b" / "out.py"
    target = validate_output_target(str(nested), overwrite=False)
    lines, byte_count = write_code_file(target, "print('hi')\r\n")
    assert lines == 1
    assert byte_count == len("print('hi')\n".encode("utf-8"))
    assert nested.read_bytes() == b"print('hi')\n"

    with pytest.raises(FileExistsError):
        validate_output_target(str(nested), overwrite=False)

    assert validate_output_target(str(nested), overwrite=True) == nested.resolve()

    with pytest.raises(ValueError, match="directory"):
        validate_output_target(str(nested.parent), overwrite=True)

    assert read_source_file(str(nested)) == "print('hi')\n"

    with pytest.raises(FileNotFoundError):
        read_source_file(str(tmp_path / "missing.py"))

    huge = tmp_path / "huge.py"
    huge.write_bytes(b"a" * (MAX_SOURCE_BYTES + 1))
    with pytest.raises(ValueError, match="bytes limit"):
        read_source_file(str(huge))


def test_validate_verify_args(tmp_path: Path) -> None:
    target = tmp_path / "out.py"
    assert validate_verify_args("", "", None) is None
    with pytest.raises(ValueError, match="requires output_path"):
        validate_verify_args("python -V", "", None)
    assert validate_verify_args("python -V", "", target) == tmp_path
    with pytest.raises(ValueError, match="existing directory"):
        validate_verify_args("python -V", str(tmp_path / "missing_dir"), target)
    sub = tmp_path / "sub"
    sub.mkdir()
    assert validate_verify_args("python -V", str(sub), target) == sub.resolve()


def test_run_verify_command_pass_fail_timeout(tmp_path: Path) -> None:
    ok_res = asyncio.run(
        run_verify_command(f"{sys.executable} -c \"print('ok_marker')\"", tmp_path, 15)
    )
    assert ok_res.ok is True
    assert ok_res.returncode == 0
    assert "ok_marker" in ok_res.output

    fail_res = asyncio.run(
        run_verify_command(
            f"{sys.executable} -c \"import sys; sys.stderr.write('boom'); sys.exit(2)\"",
            tmp_path,
            15,
        )
    )
    assert fail_res.ok is False
    assert fail_res.returncode == 2
    assert "boom" in fail_res.output

    timeout_res = asyncio.run(
        run_verify_command(
            f"{sys.executable} -c \"import time; time.sleep(10)\"",
            tmp_path,
            5,
        )
    )
    assert timeout_res.ok is False
    assert timeout_res.timed_out is True
    assert "timed out" in timeout_res.output.lower()


def test_read_file_excerpt_modes(tmp_path: Path) -> None:
    full_file = tmp_path / "short.log"
    full_file.write_text("line1\nline2\n", encoding="utf-8")
    text, meta = read_file_excerpt(str(full_file), max_chars=2000)
    assert text == "line1\nline2\n"
    assert meta["truncated"] is False
    assert meta["mode"] == "full"
    assert meta["total_lines"] == 2

    long_file = tmp_path / "long.log"
    body = "HEAD_MARKER\n" + ("x" * 2500) + "\nTAIL_MARKER\n"
    long_file.write_text(body, encoding="utf-8")
    ht_text, ht_meta = read_file_excerpt(str(long_file), max_chars=1000, tail_mode=False)
    assert ht_meta["truncated"] is True
    assert ht_meta["mode"] == "head_tail"
    assert "HEAD_MARKER" in ht_text
    assert "TAIL_MARKER" in ht_text

    tail_text, tail_meta = read_file_excerpt(str(long_file), max_chars=1000, tail_mode=True)
    assert tail_meta["truncated"] is True
    assert tail_meta["mode"] == "tail"
    assert "HEAD_MARKER" not in tail_text
    assert "TAIL_MARKER" in tail_text

    bin_file = tmp_path / "data.bin"
    bin_file.write_bytes(b"abc\x00def")
    with pytest.raises(ValueError, match="Binary file"):
        read_file_excerpt(str(bin_file))

    with pytest.raises(FileNotFoundError):
        read_file_excerpt(str(tmp_path / "nope.log"))


def test_generate_code_local_self_repair_loop(tmp_path: Path) -> None:
    class FakeEngine:
        def __init__(self) -> None:
            self.calls = 0
            self.seen_messages: list[list[dict[str, str]]] = []

        async def generate(self, messages, **kwargs) -> GenerationResult:
            self.calls += 1
            self.seen_messages.append(messages)
            if self.calls == 1:
                text = "```python\ndef add(a, b)\n    return a + b\n```"
            else:
                text = "```python\ndef add(a, b):\n    return a + b\n```"
            return GenerationResult(
                text=text,
                reasoning="",
                model="fake-qwen",
                variant="ud_q5_k_m",
                stats={"tokens": 12, "tok_s": 50.0, "ttft_ms": 10.0, "context_used": 100},
                elapsed_s=0.1,
            )

    fake = FakeEngine()
    out_file = tmp_path / "math_helper.py"
    summary = asyncio.run(
        _generate_code_impl(
            fake,  # type: ignore[arg-type]
            task="Write add(a, b)",
            language="python",
            output_path=str(out_file),
            verify_cmd=f"{sys.executable} -m py_compile {out_file.name}",
            max_retries=1,
            context=4096,
        )
    )
    assert fake.calls == 2
    assert "Verify: PASSED (attempt 2/2" in summary
    assert "SyntaxError" in fake.seen_messages[1][-1]["content"]
    assert "root cause" in fake.seen_messages[1][-1]["content"]
    assert "def add(a, b):" in out_file.read_text(encoding="utf-8")


def test_install_and_uninstall_mcp_config(tmp_path: Path) -> None:
    cfg = tmp_path / "mcp_config.json"
    cfg.write_text(
        json.dumps({"mcpServers": {"other": {"command": "echo", "args": ["hi"]}}}),
        encoding="utf-8",
    )

    written = install_mcp_config(cfg, command="/fake/python", idle_unload_secs=180)
    assert written == cfg.resolve()
    data = json.loads(cfg.read_text(encoding="utf-8"))
    assert "other" in data["mcpServers"]
    assert data["mcpServers"]["localmaxxer"] == {
        "command": "/fake/python",
        "args": ["-m", "localmaxxer_mcp.server"],
        "env": {"LMX_IDLE_UNLOAD_SECS": "180"},
    }

    assert uninstall_mcp_config(cfg) is True
    after = json.loads(cfg.read_text(encoding="utf-8"))
    assert "localmaxxer" not in after["mcpServers"]
    assert "other" in after["mcpServers"]
    assert uninstall_mcp_config(cfg) is False


def _extract_text(result) -> str:
    return "\n".join(
        block.text for block in result.content if getattr(block, "type", None) == "text"
    )


@pytest.mark.skipif(
    os.environ.get("LMX_RUN_INTEGRATION") != "1",
    reason="Set LMX_RUN_INTEGRATION=1 to run live lmx-engine MCP integration test",
)
def test_integration_mcp_stdio_end_to_end(tmp_path: Path) -> None:
    async def _run() -> None:
        venv_python = PROJECT_ROOT / ".venv" / "Scripts" / "python.exe"
        command = str(venv_python if venv_python.is_file() else sys.executable)
        params = StdioServerParameters(
            command=command,
            args=["-m", "localmaxxer_mcp.server"],
            env={**os.environ, "LMX_IDLE_UNLOAD_SECS": "300"},
        )

        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write) as session:
                init_res = await session.initialize()
                assert init_res.serverInfo.name == "localmaxxer"

                tools_res = await session.list_tools()
                tool_names = sorted(t.name for t in tools_res.tools)
                print("\n[integration] tools:", tool_names)
                assert tool_names == [
                    "localmaxxer_chat",
                    "localmaxxer_generate_code",
                    "localmaxxer_load_model",
                    "localmaxxer_status",
                    "localmaxxer_summarize_file",
                    "localmaxxer_unload_model",
                ]
                # Ensure FastMCP Context is injected and hidden from client schemas.
                for tool in tools_res.tools:
                    assert "ctx" not in (tool.inputSchema.get("properties") or {})
                gen_tool = next(t for t in tools_res.tools if t.name == "localmaxxer_generate_code")
                gen_props = gen_tool.inputSchema.get("properties") or {}
                for required_prop in (
                    "apply_guidelines",
                    "output_path",
                    "overwrite",
                    "source_path",
                    "verify_cmd",
                    "verify_cwd",
                    "max_retries",
                    "verify_timeout_secs",
                ):
                    assert required_prop in gen_props

                status_res = await session.call_tool("localmaxxer_status", {})
                status_text = _extract_text(status_res)
                print("\n[integration] status:\n", status_text)
                status = json.loads(status_text)
                assert status["running"] is True
                assert "qwen4-35b-a3b" in status["downloaded"]
                assert status["coding_guidelines"]["loaded"] is True
                assert status["coding_guidelines"]["chars"] > 100

                out_file = (tmp_path / "palindrome.py").resolve()
                checker = (tmp_path / "check_palindrome.py").resolve()
                checker.write_text(
                    "import runpy\n"
                    f"ns = runpy.run_path(r'{out_file}')\n"
                    "assert ns['is_palindrome']('A man, a plan, a canal: Panama') is True\n"
                    "assert ns['is_palindrome']('hello') is False\n"
                    "print('PALINDROME_CHECK_OK')\n",
                    encoding="utf-8",
                )
                gen_res = await session.call_tool(
                    "localmaxxer_generate_code",
                    {
                        "task": "Write a concise Python function `is_palindrome(text: str) -> bool` that ignores case and non-alphanumeric characters.",
                        "language": "python",
                        "output_path": str(out_file),
                        "verify_cmd": f'"{command}" {checker.name}',
                        "verify_cwd": str(tmp_path),
                        "max_retries": 1,
                        "context": 4096,
                        "max_tokens": 256,
                        "thinking": False,
                        "timeout_secs": 180,
                    },
                )
                gen_text = _extract_text(gen_res)
                print("\n[integration] generate_code summary:\n", gen_text)
                assert "Wrote " in gen_text
                assert str(out_file) in gen_text
                assert "Verify: PASSED" in gen_text
                assert "[localmaxxer]" in gen_text
                # Must NOT echo generated code back into chat context.
                assert "def is_palindrome" not in gen_text

                disk_code = out_file.read_text(encoding="utf-8")
                print("\n[integration] written file:\n", disk_code)
                assert "def is_palindrome" in disk_code

                # Summarize synthetic log locally without flooding cloud context.
                log_file = (tmp_path / "sample.log").resolve()
                log_lines = [
                    f"2026-12-30 15:00:{i % 60:02d} INFO Worker heartbeat ok id={i}"
                    for i in range(80)
                ]
                log_lines.append(
                    "2026-12-30 15:02:01 ERROR DatabaseConnectionError: connection refused on port 5432"
                )
                log_lines.append("2026-12-30 15:02:02 INFO Retry scheduled in 10s")
                log_file.write_text("\n".join(log_lines) + "\n", encoding="utf-8")

                sum_res = await session.call_tool(
                    "localmaxxer_summarize_file",
                    {
                        "file_path": str(log_file),
                        "focus": "Identify the root error and port number",
                        "tail_mode": True,
                        "context": 4096,
                        "max_tokens": 192,
                        "timeout_secs": 180,
                    },
                )
                sum_text = _extract_text(sum_res)
                print("\n[integration] summarize_file output:\n", sum_text)
                assert "5432" in sum_text
                assert "[localmaxxer]" in sum_text

                # Overwrite guard must fail fast without touching the existing file.
                guard_res = await session.call_tool(
                    "localmaxxer_generate_code",
                    {
                        "task": "Overwrite attempt",
                        "language": "python",
                        "output_path": str(out_file),
                        "overwrite": False,
                        "context": 4096,
                        "max_tokens": 64,
                    },
                )
                guard_text = _extract_text(guard_res)
                print("\n[integration] overwrite guard:\n", guard_text)
                assert guard_res.isError is True or "overwrite" in guard_text.lower() or "exist" in guard_text.lower()
                assert out_file.read_text(encoding="utf-8") == disk_code

                unload_res = await session.call_tool("localmaxxer_unload_model", {})
                unload_text = _extract_text(unload_res)
                print("\n[integration] unload:\n", unload_text)
                unload_state = json.loads(unload_text)
                assert unload_state["loaded"] is False

    asyncio.run(_run())
