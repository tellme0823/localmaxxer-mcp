# localmaxxer-mcp

Python 3.13 + `uv` FastMCP stdio server bridging Antigravity to LocalMaxxer's native `lmx-engine.exe` binary IPC (`serve --parent-pid <pid>`) using 4-byte little-endian length-prefixed JSON frames.

## Module Map
- `src/localmaxxer_mcp/engine.py` — async IPC client (`encode_frame`, `read_frame`, `TokenAccumulator`, `discover_local_models`, lazy start, idle auto-unload, GUI VRAM conflict check, cancel & recover).
- `src/localmaxxer_mcp/server.py` — FastMCP server exposing 6 tools (`localmaxxer_generate_code`, `localmaxxer_summarize_file`, `localmaxxer_chat`, `localmaxxer_status`, `localmaxxer_load_model`, `localmaxxer_unload_model`).
- `tests/test_engine_ipc.py` — 14 unit tests + 1 gated live end-to-end MCP stdio integration test (`LMX_RUN_INTEGRATION=1`).
- `pyproject.toml` — package metadata and dependencies.

## Hard Constraints & Verified Decisions
- **Pin `mcp>=1.9.0,<2`** (`mcp==1.30.0`): `mcp 2.x` removed `mcp.server.fastmcp.FastMCP` (renamed to `MCPServer`).
- **Keep `stdout` clean**: all Python logging goes strictly to `stderr`; `stdout` is reserved for MCP stdio JSON-RPC.
- **Windows `run_verify_command` safety**: MUST pass `stdin=asyncio.subprocess.DEVNULL` (prevents deadlocking on the live MCP stdio pipe) and use `taskkill /T /F /PID` on timeout so grandchild processes do not hold stdout/stderr pipes open.
- **`TokenAccumulator` semantics**: honor `redo` (replace output), `think` (separate reasoning buffer), and normal text.
- **Guidelines & Guardrails**: `localmaxxer_generate_code` injects `~/.gemini/config/skills/karpathy-guidelines/SKILL.md` + `Correctness Guardrails` by default (`apply_guidelines=True`); `verify_cmd` failure prompts include root-cause debugging guidance. Set `LMX_GUIDELINES_PATH=none` to disable.
- **Global registration**: registered in `~/.gemini/config/mcp_config.json` (via `localmaxxer-mcp install`). Do NOT duplicate `mcp_config.json` inside `~/.gemini/config/plugins/localmaxxer-delegate/`.
- **Hardware target**: 8 GB VRAM + 32 GB RAM (e.g. RTX 3050 8 GB), single model `qwen4-35b-a3b` (`ud_q5_k_m`, `turbo: true`), `LMX_IDLE_UNLOAD_SECS=300`. Do not load heavy models in both LocalMaxxer Desktop GUI and MCP simultaneously.

## Build & Test Commands
```powershell
uv sync
uv run pytest -v
$env:LMX_RUN_INTEGRATION="1"; uv run pytest -v -s -k integration
```
