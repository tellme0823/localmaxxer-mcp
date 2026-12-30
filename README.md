# localmaxxer-mcp

Python FastMCP server bridging Antigravity (or any MCP client) to **LocalMaxxer**'s native `lmx-engine.exe` binary IPC over `stdin`/`stdout`. Offload scoped coding tasks, local test/repair loops, and large log summarization to your local GPU while keeping architecture and final senior review on your cloud model.

---

## Quick Install (1 Command)

> **Prerequisites:** [LocalMaxxer](https://github.com/LocalMaxxer/LocalMaxxer) installed with at least one downloaded model (e.g. `qwen4-35b-a3b`). You do **not** need to keep the LocalMaxxer desktop app open.

### Option 1 — Windows PowerShell (installs `uv` if missing + installs & registers Antigravity MCP)

```powershell
irm https://raw.githubusercontent.com/tellme0823/localmaxxer-mcp/main/install.ps1 | iex
```

### Option 2 — Already have `uv` (Windows / cross-platform)

```bash
uv tool install --force git+https://github.com/tellme0823/localmaxxer-mcp && localmaxxer-mcp install
```

*(On Windows PowerShell 5.1, replace `&&` with `;`.)*

### Option 3 — Zero-install `uvx` config (paste into `~/.gemini/config/mcp_config.json`)

```json
{
  "mcpServers": {
    "localmaxxer": {
      "command": "uvx",
      "args": [
        "--from",
        "git+https://github.com/tellme0823/localmaxxer-mcp",
        "localmaxxer-mcp"
      ],
      "env": {
        "LMX_IDLE_UNLOAD_SECS": "300"
      }
    }
  }
}
```

To unregister later: `localmaxxer-mcp uninstall`.

---

## Estimated Cloud Credit / Token Savings

A naive MCP wrapper that returns code back into chat saves very little (**~0%–10% net credits**) because the cloud agent still has to re-emit the entire file into `write_file` (the most expensive output tokens).

`localmaxxer-mcp` eliminates that bottleneck with four mechanisms:
1. **Direct-to-disk I/O (`output_path` + `source_path`)**: writes generated code straight to disk and returns only a ~60-token summary — your cloud model reviews via `read_file` and applies small surgical `edit_file` tweaks only if needed.
2. **Local self-check & repair (`verify_cmd`)**: runs a fast check (`py_compile`, `pytest`, `tsc --noEmit`) locally and auto-repairs syntax/test failures on the warm local model before returning to the cloud.
3. **Anti-bloat guardrails (`apply_guidelines=True`)**: injects Karpathy Guidelines + correctness guardrails by default to prevent speculative abstractions and common edge-case bugs.
4. **Local log/doc distillation (`localmaxxer_summarize_file`)**: summarizes huge logs or docs from disk locally instead of flooding cloud input context.

| Project Type | Estimated Credits Saved (MCP alone) | Combined with `/compact` / milestone chats |
| :--- | :---: | :---: |
| **Python / Web / Backend API / CLI apps** | **~30% – 45%** | **~45% – 60%** |
| **Mixed embedded + Web UI / scripts** *(e.g. ESP32 + dashboard)* | **~22% – 35%** | **~35% – 50%** |
| **Niche / visual-heavy domains** *(e.g. Garmin Monkey C watchfaces)* | **~10% – 18%** *(XML, build scripts, math helpers, logs)* | **~25% – 35%** |

Because the cloud agent still owns architecture, `read_file` review, and final verification, output quality stays at frontier-model level while local hardware absorbs the heavy boilerplate and log noise.

---

## Architecture

```text
Antigravity (MCP client)
   ↕ stdio JSON-RPC
localmaxxer-mcp (Python FastMCP server)
   ↕ 4-byte LE length-prefixed JSON IPC
lmx-engine.exe serve --parent-pid <pid>
   ↕ Vulkan GPU + RAM MoE experts
Local model (e.g. Qwen4 35B-A3B UD-Q5_K_M + Turbo DFlash2)
```

- **Lazy startup**: `lmx-engine.exe` is only spawned on the first tool call (0 RAM / 0 VRAM when idle).
- **Idle auto-unload**: frees VRAM/RAM automatically after `LMX_IDLE_UNLOAD_SECS` (default `300`s).
- **Clean stdio**: all Python logs go strictly to `stderr`; `stdout` is reserved for MCP JSON-RPC.

---

## Tools (6)

- `localmaxxer_generate_code` — scoped code generation with `karpathy-guidelines` + correctness guardrails (`apply_guidelines=True`), optional direct file I/O (`output_path`, `overwrite`, `source_path`), and optional local self-check & repair loop (`verify_cmd`, `verify_cwd`, `max_retries`, `verify_timeout_secs`).
- `localmaxxer_summarize_file` — distill large logs, build outputs, or docs directly from disk (`max_input_chars`, `tail_mode`, `focus`) without flooding cloud input context.
- `localmaxxer_chat` — general text/drafting tasks (unit tests, docstrings, SQL, regex, summaries).
- `localmaxxer_status` — engine health, downloaded models & variants, loaded state, live RAM/VRAM, guidelines status, GUI contention warning, and recent logs.
- `localmaxxer_load_model` — pre-load a model into VRAM/RAM before a multi-file batch.
- `localmaxxer_unload_model` — immediately offload the model to free VRAM/RAM.

---

## Environment Variables

| Variable | Default | Description |
| :--- | :--- | :--- |
| `LMX_ENGINE` | `%LOCALAPPDATA%\Programs\LocalMaxxer\resources\engine\lmx-engine.exe` | Path to `lmx-engine.exe` |
| `LMX_MODELS` | `modelsDir` from `%APPDATA%\LocalMaxxer\settings.json`, or `%LOCALAPPDATA%\LocalMaxxer\models` | Models root folder |
| `LMX_IDLE_UNLOAD_SECS` | `300` | Auto-unload idle model timeout (seconds) |
| `LMX_GUIDELINES_PATH` | `~/.gemini/config/skills/karpathy-guidelines/SKILL.md` | Coding guidelines markdown injected when `apply_guidelines=True`; set to `none`/`off` to disable |
| `LMX_NOPIPE` | unset | Set to `1` to disable `LMX_ALLCORES=1` |
| `LMX_DEBUG` | unset | Set to `1` to log IPC/engine messages to `stderr` |

## VRAM Tip

On an 8 GB GPU (such as RTX 3050 8 GB), avoid keeping a heavy model loaded in the **LocalMaxxer desktop GUI** and via **MCP** at the same time. `localmaxxer_status` checks for another `lmx-engine.exe` instance using >500 MB RAM and warns when contention is likely.

## Testing

```powershell
# Fast unit tests
uv run pytest -v

# Live end-to-end MCP stdio integration test (loads real local model and unloads cleanly)
$env:LMX_RUN_INTEGRATION="1"; uv run pytest -v -s -k integration
```
