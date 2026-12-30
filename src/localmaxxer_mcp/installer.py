"""CLI installer/uninstaller for registering localmaxxer-mcp in Antigravity."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from .engine import resolve_engine_path

DEFAULT_MCP_CONFIG = Path.home() / ".gemini" / "config" / "mcp_config.json"


def install_mcp_config(
    config_path: Path | None = None,
    *,
    command: str | None = None,
    args: list[str] | None = None,
    idle_unload_secs: int = 300,
) -> Path:
    """Register or update the `localmaxxer` server entry in mcp_config.json."""
    target = (config_path or DEFAULT_MCP_CONFIG).expanduser().resolve()
    data: dict[str, Any] = {}
    if target.is_file():
        raw = target.read_text(encoding="utf-8-sig").strip()
        if raw:
            loaded = json.loads(raw)
            if not isinstance(loaded, dict):
                raise ValueError(f"Expected JSON object in {target}")
            data = loaded

    servers = data.get("mcpServers")
    if not isinstance(servers, dict):
        servers = {}
        data["mcpServers"] = servers

    servers["localmaxxer"] = {
        "command": command or sys.executable,
        "args": args if args is not None else ["-m", "localmaxxer_mcp.server"],
        "env": {
            "LMX_IDLE_UNLOAD_SECS": str(int(idle_unload_secs)),
        },
    }

    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(data, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return target


def uninstall_mcp_config(config_path: Path | None = None) -> bool:
    """Remove the `localmaxxer` server entry from mcp_config.json if present."""
    target = (config_path or DEFAULT_MCP_CONFIG).expanduser().resolve()
    if not target.is_file():
        return False
    raw = target.read_text(encoding="utf-8-sig").strip()
    if not raw:
        return False
    data = json.loads(raw)
    servers = data.get("mcpServers") if isinstance(data, dict) else None
    if not isinstance(servers, dict) or "localmaxxer" not in servers:
        return False

    del servers["localmaxxer"]
    target.write_text(
        json.dumps(data, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return True


def run_cli(argv: list[str]) -> int:
    """Handle `localmaxxer-mcp install | uninstall | --help` CLI subcommands."""
    parser = argparse.ArgumentParser(
        prog="localmaxxer-mcp",
        description="FastMCP stdio server for LocalMaxxer lmx-engine IPC. Run without arguments to start the MCP stdio server.",
    )
    sub = parser.add_subparsers(dest="subcommand")

    p_install = sub.add_parser(
        "install", help="Register localmaxxer in Antigravity's mcp_config.json"
    )
    p_install.add_argument(
        "--config",
        type=Path,
        default=None,
        help=f"Custom mcp_config.json path (default: {DEFAULT_MCP_CONFIG})",
    )
    p_install.add_argument(
        "--idle-secs",
        type=int,
        default=300,
        help="Auto-unload idle model timeout in seconds (default: 300)",
    )

    p_uninstall = sub.add_parser(
        "uninstall", help="Remove localmaxxer from mcp_config.json"
    )
    p_uninstall.add_argument(
        "--config",
        type=Path,
        default=None,
        help=f"Custom mcp_config.json path (default: {DEFAULT_MCP_CONFIG})",
    )

    ns = parser.parse_args(argv)
    if ns.subcommand == "install":
        target = install_mcp_config(ns.config, idle_unload_secs=ns.idle_secs)
        engine = resolve_engine_path()
        print(f"Registered 'localmaxxer' MCP server in: {target}")
        if engine.is_file():
            print(f"Detected lmx-engine at: {engine}")
        else:
            print(
                f"Note: lmx-engine was not found at default path ({engine}). "
                "Install LocalMaxxer or set LMX_ENGINE in mcp_config.json."
            )
        print("Next: refresh MCP Servers (or open a new chat) in Antigravity.")
        return 0

    if ns.subcommand == "uninstall":
        removed = uninstall_mcp_config(ns.config)
        target = (ns.config or DEFAULT_MCP_CONFIG).expanduser().resolve()
        if removed:
            print(f"Removed 'localmaxxer' MCP server from: {target}")
        else:
            print(f"No 'localmaxxer' entry found in: {target}")
        return 0

    parser.print_help()
    return 0
