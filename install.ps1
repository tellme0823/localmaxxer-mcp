# One-line installer for localmaxxer-mcp on Windows PowerShell:
#   irm https://raw.githubusercontent.com/tellme0823/localmaxxer-mcp/main/install.ps1 | iex

$ErrorActionPreference = "Stop"

if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    Write-Host "Installing uv..." -ForegroundColor Cyan
    Invoke-RestMethod https://astral.sh/uv/install.ps1 | Invoke-Expression
    $uvBin = Join-Path $env:USERPROFILE ".local\bin"
    if (Test-Path $uvBin) {
        $env:PATH = "$uvBin;$env:PATH"
    }
}

Write-Host "Installing localmaxxer-mcp from GitHub..." -ForegroundColor Cyan
uv tool install --force git+https://github.com/tellme0823/localmaxxer-mcp

$cli = Get-Command localmaxxer-mcp -ErrorAction SilentlyContinue
if ($cli) {
    & $cli.Source install
} else {
    $fallback = Join-Path $env:USERPROFILE ".local\bin\localmaxxer-mcp.exe"
    if (-not (Test-Path $fallback)) {
        throw "localmaxxer-mcp executable not found after install."
    }
    & $fallback install
}

Write-Host "Done! Refresh MCP Servers (or start a new chat) in Antigravity." -ForegroundColor Green
