$ErrorActionPreference = "Stop"
$agentPython = Join-Path $PSScriptRoot ".mcp\Scripts\python.exe"
if (!(Test-Path -LiteralPath $agentPython)) {
    python -m venv (Join-Path $PSScriptRoot ".mcp")
    if ($LASTEXITCODE) { throw "Could not create agent environment" }
}
& $agentPython -m pip install "mcp==1.30.0"
if ($LASTEXITCODE) { throw "MCP install failed" }
New-Item -ItemType Directory -Path (Join-Path $PSScriptRoot "inputs") -Force | Out-Null
$config = @{mcpServers=@{"drawgrad-3d"=@{command=$agentPython;args=@((Join-Path $PSScriptRoot "agent.py"))}}}
$file = Join-Path $PSScriptRoot "agent-config.json"
[IO.File]::WriteAllText($file, ($config | ConvertTo-Json -Depth 6))
Write-Host "Merge $file into your host's MCP settings. Engine setup is separate."
