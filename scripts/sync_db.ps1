# sync_db.ps1 — Transfer Qdrant DB from Windows PC to Macbook via SCP
#
# Usage (in PowerShell):
#   .\scripts\sync_db.ps1 -Target "user@macbook.local"
#   .\scripts\sync_db.ps1 -Target "user@macbook.local" -RemotePath "~/custom/path/"
#
# Requires: OpenSSH (built into Windows 10+)

param(
    [Parameter(Mandatory=$true)]
    [string]$Target,

    [string]$RemotePath = "~/zotero-rag-mcp/qdrant_storage/"
)

$ProjectRoot = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$LocalDB = Join-Path $ProjectRoot "qdrant_storage"

if (-not (Test-Path $LocalDB)) {
    Write-Error "Qdrant DB not found at $LocalDB. Run 'python -m indexer.build_index' first."
    exit 1
}

$Size = "{0:N1} MB" -f ((Get-ChildItem -Recurse $LocalDB | Measure-Object -Property Length -Sum).Sum / 1MB)
Write-Host "Syncing Qdrant DB ($Size) to ${Target}:${RemotePath}..." -ForegroundColor Cyan

# Create remote directory
ssh $Target "mkdir -p $RemotePath"

# SCP the entire directory (recursive, preserving structure)
scp -r "$LocalDB\*" "${Target}:${RemotePath}"

Write-Host "`nDone! DB synced to ${Target}:${RemotePath}" -ForegroundColor Green
Write-Host "On the Macbook, verify with: cd ~/zotero-rag-mcp && python -m scripts.stats"
