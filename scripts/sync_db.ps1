# Copy a Qdrant store between local directories or SSH endpoints.
#   .\scripts\sync_db.ps1 -Source .\qdrant_storage -Destination D:\backup\papers
#   .\scripts\sync_db.ps1 -Source 'user@host:~/stores/papers' -Destination .\qdrant_storage
#   .\scripts\sync_db.ps1 -Source .\qdrant_storage -Destination 'user@host:~/stores/papers'
# SSH uses the updated project installation at both ends. If needed, set
# ZOTERORAG_REMOTE_PYTHON to the remote environment's Python command.
# Use a dedicated store directory as the destination. Its contents are replaced
# after a full snapshot has been staged on disk.
[CmdletBinding(DefaultParameterSetName='Paths')]
param(
    [Parameter(Mandatory, Position=0, ParameterSetName='Paths')][string]$Source,
    [Parameter(Mandatory, Position=1, ParameterSetName='Paths')][string]$Destination,
    [Parameter(Mandatory, ParameterSetName='Legacy')][string]$Target,
    [Parameter(ParameterSetName='Legacy')][string]$RemotePath = '~/zotero-rag-mcp/qdrant_storage'
)
$root = Split-Path -Parent $PSScriptRoot
if ($PSCmdlet.ParameterSetName -eq 'Legacy') {
    $Source = Join-Path $root 'qdrant_storage'
    $Destination = "${Target}:$RemotePath"
}
$environment = $env:VIRTUAL_ENV
if (-not $environment) { $environment = Join-Path $root '.venv' }
$python = Join-Path $environment 'Scripts/python.exe'
if (-not (Test-Path -LiteralPath $python)) { $python = Join-Path $environment 'bin/python' }
if (-not (Test-Path -LiteralPath $python)) { $python = 'python' }
& $python (Join-Path $PSScriptRoot 'sync_db.py') -- $Source $Destination
exit $LASTEXITCODE
