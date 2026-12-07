#!/usr/bin/env bash
# Copy a Qdrant store between local directories or SSH endpoints.
#   bash scripts/sync_db.sh ./qdrant_storage /backup/my-store
#   bash scripts/sync_db.sh 'user@host:~/stores/papers' ./qdrant_storage
#   bash scripts/sync_db.sh ./qdrant_storage 'user@host:~/stores/papers'
# SSH uses the updated project installation at both ends. If needed, set
# ZOTERORAG_REMOTE_PYTHON to the remote environment's Python command.
# Use a dedicated store directory as the destination. Its contents are replaced
# after a full snapshot has been staged on disk.
set -euo pipefail

root="$(cd "$(dirname "$0")/.." && pwd)"
# Support the original upload form: user@host [remote_path].
if [[ $# -ge 1 && $# -le 2 && "$1" =~ ^[[:alnum:]._-]+@[[:alnum:]._-]+$ ]]; then
    set -- "$root/qdrant_storage" "$1:${2:-~/zotero-rag-mcp/qdrant_storage}"
fi

environment="${VIRTUAL_ENV:-$root/.venv}"
if [[ -x "$environment/bin/python" ]]; then
    python="$environment/bin/python"
elif [[ -x "$environment/Scripts/python.exe" ]]; then
    python="$environment/Scripts/python.exe"
else
    python=python
fi
exec "$python" "$root/scripts/sync_db.py" "$@"
