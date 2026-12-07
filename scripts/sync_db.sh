#!/usr/bin/env bash
# sync_db.sh — Transfer the Qdrant DB from PC to Macbook
#
# Usage:
#   ./scripts/sync_db.sh user@macbook.local
#   ./scripts/sync_db.sh user@macbook ~/custom/path
#
# This script uses rsync over SSH. Both machines need:
#   - SSH access configured (ideally with key auth)
#   - rsync installed (macOS has it by default; Windows needs WSL or Git Bash)
#
# Run this on the PC after building/updating the index.

set -euo pipefail

# ---- Configuration ----
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

# Source: local Qdrant storage
LOCAL_DB="${PROJECT_ROOT}/qdrant_storage/"

# Target: Macbook SSH destination
REMOTE_TARGET="${1:-}"
REMOTE_PATH="${2:-~/zotero-rag-mcp/qdrant_storage/}"

# ---- Validation ----
if [ -z "$REMOTE_TARGET" ]; then
    echo "Usage: $0 user@macbook-ip [remote_path]"
    echo ""
    echo "Examples:"
    echo "  $0 user@macbook.local"
    echo "  $0 user@macbook.local ~/projects/zotero-rag-mcp/qdrant_storage/"
    echo ""
    echo "Tip: Set up SSH key auth to avoid typing your password:"
    echo "  ssh-copy-id user@macbook.local"
    exit 1
fi

if [ ! -d "$LOCAL_DB" ]; then
    echo "Error: Qdrant DB not found at $LOCAL_DB"
    echo "Run 'python -m indexer.build_index' first."
    exit 1
fi

# ---- Sync ----
DB_SIZE=$(du -sh "$LOCAL_DB" | cut -f1)
echo "Syncing Qdrant DB ($DB_SIZE) to $REMOTE_TARGET:$REMOTE_PATH..."
echo ""

rsync -avz --progress --delete \
    "$LOCAL_DB" \
    "${REMOTE_TARGET}:${REMOTE_PATH}"

echo ""
echo "Done! DB synced to $REMOTE_TARGET:$REMOTE_PATH"
echo ""
echo "On the Macbook, verify with:"
echo "  cd ~/zotero-rag-mcp && python -m scripts.stats"
