# Shared by the nova/*.sh wrappers. PATHS picks the path config (default: GPU server layout).
#   PATHS=configs/paths/local.yaml nova/run.sh
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
PROJECT_ROOT="$( cd "$SCRIPT_DIR/.." && pwd )"
PATHS="${PATHS:-configs/paths/server.yaml}"
cd "$PROJECT_ROOT"
