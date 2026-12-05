#!/bin/sh
# maya.sh - the name from before the rename to Mantissa, kept for a while so older scripts still work: runs ./mantissa.sh.
exec "$(dirname "$0")/mantissa.sh" "$@"
