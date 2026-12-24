#!/bin/bash
set -uo pipefail
export REPO=/var/tmp/r269-live-39610a54
export OUT=/var/tmp/r296-attempt2-20261224
export RECORD_HEAD=5a09730b485564f4b4665a55fd24efdfc119e897
export BOX_NAME=<HOST>
export P13_PYROOT=/var/tmp/r269-live-39610a54
export PR_PYROOT=/var/tmp/r294-lane/python
export DEP_PYROOT=/var/tmp/r294-python
export HARD_STOP=150
export PORT=59998
SCRIPT_DIR=/var/tmp/r296-scripts-5a09730b
"$SCRIPT_DIR/r296_run.sh"
rc=$?
printf '%s\n' "$rc" > /var/tmp/r296-launch-5a09730b/exit.rc
exit "$rc"
