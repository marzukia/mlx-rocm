#!/bin/sh
set -eu
exec python3 "$(dirname "$0")/r178_analysis.py"
