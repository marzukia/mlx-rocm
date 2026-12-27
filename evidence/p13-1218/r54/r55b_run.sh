#!/bin/bash
# R55b: mistral-7b only, one face per session, paired arms, three 90-second attempts.
set -u
export R54_FACES=mistral-7b
export ATTEMPT_BOUND=90
export MAX_ATTEMPTS=3
export R54_BASE_PREFIX=/var/tmp/r55b
exec bash "$R54_REPO/evidence/p13-1218/r54/r54_run.sh"
