#!/bin/bash
set -u
cd $HOME/r74b-attempt1
export R74_ATTEMPT_DIR=$HOME/r74b-attempt1
export R74_VENV=$HOME/r74-attempt2/venv
bash ./r74_build.sh && bash ./r74_gpu.sh
