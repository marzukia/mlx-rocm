#!/usr/bin/env python3
"""R266 probe: execute the tracked R264 reading-board wrapper."""

import runpy
from pathlib import Path

runpy.run_path(str(Path(__file__).with_name("r264_probe.py")), run_name="__main__")
