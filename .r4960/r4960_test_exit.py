"""Run quantized unittest methods without hanging ROCm interpreter teardown."""

import os
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "python" / "tests"))

import mlx_tests
import test_quantized


class ExitTestRunner(mlx_tests.MLXTestRunner):
    def runTests(self):
        unittest.TestProgram.runTests(self)
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0 if self.result.wasSuccessful() else 1)


if __name__ == "__main__":
    ExitTestRunner(module=test_quantized, argv=[sys.argv[0], *sys.argv[1:]])
