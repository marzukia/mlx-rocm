import fcntl
import os
import shutil
import signal
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "scripts"


def lock_is_free(path):
    with path.open("a+") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
        fcntl.flock(handle, fcntl.LOCK_UN)
        return True


class GpuLockReleaseTests(unittest.TestCase):
    def test_shell_owners_release_in_terminal_cleanup(self):
        owners = []
        for path in SCRIPTS.glob("*.sh"):
            text = path.read_text()
            if "flock -n 9" in text:
                owners.append(path.name)
                self.assertIn("flock -u 9", text, path.name)
        self.assertTrue(owners)

    def test_python_owners_unlock_before_terminal(self):
        owners = []
        for path in SCRIPTS.glob("*.py"):
            text = path.read_text()
            if "fcntl.flock" not in text:
                continue
            if "LOCK_HANDLE" not in text and "lock_fd" not in text:
                continue
            owners.append(path.name)
            unlock = text.rfind("fcntl.LOCK_UN")
            terminal = text.rfind("finish(rc)")
            if terminal < 0:
                terminal = text.rfind("driver.write_session(rc)")
            self.assertGreaterEqual(unlock, 0, path.name)
            self.assertGreaterEqual(terminal, 0, path.name)
            self.assertLess(unlock, terminal, path.name)
        self.assertTrue(owners)

    @unittest.skipUnless(shutil.which("flock"), "flock is required")
    def test_explicit_unlock_releases_inherited_descriptor(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            lock = root / "gpu.lock"
            pid_file = root / "child.pid"
            script = (
                'exec 9>>"$1"; flock -n 9; sleep 30 & '
                'printf "%s\\n" "$!" >"$2"; flock -u 9'
            )
            subprocess.run(
                ["bash", "-c", script, "_", str(lock), str(pid_file)],
                check=True,
                timeout=5,
            )
            child = int(pid_file.read_text())
            try:
                self.assertTrue(lock_is_free(lock))
            finally:
                os.kill(child, signal.SIGTERM)


if __name__ == "__main__":
    unittest.main()
