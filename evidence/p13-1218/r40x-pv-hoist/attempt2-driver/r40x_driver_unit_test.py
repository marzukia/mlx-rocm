import importlib.util
import os
import shutil
import sys
from pathlib import Path

TOOLS = Path("<HOME>/r40x-pv-hoist-tools")
spec = importlib.util.spec_from_file_location(
    "r40x_attempt2_test", TOOLS / "r40x_driver_attempt2.py"
)
driver = importlib.util.module_from_spec(spec)
spec.loader.exec_module(driver)
test = Path("/var/tmp/r40x-driver-unit")
shutil.rmtree(test, ignore_errors=True)
(test / "results").mkdir(parents=True)
(test / "logs").mkdir(parents=True)
driver.OUT = test
driver.m.OUT = test
driver.m.DRIVER_LOG = test / "logs/driver.log"
driver.START_EPOCH = 1
driver.START_ISO = "test"
driver.CANDIDATE_MD5 = "NOT_BUILT"
driver.PHASE = "BUILD"
driver.BITWISE_PASS = "NOT_RUN"
driver.BITWISE_FAIL = "NOT_RUN"
driver.ROUTE_PASS = "NOT_RUN"
(test / "results/build.env").write_text(
    "build_rc=0\nlibrary_md5=01fc70ed03dabca54b333821ebd0f839\nrocm_symbol_count=45634\n"
)
driver.finish(1)
env = (test / "results/session.env").read_text()
assert "candidate_wheel_md5=01fc70ed03dabca54b333821ebd0f839" in env
assert "phase=POST_BUILD" in env
assert "bitwise_pass=NOT_RUN" in env
assert "bitwise_fail=NOT_RUN" in env
assert "route_pass=NOT_RUN" in env
print("STATE_TEST_PASS")
read_fd, write_fd = os.pipe()
os.close(read_fd)
saved_fd = os.dup(1)
saved_stream = sys.stdout
os.dup2(write_fd, 1)
os.close(write_fd)
try:
    driver.m.log("EPIPE-TEST")
except BrokenPipeError:
    raise AssertionError("logger did not catch BrokenPipeError")
finally:
    sys.stdout = saved_stream
    os.dup2(saved_fd, 1)
    os.close(saved_fd)
print("EPIPE_TEST_PASS")
shutil.rmtree(test, ignore_errors=True)
