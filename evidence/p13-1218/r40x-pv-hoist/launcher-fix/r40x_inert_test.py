import importlib.util
from pathlib import Path

TOOLS = Path("<HOME>/r40x-pv-hoist-tools")
spec = importlib.util.spec_from_file_location(
    "r40x_inert_test", TOOLS / "r40x_driver_attempt2.py"
)
d = importlib.util.module_from_spec(spec)
spec.loader.exec_module(d)
target = Path("<HOME>/r72-pr-target-20261221")
wheel = "637ff91e27b1ed966bec41335bd6e674"
flag = "MLX_ROCM_PV_HOIST"
capability = d.wheel_capability(target / "mlx/lib/libmlx.so", flag)
env = d.m.BASE_ENV.copy()
if capability:
    env[flag] = "1"
record = d.inspect_arm_env(env, target, wheel, "flag")
print(
    {
        "capability": capability,
        "actual": record.get("actual_mlx_rocm_vars"),
        "assertion": record.get("assertion"),
    }
)
assert capability is False
assert record["actual_mlx_rocm_vars"] == {}
assert record["assertion"] == "INERT_FLAG"
print("INERT_LAUNCHER_TEST_PASS")
