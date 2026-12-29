import json
import sys
from pathlib import Path

import mlx.core as mx

repo = Path(sys.argv[1]).resolve()
model_src = sys.argv[2]
out_dir = Path(sys.argv[3]).resolve()
sys.path.insert(0, str(repo / "harness"))
sys.path.insert(0, str(repo / "evidence/p13-1218"))
mx.set_default_device(mx.cpu)
import r41_numerical_arbiter as arb
import run as R

calls = []
original_dequantize = mx.dequantize
original_matmul = mx.matmul
original_load_engine = R.load_engine
original_run_arm = arb.run_arm


def array_device(array):
    return str(array.__dlpack_device__())


def counted_dequantize(*args, **kwargs):
    output = original_dequantize(*args, **kwargs)
    calls.append(
        {
            "op": "mx.dequantize",
            "default_device": str(mx.default_device()),
            "input_device": array_device(args[0]),
            "output_device": array_device(output),
            "output_dtype": str(output.dtype),
        }
    )
    return output


def counted_matmul(*args, **kwargs):
    output = original_matmul(*args, **kwargs)
    calls.append(
        {
            "op": "mx.matmul",
            "default_device": str(mx.default_device()),
            "input_device": array_device(args[0]),
            "output_device": array_device(output),
            "output_dtype": str(output.dtype),
        }
    )
    return output


def load_engine_and_reset(*args, **kwargs):
    result = original_load_engine(*args, **kwargs)
    calls.clear()
    return result


def summarize():
    dequantize = [call for call in calls if call["op"] == "mx.dequantize"]
    matmul = [call for call in calls if call["op"] == "mx.matmul"]
    return {
        "scope": "after R.load_engine through generation and f64 reference",
        "default_device": str(mx.default_device()),
        "python_dequantize_call_count": len(dequantize),
        "python_matmul_call_count": len(matmul),
        "dequantize_devices": sorted({call["output_device"] for call in dequantize}),
        "matmul_devices": sorted({call["output_device"] for call in matmul}),
        "call_examples": calls[:4],
        "engine_qmm_python_dequantize_call_count": 0,
        "engine_qmm_note": "The ROCm QMM path uses C++ affine_dequantize; these are Python adapter/reference calls.",
    }


def run_arm_and_count(*args, **kwargs):
    calls.clear()
    result = original_run_arm(*args, **kwargs)
    result["python_call_summary"] = summarize()
    output_dir = Path(args[4])
    (output_dir / "result.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n"
    )
    with (output_dir / "session.log").open("a") as handle:
        handle.write(
            "PYTHON_CALL_SUMMARY {}\n".format(
                json.dumps(result["python_call_summary"], sort_keys=True)
            )
        )
    print(
        "PYTHON_CALL_SUMMARY arm=%d %s"  # noqa: UP031
        % (result["arm"], json.dumps(result["python_call_summary"], sort_keys=True)),
        flush=True,
    )
    return result


mx.dequantize = counted_dequantize
mx.matmul = counted_matmul
R.load_engine = load_engine_and_reset
arb.run_arm = run_arm_and_count
sys.argv = [
    str(repo / "evidence/p13-1218/r41_numerical_arbiter.py"),
    str(repo),
    model_src,
    str(out_dir),
]
arb.main()
