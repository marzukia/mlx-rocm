import ctypes
import json
import time
from pathlib import Path

OUT = Path("<HOME>/r40z-c-session2")
RESULTS = OUT / "results"
RESULTS.mkdir(parents=True, exist_ok=True)
WHEEL = "<HOME>/r40y-acc-target2/mlx/lib/libmlx.so"
wheel_handle = ctypes.CDLL(WHEEL, mode=ctypes.RTLD_GLOBAL)
hip = ctypes.CDLL("libamdhip64.so.7")
hip.hipMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
hip.hipMalloc.restype = ctypes.c_int
hip.hipFree.argtypes = [ctypes.c_void_p]
hip.hipFree.restype = ctypes.c_int
hip.hipMemsetAsync.argtypes = [
    ctypes.c_void_p,
    ctypes.c_int,
    ctypes.c_size_t,
    ctypes.c_void_p,
]
hip.hipMemsetAsync.restype = ctypes.c_int
hip.hipMemcpyAsync.argtypes = [
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_size_t,
    ctypes.c_int,
    ctypes.c_void_p,
]
hip.hipMemcpyAsync.restype = ctypes.c_int
hip.hipMemcpy.argtypes = [
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_size_t,
    ctypes.c_int,
]
hip.hipMemcpy.restype = ctypes.c_int
hip.hipStreamSynchronize.argtypes = [ctypes.c_void_p]
hip.hipStreamSynchronize.restype = ctypes.c_int
hip.hipStreamCreate.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
hip.hipStreamCreate.restype = ctypes.c_int
hip.hipStreamDestroy.argtypes = [ctypes.c_void_p]
hip.hipStreamDestroy.restype = ctypes.c_int
hip.hipDeviceGetAttribute.argtypes = [
    ctypes.POINTER(ctypes.c_int),
    ctypes.c_int,
    ctypes.c_int,
]
hip.hipDeviceGetAttribute.restype = ctypes.c_int
hip.hipGetErrorString.argtypes = [ctypes.c_int]
hip.hipGetErrorString.restype = ctypes.c_char_p


def check(rc, label):
    if rc != 0:
        raise RuntimeError(
            f"{label}: rc={rc} message={hip.hipGetErrorString(rc).decode()}"
        )


def attribute(number):
    value = ctypes.c_int(-1)
    check(
        hip.hipDeviceGetAttribute(ctypes.byref(value), number, 0),
        f"hipDeviceGetAttribute({number})",
    )
    return value.value


def allocate(size):
    pointer = ctypes.c_void_p()
    check(hip.hipMalloc(ctypes.byref(pointer), size), f"hipMalloc({size})")
    return pointer


def release(pointer):
    if pointer is not None:
        check(hip.hipFree(pointer), "hipFree")


def fill(pointer, size, value):
    check(hip.hipMemsetAsync(pointer, value, size, None), "hipMemsetAsync")
    check(hip.hipStreamSynchronize(None), "fill_sync")


def read16(pointer):
    host = (ctypes.c_ubyte * 16)()
    check(hip.hipMemcpy(host, pointer, 16, 2), "host_readback")
    return list(host)


def single(gib):
    size = gib * 1024**3
    src = None
    dst = None
    try:
        src = allocate(size)
        dst = allocate(size)
        fill(src, size, 1)
        fill(dst, size, 0)
        start = time.perf_counter_ns()
        check(hip.hipMemcpyAsync(dst, src, size, 3, None), "hipMemcpyAsync")
        check(hip.hipStreamSynchronize(None), "copy_sync")
        observed = read16(dst)
        done = time.perf_counter_ns()
        wall = (done - start) / 1e9
        transferred = 2 * size
        return {
            "label": f"{gib}GiB",
            "status": "PASS" if all(v == 1 for v in observed) else "FAIL",
            "array_bytes": size,
            "transferred_bytes_read_plus_write": transferred,
            "wall_s": wall,
            "achieved_bandwidth_B_per_s": transferred / wall if wall else 0.0,
            "copy_verified": all(v == 1 for v in observed),
            "streams": 1,
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "label": f"{gib}GiB",
            "status": "OOM" if "hipMalloc" in str(exc) else "FAIL",
            "array_bytes": size,
            "error": str(exc),
            "streams": 1,
        }
    finally:
        release(dst)
        release(src)


def dual(gib=2):
    size = gib * 1024**3
    pointers = []
    streams = []
    try:
        for _ in range(2):
            src = allocate(size)
            dst = allocate(size)
            pointers.extend((src, dst))
            fill(src, size, 1)
            fill(dst, size, 0)
        for _ in range(2):
            stream = ctypes.c_void_p()
            check(hip.hipStreamCreate(ctypes.byref(stream)), "hipStreamCreate")
            streams.append(stream)
        start = time.perf_counter_ns()
        check(
            hip.hipMemcpyAsync(pointers[1], pointers[0], size, 3, streams[0]),
            "copy_stream_0",
        )
        check(
            hip.hipMemcpyAsync(pointers[3], pointers[2], size, 3, streams[1]),
            "copy_stream_1",
        )
        check(hip.hipStreamSynchronize(streams[0]), "sync_stream_0")
        check(hip.hipStreamSynchronize(streams[1]), "sync_stream_1")
        observed = read16(pointers[1]) + read16(pointers[3])
        done = time.perf_counter_ns()
        wall = (done - start) / 1e9
        transferred = 4 * size
        verified = all(v == 1 for v in observed)
        return {
            "label": "2GiB_x2_concurrent_streams",
            "status": "PASS" if verified else "FAIL",
            "array_bytes": 2 * size,
            "transferred_bytes_read_plus_write": transferred,
            "wall_s": wall,
            "achieved_bandwidth_B_per_s": transferred / wall if wall else 0.0,
            "copy_verified": verified,
            "streams": 2,
        }
    finally:
        for stream in streams:
            check(hip.hipStreamDestroy(stream), "hipStreamDestroy")
        for pointer in reversed(pointers):
            release(pointer)


def chunked(gib=8):
    size = gib * 1024**3
    half = size // 2
    buffer = None
    try:
        buffer = allocate(size)
        first = ctypes.c_void_p(buffer.value)
        second = ctypes.c_void_p(buffer.value + half)
        check(hip.hipMemsetAsync(first, 1, half, None), "chunk_first_fill")
        check(hip.hipMemsetAsync(second, 0, half, None), "chunk_second_fill")
        check(hip.hipStreamSynchronize(None), "chunk_fill_sync")
        walls = []
        verified = []
        for index in range(2):
            if index == 1:
                check(hip.hipMemsetAsync(first, 0, half, None), "chunk_reset")
                check(hip.hipStreamSynchronize(None), "chunk_reset_sync")
                src, dst = second, first
            else:
                src, dst = first, second
            start = time.perf_counter_ns()
            check(hip.hipMemcpyAsync(dst, src, half, 3, None), "chunk_copy")
            check(hip.hipStreamSynchronize(None), "chunk_copy_sync")
            observed = read16(dst)
            done = time.perf_counter_ns()
            walls.append((done - start) / 1e9)
            verified.append(all(value == 1 for value in observed))
        wall = sum(walls)
        transferred = 2 * size
        return {
            "label": "8GiB_chunked_fallback",
            "status": "PASS" if all(verified) and wall > 0 else "FAIL",
            "array_bytes": size,
            "copy_payload_bytes": size,
            "transferred_bytes_read_plus_write": transferred,
            "wall_s": wall,
            "copy_walls_s": walls,
            "achieved_bandwidth_B_per_s": transferred / wall if wall else 0.0,
            "copy_verified": all(verified),
            "streams": 1,
            "fallback_reason": "two 8 GiB allocations returned OOM; one 8 GiB allocation used two 4 GiB copies",
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "label": "8GiB_chunked_fallback",
            "status": "OOM" if "hipMalloc" in str(exc) else "FAIL",
            "array_bytes": size,
            "error": str(exc),
            "streams": 1,
        }
    finally:
        release(buffer)


def main():
    bus_width = attribute(59)
    memory_clock = attribute(60)
    provenance = {
        "source": "HIP_device_get_attribute",
        "attribute_ids": [59, 60],
        "memory_bus_width_bits": bus_width,
        "memory_clock_rate_khz": memory_clock,
        "memory_clock_mhz": memory_clock / 1000,
        "rocminfo_memory_fields": "unavailable",
        "rocm_smi_or_amd_smi": "unavailable",
    }
    print("R40Z-C-CARD " + json.dumps(provenance, sort_keys=True), flush=True)
    points = [chunked(8)]
    result = {
        "status": (
            "PASS" if all(point["status"] == "PASS" for point in points) else "FAIL"
        ),
        "wheel_md5": "2b522f6e106cea5048dfedd5ddbd97c8",
        "wheel_loaded": True,
        "vehicle": "HIP_device_to_device_memcpy_async",
        "profiler": "NONE",
        "cap_s": 120,
        "card_provenance": provenance,
        "points": points,
    }
    (RESULTS / "sweep.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n"
    )
    for point in points:
        print("R40Z-C-POINT " + json.dumps(point, sort_keys=True), flush=True)
    return 0 if result["status"] == "PASS" else 2


try:
    rc = main()
except Exception as exc:
    (RESULTS / "error.txt").write_text(f"{type(exc).__name__}: {exc}\n")
    raise
raise SystemExit(rc)
