#!/usr/bin/env python3
"""Build the zero-card R277 prior-build inventory from banked evidence."""

import csv
import hashlib
import json
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "evidence/p13-1218/r277-prior-build-inventory"
FIELDS = (
    "family",
    "structure",
    "source_commit",
    "wheel_md5",
    "launched",
    "paired_gain_ms",
    "conditions",
    "classification",
    "evidence",
)


def row(
    family,
    structure,
    source,
    wheel,
    launched,
    gain,
    conditions,
    classification,
    evidence,
):
    return {
        "family": family,
        "structure": structure,
        "source_commit": source,
        "wheel_md5": wheel,
        "launched": launched,
        "paired_gain_ms": gain,
        "conditions": conditions,
        "classification": classification,
        "evidence": evidence,
    }


ROWS = [
    row(
        "attention",
        "key-tile x2 / R12b",
        "2da4db5ab187d290235e3857d60bbc983bf02ed7",
        "76f3e7ceca3b34505ee8ae7c0783ab40",
        "YES",
        -2.710798871703446,
        "R12b clean four-round paired unprofiled phi4; attention 31.4839 versus 27.9881 ms; output pins pass",
        "built-negative",
        "evidence/p13-1218/r12b-r14-ruling/ruling.md",
    ),
    row(
        "attention",
        "serialized key128 layout / R14",
        "908667be1fb1e462603a52f73bd67b28c588745f",
        "e860c5c4cda7881fde2486aae7df9686",
        "YES",
        -4.245875286869705,
        "R14 clean four-round paired unprofiled phi4; attention 32.2026 versus 28.1049 ms",
        "built-negative",
        "evidence/p13-1218/r12b-r14-ruling/ruling.md",
    ),
    row(
        "attention",
        "M128 128-row re-tile / R18",
        "9cf796c6183ade7a3a3dc8a987bfa4a300d6bc8f",
        "504767f4496259539d95da3abd2f7612",
        "YES",
        -2.1617149468511343,
        "R18 older-wheel paired median; attention 32.6105 versus 27.7729 ms; layout and exactness pass",
        "built-negative",
        "evidence/p13-1218/r271-attention-lever/RULING-4413.md",
    ),
    row(
        "attention",
        "split-key x2 / R20b",
        "4b7792718429bc4ef74401b2fe5d59f95b37df39",
        "ed5542384ec81a51443acdc96ed73db0",
        "YES",
        1.319705042988062,
        "R20b paired median saving; wall bar false; split=2",
        "built-positive",
        "evidence/p13-1218/r20b-ruling/ruling.md",
    ),
    row(
        "attention",
        "split-key x4 / R20b",
        "4b7792718429bc4ef74401b2fe5d59f95b37df39",
        "ed5542384ec81a51443acdc96ed73db0",
        "YES",
        1.9120610086247325,
        "R20b paired median saving; wall bar false; split=4",
        "built-positive",
        "evidence/p13-1218/r20b-ruling/ruling.md",
    ),
    row(
        "attention",
        "register-resident score port / R37",
        "9ef251253ffb42bd22033c41cfca1efd49fdd78e",
        "626ab7a15edfd0e42482c35b4c64107a",
        "YES",
        -10.789184016175568,
        "R37 step B; churned state; not bit-exact; pooled matched gain",
        "built-negative",
        "evidence/p13-1218/r37-step-b/terminal.md",
    ),
    row(
        "attention",
        "S GEMM D-loop unroll / R40-v2",
        "38c5e1008189c281cd73e9cf6bc14a4d537adb01",
        "13c1b754a0fd6d7f36237f4529912d26",
        "YES",
        -5.177918472327292,
        "R40-v2 pooled all-rep gain; read-c non-outlier -0.6928 ms; exactness pass; churned state",
        "built-negative",
        "git:0d6ffe9",
    ),
    row(
        "attention",
        "Q fragment hoist / R40w",
        "a1d423ffbe81a6a53d98f073aa3fd68006e34ad8",
        "bcb48af6b06283dbfc3e32eacf13363f",
        "YES",
        -0.6239693029783666,
        "R40w primary board-minus-candidate-on; output gates pass; band gate false",
        "built-negative",
        "evidence/p13-1218/r40w-fragment-hoist/analysis.json",
    ),
    row(
        "attention",
        "P/V fragment hoist / R40x",
        "56856892078cb30c565cda49a132222479f40e09",
        "01fc70ed03dabca54b333821ebd0f839",
        "YES",
        0.1463250955566764,
        "R40x primary board-minus-candidate-on; MEASURED_NO_GAIN; band gate false",
        "built-negative",
        "evidence/p13-1218/r40x-pv-hoist/attempt2/results/analysis.json",
    ),
    row(
        "attention",
        "accumulator residency / R40y",
        "426ad55879be169956f68e8bd7517bbb5199dbf0",
        "2b522f6e106cea5048dfedd5ddbd97c8",
        "NO",
        "NOT_RUN",
        "R40y occupancy admission fail; bitwise and wall not run; built wheel retained",
        "built-negative",
        "evidence/p13-1218/r40y-acc-residency/README.md",
    ),
    row(
        "attention",
        "S global-to-local score tile / R40ab",
        "237e1b147f6c39ea75b66476610f0f9a70f46d31",
        "9a7a9bf13bc9f685bcb77475e3a2ef9f",
        "YES",
        -8.262115181423724,
        "R40ab off-minus-on; bitwise 11/11; occupancy 32768 to 49152 B",
        "built-negative",
        "evidence/p13-1218/r40ab-sglobal-local/analysis.json",
    ),
    row(
        "attention",
        "fragment instruction form / R40ac",
        "c5aa8a21c106d0f5dbd29d1a42571bfd5a40037a",
        "657365dd528845f6eb01d09a55aeff2b",
        "YES",
        0.009288778528571129,
        "R40ac median paired gain; mean +0.0476 ms; UNRESOLVED_AT_THIS_N; output gates pass",
        "built-negative",
        "evidence/p13-1218/r40ac-fragment-instruction/ruling.md",
    ),
    row(
        "attention",
        "R159 register rescale and halved staging",
        "ba7c28dfcd769a49b804f5d7c5306606d000cd55",
        "ede5192c6c827d3df51bf70b3ec4537b",
        "YES",
        "NOT_RUN",
        "R159 gate 1 fail; register spill scratch; paired wall not quoted",
        "built-negative",
        "evidence/p13-1218/r159-run/terminal.md",
    ),
    row(
        "attention",
        "known-good restore / R40i",
        "573233c96e954578636116f867351707b407f989",
        "0af191d941185962de2ba32eb3b8503f",
        "YES",
        17.178385751321912,
        "R40k restored versus PR paired phi4; exactness operator finding; configured state",
        "built-positive",
        "evidence/p13-1218/r40k-paired-phi4/ruling.md",
    ),
    row(
        "attention",
        "restored host path / R160",
        "573233c96e954578636116f867351707b407f989",
        "0af191d941185962de2ba32eb3b8503f",
        "YES",
        135.8586779097095 - 120.35146041307598,
        "R160 pooled restored versus PR; out-of-contract inherited host path; superseded as speed",
        "built-positive",
        "evidence/p13-1218/r160-paired-confirmation/analysis.json",
    ),
    row(
        "attention",
        "width-fixed instantiation / R162",
        "61b9b3f1d62fa8ec3e213259f033ae1e0ae1f4db",
        "55bcfe4403f4ec78ae1006ea76d79508",
        "YES",
        11.91809051670134,
        "R162 pooled PR-minus-candidate; output stream differs from accepted class; branch item not PR",
        "built-positive",
        "evidence/p13-1218/r162-width-contract/analysis.json",
    ),
    row(
        "attention",
        "honest host allocation / R166",
        "d0535f545fc6d311cd8778e28666f9fc1322a501",
        "c2fca377f178d8e453b35ba7d07487ff",
        "YES",
        1.7526139272376895,
        "R166 pooled PR-minus-candidate; accepted output class; later ruled dead as lever",
        "built-positive",
        "evidence/p13-1218/r166-host-allocation/analysis.json",
    ),
    row(
        "attention",
        "reused Q chunk / R168",
        "302af976edfd968fb74879b793f2ef7651f8d93a",
        "d673edeaeae294fa9144e516dd30063d",
        "YES",
        6.317206891253591,
        "R168 round 1 of 2; second +6.605996051803231 ms; exactness pass; branch item",
        "built-positive",
        "evidence/p13-1218/r167-inherited-sweep/GATE-CHANGELOG-ROWS.md",
    ),
    row(
        "attention",
        "aliased four-slot reference partition / R187",
        "f740ae3d",
        "7f2307f9",
        "YES",
        -23.53,
        "R187 first four-slot partition; output defect; screen signature; timed card not run; wheel digest truncated in ruling",
        "built-negative",
        "evidence/p13-1218/r187-r188-attention-candidate/RULING-4283.md",
    ),
    row(
        "attention",
        "bijection-corrected three-slot partition / R187",
        "1a939edc",
        "0c8bd99d481c7ba1e5c6afca919cf148",
        "YES",
        -17.4538,
        "R187 bijection-corrected partition; output defect; instrument-region wall",
        "built-negative",
        "evidence/p13-1218/r187-r188-attention-candidate/RULING-4287.md",
    ),
    row(
        "attention",
        "re-tile numerical defect / R192",
        "0be103d1eab70736ca2d424ebb7d0e6abe6b5aa2",
        "a88cdbbfe172c16a45470531e94c22ef",
        "YES",
        -15.8536975,
        "R192 unprofiled raw-median screen; numerical defect; timed card not run",
        "built-negative",
        "evidence/p13-1218/r192-retile-card/attempt1/analysis.json",
    ),
    row(
        "attention",
        "score-tile local share / R219c",
        "cccb76a736ed522f657fe715d145e9b3f4f015c7",
        "99e7d9854d638cc9f2f8fa2a1fa8d5e8",
        "YES",
        -11.919524999999993,
        "R219c regression; instrument off; reconciliation and acceptance pass; paired runs 2/4",
        "built-negative",
        "git:51c8dd87",
    ),
    row(
        "attention",
        "staging fold / R223",
        "9bcd79309c8541fdd4470a69b4ad29e56f9c9ad7",
        "ed48865e",
        "YES",
        16.107904,
        "R223 defective output; mechanism unjudged on speed; genuinely unbuilt as a valid measured member",
        "genuinely unbuilt",
        "git:1d061659",
    ),
    row(
        "attention",
        "staging fold / R226",
        "2f2c54d39ae192bbc8ff24b4ff139d7c4735b7cc",
        "3b0ffd5f",
        "YES",
        "NOT_RUN",
        "R226 flag pair and fold never fired; walls skipped; built negative; wheel digest truncated in ruling",
        "built-negative",
        "git:1d061659",
    ),
    row(
        "attention",
        "GQA K/V sharing / R58",
        "3686d69ca2b273c03a5821ee4d7086fffd6013a4",
        "NOT_STAMPED",
        "YES",
        536.8342828005552 - 581.2098500318825,
        "R58 gate 2 fail; parent-relative delta; stopped",
        "built-negative",
        "evidence/p13-1218/r58-gqa/analysis.json",
    ),
    row(
        "attention",
        "config-driven WMMA M-tile / R68",
        "7e44aa2aaff8de37bdb719df970d0c74ee9a9bd0",
        "cc416e73da8901f89c5cf23ae3395d8f",
        "YES",
        "NOT_RUN",
        "R68 G2 fail token and logits moved; no wall scored",
        "built-negative",
        "evidence/p13-1218/r160-occupancy/r160-analysis.json",
    ),
    row(
        "attention",
        "exact-420 dequant route / R41",
        "874711fc10fcac9c7cafbfee86ac9c91ce610a3a",
        "cd6b3c8c93fe1ab93c11c80d1807f948",
        "YES",
        "NOT_RUN",
        "R41 original wall gate void; routed output gate fail",
        "built-negative",
        "evidence/p13-1218/r41b-quant-routed/analysis.json",
    ),
    row(
        "attention",
        "float32-P staging build",
        "NOT_BUILT",
        "NOT_BUILT",
        "NO",
        "NOT_RUN",
        "R147 unbuilt member",
        "genuinely unbuilt",
        "evidence/p13-1218/r147-d256/terminal.md",
    ),
    row(
        "attention",
        "GPU re-tile reproducing shipped summation order",
        "NOT_BUILT",
        "NOT_BUILT",
        "NO",
        "NOT_RUN",
        "R147 unbuilt member",
        "genuinely unbuilt",
        "evidence/p13-1218/r147-d256/terminal.md",
    ),
    row(
        "quantised-multiply",
        "qmv_warp_shared_kernel",
        "NOT_BUILT",
        "NOT_BUILT",
        "NO",
        "NOT_RUN",
        "R181 source-capable but not selected; remains unbuilt",
        "genuinely unbuilt",
        "evidence/p13-1218/r181-20261222/RULING-4259.md",
    ),
    row(
        "attention",
        "reference partition with correct combine magnitudes",
        "NOT_BUILT",
        "NOT_BUILT",
        "NO",
        "NOT_RUN",
        "R187/R188 unbuilt remainder; no named defect site",
        "genuinely unbuilt",
        "evidence/p13-1218/r187-r188-attention-candidate/RULING-4288.md",
    ),
    row(
        "attention",
        "C2 and C3 attention candidates",
        "NOT_BUILT",
        "NOT_BUILT",
        "NO",
        "NOT_RUN",
        "R210 frozen before build; no structural candidate built",
        "genuinely unbuilt",
        "git:aee9ca0a",
    ),
    row(
        "quantised-multiply",
        "fused unpack / R110",
        "25b83b38",
        "NOT_STAMPED",
        "YES",
        69.2436 - 445.0245,
        "R110 matrix 69.2436 to 445.0245 ms per pass; identity gate failure",
        "built-negative",
        "git:b754198d",
    ),
    row(
        "quantised-multiply",
        "packed fused unpack / R153",
        "226039ca11b4d5e206bfad8ba7f80c86e0a93f57",
        "d1e936ff4f1df78e38c46354023ea8e1",
        "YES",
        555.2004920318723 - 169.38427602872252,
        "R153 exactness blocked; unprofiled wall context only; not a valid speed result",
        "built-negative",
        "evidence/p13-1218/r153-attention/r153-analysis.json",
    ),
    row(
        "quantised-multiply",
        "row-reuse weight slab / R169",
        "728c64d306b1d0fdf1c3052c3ab93b49f74070a2",
        "6d62ff1530780f4c4282474c770036a9",
        "YES",
        "NOT_RUN",
        "R169 gate 2 exactness fail; wall not run",
        "built-negative",
        "evidence/p13-1218/r169-matrix/analysis.json",
    ),
    row(
        "quantised-multiply",
        "row-reuse route / R174",
        "4dcfe616a825f284390d59f0a571ffb9281fb2ca",
        "32c6a54a519db2284e904e3bfd73d6d8",
        "NO",
        0.6800468545407057,
        "R174 row-reuse route records zero in candidate arms; same-route paired deltas; off-route; round 2 +0.011802883818745613 ms",
        "built-negative",
        "evidence/p13-1218/r174-r4/paired-wall-analysis.json",
    ),
    row(
        "quantised-multiply",
        "tiled QMV prefill route / R181",
        "4149b57fe13e6d1d4c5fc95b1d0b39acdf3b0277",
        "a88cdbbfe172c16a45470531e94c22ef",
        "YES",
        -4005.4285110000005,
        "R181 session 1 off-minus-on; output gate fail; 62 of 125 launch sites; 28x slower",
        "built-negative",
        "evidence/p13-1218/r181-20261222/analysis.json",
    ),
    row(
        "quantised-multiply",
        "pin-off accuracy option / R198 arm 1",
        "0be103d1eab70736ca2d424ebb7d0e6abe6b5aa2",
        "a88cdbbfe172c16a45470531e94c22ef",
        "YES",
        2.3108820000000065,
        "R198 arm 1 pair 2 cold-excluded gain; words identical; logits moved; RULING 4277 accepts built positive",
        "built-positive",
        "evidence/p13-1218/r198-k8192-candidate/arm1/analysis.json",
    ),
    row(
        "quantised-multiply",
        "K-split selector / R198 arm 2",
        "dd949c69",
        "580f4f22adc7f4ba0b07ee2f1421de08",
        "YES",
        "NOT_RUN",
        "R198 arm 2 flag-on hang; score screen incomplete; built negative or hang",
        "built-negative",
        "evidence/p13-1218/r198-k8192-candidate/arm2-score-screen/analysis.json",
    ),
    row(
        "quantised-multiply",
        "chunked K=8192 reduction / R200-R209",
        "a0ca09a9",
        "86e9002d",
        "YES",
        "NOT_RUN",
        "R204 graded-base chunked route; accuracy gate fail; later wheels preserved in build ledger",
        "built-negative",
        "git:409ca2b4",
    ),
    row(
        "quantised-multiply",
        "shared partial buffer / R209",
        "122138a5",
        "NOT_STAMPED",
        "YES",
        "NOT_RUN",
        "R209 candidate dies at first repetition; split-K composition built negative",
        "built-negative",
        "git:b61558ed",
    ),
    row(
        "quantised-multiply",
        "C1 16-row multiply tile / R211",
        "365d619a",
        "NOT_STAMPED",
        "YES",
        -49.4195,
        "R211 C1 off-versus-on regression; bit-exact; control ruler not graded",
        "built-negative",
        "git:fcceb6dd",
    ),
    row(
        "quantised-multiply",
        "pin state / R237",
        "3b166d15",
        "2c9dfd4e5611b5defd39e3d745d4c95d",
        "YES",
        -2.0019,
        "R237 pin on/off screening-grade price; below confirmation bar; same shipping wheel",
        "built-negative",
        "evidence/p13-1218/r237-ruling-4349/RULING-4349.md",
    ),
    row(
        "quantised-multiply",
        "legal packed-row re-author",
        "NOT_BUILT",
        "NOT_BUILT",
        "NO",
        "NOT_RUN",
        "R40k remaining legal packed-row member; no build",
        "genuinely unbuilt",
        "evidence/p13-1218/r40k-quantized-multiply/inventory.md",
    ),
    row(
        "quantised-multiply",
        "WMMA row-reuse port",
        "NOT_BUILT",
        "NOT_BUILT",
        "NO",
        "NOT_RUN",
        "R40k symbol absent; closed not bit exact",
        "genuinely unbuilt",
        "evidence/p13-1218/r40k-quantized-multiply/inventory.md",
    ),
    row(
        "quantised-multiply",
        "fused-unpack port",
        "NOT_BUILT",
        "NOT_BUILT",
        "NO",
        "NOT_RUN",
        "R40k symbol absent; port required",
        "genuinely unbuilt",
        "evidence/p13-1218/r40k-quantized-multiply/inventory.md",
    ),
]


def md5(path):
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def env_values(text):
    values = {}
    for line in text.splitlines():
        if "=" in line and not line.lstrip().startswith(("#", "{")):
            key, value = line.split("=", 1)
            values[key.strip()] = value.strip()
    return values


def clean(value):
    if value is None or not str(value).strip():
        return "NOT_STAMPED"
    value = str(value).strip()
    return (
        "NOT_STAMPED"
        if value.upper() in {"UNAVAILABLE", "MISSING", "NONE", "NULL", "N/A"}
        else value
    )


def json_build_records(path, rel, text, head_keys, md5_keys):
    try:
        data = json.loads(text)
    except (ValueError, TypeError):
        return []
    found = []

    def walk(obj, inherited_head="NOT_STAMPED"):
        if isinstance(obj, dict):
            head = inherited_head
            for key in head_keys:
                if isinstance(obj.get(key), str) and obj[key]:
                    head = obj[key]
            digest = next(
                (
                    obj[key]
                    for key in md5_keys
                    if isinstance(obj.get(key), str) and obj[key]
                ),
                None,
            )
            if digest:
                found.append(
                    {
                        "path": rel,
                        "source_head": head,
                        "wheel_md5": digest,
                        "wheel_version": obj.get("wheel_version", "NOT_STAMPED"),
                    }
                )
            for value in obj.values():
                walk(value, head)
        elif isinstance(obj, list):
            for value in obj:
                walk(value, inherited_head)

    walk(data)
    return found


def build_records():
    records = []
    head_keys = (
        "git_head",
        "head",
        "source_head",
        "repo_head",
        "candidate_source_head",
        "rollback_head",
        "lane_head",
    )
    md5_keys = (
        "wheel_md5",
        "library_md5",
        "candidate_wheel_md5",
        "board_wheel_md5",
        "libmlx_so_md5",
        "so_md5",
        "actual_so_md5",
        "expected_so_md5",
        "md5",
        "our_wheel_md5",
        "wheel_so_md5",
        "libmlx_md5",
        "candidate_library_md5",
        "pr_wheel_md5",
        "restored_wheel_md5",
    )
    names = {
        "build.env",
        "build-result.env",
        "build-round3.env",
        "build-round3b.env",
        "build-bounded.env",
        "wheel-build.env",
        "WHEEL-STAMPS.csv",
        "wheel.so.md5",
        "build-bundle.txt",
        "wheel.version",
        "wheel-md5.txt",
        "WHEEL-STAMP.json",
        "installed-wheel.json",
        "onewheel-analysis.json",
    }
    for path in sorted((ROOT / "evidence").rglob("*")):
        if not path.is_file() or path.name not in names:
            continue
        rel = path.relative_to(ROOT).as_posix()
        try:
            text = path.read_text()
        except UnicodeDecodeError:
            continue
        if path.name == "WHEEL-STAMPS.csv":
            for item in csv.DictReader(text.splitlines()):
                records.append(
                    {
                        "path": rel,
                        "source_head": item.get("repo_head", "NOT_STAMPED"),
                        "wheel_md5": item.get("wheel_so_md5", "NOT_STAMPED"),
                        "wheel_version": "NOT_STAMPED",
                    }
                )
            continue
        if path.name == "wheel.version":
            sibling = path.parent / "build.env"
            head = "NOT_STAMPED"
            if sibling.exists():
                values = env_values(sibling.read_text())
                head = next((values[key] for key in head_keys if values.get(key)), head)
            digest_path = path.parent / "wheel.so.md5"
            digest = (
                digest_path.read_text().split()[0]
                if digest_path.exists() and digest_path.read_text().split()
                else "NOT_STAMPED"
            )
            records.append(
                {
                    "path": rel,
                    "source_head": head,
                    "wheel_md5": digest,
                    "wheel_version": text.strip(),
                }
            )
            continue
        if path.name == "wheel-md5.txt":
            for line in text.splitlines():
                parts = line.split()
                if len(parts) < 2:
                    continue
                filename = parts[-1]
                match = re.search(r"\+([0-9a-f]{8})", filename)
                records.append(
                    {
                        "path": rel,
                        "source_head": match.group(1) if match else "NOT_STAMPED",
                        "wheel_md5": parts[0],
                        "wheel_version": filename,
                    }
                )
            continue
        if path.suffix == ".json":
            records.extend(json_build_records(path, rel, text, head_keys, md5_keys))
            continue
        if path.name == "wheel.so.md5":
            digest = text.split()[0] if text.split() else "NOT_STAMPED"
            sibling = path.parent / "build.env"
            head = "NOT_STAMPED"
            if sibling.exists():
                values = env_values(sibling.read_text())
                head = next((values[key] for key in head_keys if values.get(key)), head)
            records.append(
                {
                    "path": rel,
                    "source_head": head,
                    "wheel_md5": digest,
                    "wheel_version": "NOT_STAMPED",
                }
            )
            continue
        values = env_values(text)
        head = next(
            (values[key] for key in head_keys if values.get(key)), "NOT_STAMPED"
        )
        digest = next(
            (values[key] for key in md5_keys if values.get(key)), "NOT_STAMPED"
        )
        records.append(
            {
                "path": rel,
                "source_head": head,
                "wheel_md5": digest,
                "wheel_version": values.get("wheel_version", "NOT_STAMPED"),
            }
        )
    for item in records:
        item["source_head"] = clean(item["source_head"])
        item["wheel_md5"] = clean(item["wheel_md5"])
        item["wheel_version"] = clean(item["wheel_version"])
    unique = {}
    for item in records:
        unique[(item["path"], item["source_head"], item["wheel_md5"])] = item
    return sorted(
        unique.values(),
        key=lambda item: (item["path"], item["source_head"], item["wheel_md5"]),
    )


def product_coverage():
    commits = subprocess.check_output(
        [
            "git",
            "-C",
            str(ROOT),
            "log",
            "HEAD",
            "--format=%H%x09%s",
            "--",
            "mlx/backend/rocm/flash_attention_wmma.hip",
            "mlx/backend/rocm/quantized",
            "mlx/backend/rocm/gemms",
        ],
        text=True,
    ).splitlines()
    included = set()
    for item in ROWS:
        for value in (item["source_commit"], item["evidence"]):
            match = re.search(r"\b([0-9a-f]{8,40})\b", value)
            if match:
                included.add(match.group(1)[:8])
    output = []
    for line in commits:
        commit, subject = line.split("\t", 1)
        short = commit[:8]
        if short in included:
            disposition = "included_in_inventory"
        elif re.search(
            r"clang-format|identifier|scrub|instrument|profil|counter|trace|manifest|bank|record|format|compile|API-shape|ledger|screen|pre-flight|dtype|route and gate",
            subject,
            re.IGNORECASE,
        ):
            disposition = "excluded_instrument_record_format_or_rollback"
        else:
            disposition = "legacy_build_stamp_or_unclassified"
        output.append(
            {
                "commit": commit,
                "coverage_class": disposition,
                "subject_sha256": hashlib.sha256(subject.encode()).hexdigest(),
            }
        )
    return output


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "inventory.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(ROWS)
    records = build_records()
    with (OUT / "build-ledger.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=("path", "source_head", "wheel_md5", "wheel_version")
        )
        writer.writeheader()
        writer.writerows(records)
    coverage = product_coverage()
    with (OUT / "product-commit-coverage.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=("commit", "coverage_class", "subject_sha256")
        )
        writer.writeheader()
        writer.writerows(coverage)
    counts = {
        name: sum(item["classification"] == name for item in ROWS)
        for name in ("built-negative", "built-positive", "genuinely unbuilt")
    }
    analysis = {
        "status": "BANKED_FOR_CLOUDY_REVIEW",
        "card_seconds": 0,
        "percentage": "NOT_COMPUTED",
        "sign_convention": "paired_gain_ms = control median - candidate median; positive means candidate faster",
        "scope": "Structural candidate rows named in the lane attention and quantised-multiply records through RULING-4414. Pure instrument, formatter, record-only, and rollback commits are excluded from candidate rows. The build ledger separately retains every discovered wheel stamp.",
        "row_count": len(ROWS),
        "classification_counts": counts,
        "build_record_count": len(records),
        "product_commit_count": len(coverage),
        "rows": ROWS,
        "caveats": [
            "A built wheel with no banked paired wall is labelled NOT_RUN rather than given a fabricated speed verdict.",
            "Short wheel digests are preserved where the ruling printed only a prefix; the build ledger carries the full stamp when available.",
            "R223 is genuinely unbuilt as a valid measured member because its output was defective; R226 is the later built negative.",
            "R40y and R159 are built-negative gate dispositions with no wall result, not speed measurements.",
        ],
    }
    (OUT / "analysis.json").write_text(
        json.dumps(analysis, indent=2, sort_keys=True) + "\n"
    )
    lines = [
        "# R277 prior-build inventory",
        "",
        f"STATUS=BANKED_FOR_CLOUDY_REVIEW; CARD_SECONDS=0; PERCENTAGE=NOT_COMPUTED; ROWS={len(ROWS)}; BUILD_RECORDS={len(records)}; PRODUCT_COMMITS={len(coverage)}.",
        f"COUNTS built-negative={counts['built-negative']}; built-positive={counts['built-positive']}; genuinely unbuilt={counts['genuinely unbuilt']}.",
        "SIGN paired_gain_ms = control median - candidate median; positive means candidate faster.",
        "SCOPE structural candidate rows named in the lane attention and quantised-multiply records through RULING-4414; pure instrument, formatter, record-only, and rollback commits are excluded from candidate rows.",
        "LEDGER build-ledger.csv retains every discovered wheel stamp; product-commit-coverage.csv records the path-limited commit search and its disposition classes.",
        "CAVEAT built wheels with no banked paired wall are labelled NOT_RUN rather than given a fabricated speed verdict.",
    ]
    (OUT / "terminal.md").write_text("\n".join(lines) + "\n")
    files = sorted(
        path
        for path in OUT.rglob("*")
        if path.is_file()
        and path.name not in {"MANIFEST.md", "MD5SUMS", "FILE-COUNT.txt"}
    )
    (OUT / "MD5SUMS").write_text(
        "".join(f"{md5(path)}  {path.relative_to(OUT)}\n" for path in files)
    )
    (OUT / "FILE-COUNT.txt").write_text(f"{len(files)}\n")
    (OUT / "MANIFEST.md").write_text(
        "# R277 prior-build inventory bank\n\nZero-card file work. The inventory cites banked evidence and git objects; no GPU run, build, percentage, PR, or merge is authorized by this bank.\n\n"
        + "\n".join(f"- {path.relative_to(OUT)}" for path in files)
        + "\n"
    )
    print(
        json.dumps(
            {
                "status": analysis["status"],
                "rows": len(ROWS),
                "build_records": len(records),
                "product_commits": len(coverage),
                "counts": counts,
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
