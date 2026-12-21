import sys
import json
import hashlib
from pathlib import Path
import numpy as np

gpu = Path(sys.argv[1])
ref = Path(sys.argv[2])
output = Path(sys.argv[3])
width = int(sys.argv[4])
height = int(sys.argv[5])

fields = [
    "Q", "Q_JOD", "P_det", "S_max",
    "C_max", "P_map", "C_map"
]

strict_fields = {"Q", "Q_JOD"}
atol = 1e-12
rtol = 1e-12

def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()

results = {}
overall_pass = True

for field in fields:
    gp = gpu / (field + ".f64")
    rp = ref / (field + ".f64")

    count = width * height if field.endswith("_map") else 1

    if gp.stat().st_size != count * 8:
        raise RuntimeError(f"Invalid GPU size: {field}")

    if rp.stat().st_size != count * 8:
        raise RuntimeError(f"Invalid REF size: {field}")

    g = np.memmap(gp, dtype="<f8", mode="r")
    r = np.memmap(rp, dtype="<f8", mode="r")

    exact = 0
    violations = 0
    nonfinite = 0
    max_abs = 0.0
    squared_error = 0.0

    for start in range(0, count, 524288):
        end = min(start + 524288, count)

        a = g[start:end]
        b = r[start:end]

        finite = np.isfinite(a) & np.isfinite(b)

        nonfinite += int(np.count_nonzero(~finite))

        exact += int(np.count_nonzero(
            a.view("<u8") == b.view("<u8")
        ))

        diff = np.abs(a[finite] - b[finite])

        violations += int(np.count_nonzero(
            diff > (1e-11 if field == "C_map" else atol) + rtol * np.abs(b[finite])
        ))

        if diff.size:
            max_abs = max(max_abs, float(np.max(diff)))
            squared_error += float(np.sum(diff * diff))

    strict_pass = exact == count and nonfinite == 0
    tolerance_pass = violations == 0 and nonfinite == 0

    passed = tolerance_pass and (
        strict_pass if field in strict_fields else True
    )

    result = {
        "elements": count,
        "bitwise_exact": exact,
        "bitwise_mismatches": count - exact,
        "nonfinite": nonfinite,
        "tolerance_violations": violations,
        "max_abs": max_abs,
        "rmse": (squared_error / count) ** 0.5,
        "strict_pass": strict_pass,
        "tolerance_pass": tolerance_pass,
        "pass": passed,
        "gpu_sha256": sha256(gp),
        "reference_sha256": sha256(rp)
    }

    if count == 1:
        result["gpu_value"] = float(g[0])
        result["reference_value"] = float(r[0])

    results[field] = result
    overall_pass = overall_pass and passed

    print(
        f"{field}: PASS={passed} "
        f"EXACT={exact}/{count} "
        f"MAX_ABS={max_abs:.17g}"
    )

    del g, r

report = {
    "pass": overall_pass,
    "strict_all_fields": all(
        v["strict_pass"] for v in results.values()
    ),
    "absolute_tolerance": atol,
    "C_map_absolute_tolerance": 1e-11,
    "policy": "FINAL04_PROVISIONAL",
    "relative_tolerance": rtol,
    "fields": results
}

output.write_text(
    json.dumps(report, indent=2, allow_nan=False),
    encoding="utf-8"
)

sys.exit(0 if overall_pass else 2)
