"""Exercise the native JSON benchmark adapters with both formats and all layouts."""
import json
import subprocess
import sys

def check(executable):
    requests = []
    for dtype in ("FP16", "BF16"):
        for layout in ("TN", "NT", "NN", "TT"):
            problem = dict(m=192, n=32, k=576, orientation=layout, input_type=dtype)
            # Dawn returned windows in 393216 ns increments on RADV. A 500 us
            # target could expire before calibration grew past a zero reading.
            requests.append(dict(op="benchmark", id=len(requests), problem=problem,
                                 samples=3, max_repetitions=128, target_us=5000,
                                 allow_host_timing=True))
    for field in ("orientation", "input_type"):
        bad = dict(requests[0]["problem"], **{field: "invalid"})
        requests.append(dict(op="benchmark", id=len(requests), problem=bad))
    lines = "".join(json.dumps(r) + "\n" for r in requests)
    proc = subprocess.run([executable], input=lines, text=True, capture_output=True, timeout=120)
    if proc.stderr:
        print(proc.stderr, file=sys.stderr)
    proc.check_returncode()
    rows = [json.loads(line) for line in proc.stdout.splitlines()]
    assert len(rows) == len(requests), rows
    for req, row in zip(requests, rows):
        p = req["problem"]
        assert row["id"] == req["id"]
        if "invalid" in p.values():
            assert row["status"] == "benchmark_error", row
            continue
        assert row["status"] == "ok", row
        result = row["result"]
        assert result["status"] == "measured", result
        assert p["orientation"] + "_" in result["kernel"]
        assert ("bf16_" in result["kernel"]) == (p["input_type"] == "BF16")
        # The portable kernel sums exact dyadics in FP32. The original
        # cooperative matrices can round during the hardware reduction.
        tolerance = 0 if result["family"].startswith("portable") else 1e-4
        for key in ("correctness_before", "correctness_after"):
            assert result[key]["guards_ok"]
            assert result[key]["max_scaled_error"] <= tolerance, result
        if result.get("timing") != "host":
            assert len(result["timestamp_ticks_ns"]) == len(result["window_ns"]) == 3
            for ticks, window in zip(result["timestamp_ticks_ns"], result["window_ns"]):
                assert ticks[-1] - ticks[0] == window and window > 0
        print("PASS", p["input_type"], p["orientation"], result["kernel"])

if __name__ == "__main__":
    if not __debug__ or len(sys.argv)<2:
        raise SystemExit("Use unoptimized Python and supply an adapter executable")
    for path in sys.argv[1:]:
        check(path)
