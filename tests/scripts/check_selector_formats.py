"""Check explicit 16-bit payloads through the native JSON GPU adapters."""
import json
import struct
import subprocess
import sys


def check(executable, m, n, k):
    requests = []
    for dtype in ("FP16", "BF16"):
        for layout in ("TN", "NT", "NN", "TT"):
            ta, tb = layout[0] == "T", layout[1] == "T"
            problem = dict(m=m, n=n, k=k, orientation=layout, input_type=dtype,
                           lda=k if ta else m, ldb=n if tb else k, ldc=m + 1)
            req = dict(op="gemm", protocol=1, id=len(requests), problem=problem,
                       use_selector=True, workspace_limit=0, repeats=2)
            for side, rows, contiguous_k in (("a", m, ta), ("b", n, not tb)):
                payload = [0] * (rows * k)
                for row in range(rows):
                    value = row % 5 + 1
                    if dtype == "BF16":
                        value *= 2.0 ** (40 if side == "a" else -40)
                        bits = struct.unpack("<I", struct.pack("<f", value))[0] >> 16
                    else:
                        bits = struct.unpack("<H", struct.pack("<e", value))[0]
                    for q in range(k):
                        payload[row*k + q if contiguous_k else q*rows + row] = bits
                tag = "bf16" if dtype == "BF16" else "f16"
                req[f"{side}_{tag}_bits"] = payload
            requests.append(req)
    lines = "".join(json.dumps(r) + "\n" for r in requests)
    proc = subprocess.run([executable], input=lines, text=True, capture_output=True, timeout=120)
    if proc.stderr:
        print(proc.stderr, file=sys.stderr)
    proc.check_returncode()
    rows = [json.loads(line) for line in proc.stdout.splitlines()]
    assert len(rows) == len(requests)
    expected = [struct.unpack("<I", struct.pack("<f", k*(i%5+1)*(j%5+1)))[0]
                for j in range(n) for i in range(m)]
    for req, row in zip(requests, rows):
        assert row["id"] == req["id"] and row["status"] == "ok", str(row)[:250]
        r = row["result"]
        assert r["guards_ok"] and r["padding_ok"] and r["inputs_unchanged"]
        assert r["c_f32_bits"] == expected
        print("PASS", req["problem"]["input_type"], req["problem"]["orientation"])


if __name__ == "__main__":
    if not __debug__ or len(sys.argv)<2:
        raise SystemExit("Use unoptimized Python and supply an adapter executable")
    for path in sys.argv[1:]:
        check(path, 32, 64, 128)
        check(path, 19, 7, 33)
