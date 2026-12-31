# Browser benchmark contract

`fixtures.json` is a language-neutral contract for a future port of the result
validator or submission service. It contains a manifest, one accepted full run,
fixed numerical expectations, and independent rejected mutations expressed as
JSON paths and replacement values. Do not regenerate expected values as part of
testing. GPU ticks are unsigned 64-bit decimal strings, including values above
JavaScript's safe integer range.

The valid fixture has two cases, each with seven 80 ms windows and 1,000
invocations per window. Its per-invocation median is 80 µs, CV is zero, and the
geometric-mean throughput is 0.0884736 TFLOP/s. It is fixture data, not a GPU
measurement. Every `reject` mutation must fail submission acceptance independently.

`core.test.mjs` exercises those fixtures plus capability checks, partial/skipped
cases, raw integer parsing and timing consistency. `worker.test.mjs` uses the
actual SQL migration and queries against Node's SQLite, in-memory R2, and an
injected Turnstile transport. It checks persistence/list/download, cohort
filtering, challenge enforcement, duplicate IDs and transactional cleanup.

Run `python3 site/build.py` first, then `npm test --prefix site` with Node 22.19+
on PATH. Packaging generates the manifest imported by the production Worker;
tests inject their fixture manifest without changing that production default.

`browser.py` is opt-in physical-GPU integration. It drives the actual public page,
C++ Wasm and WGSL, saves all ten cases and their manifest, downloads the result,
checks mobile overflow, detects a hidden tab, stops between cases, and verifies
the capability-only path with WebGPU unavailable. Its explicit hardware label is
test metadata; no synthetic test or physical test result is publicly submitted.
See [site instructions](../../site/README.md) for prerequisites and artifacts.
