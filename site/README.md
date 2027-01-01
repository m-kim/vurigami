# Vurigami browser benchmark

A public-facing shell around the existing **C++ → WebAssembly → WebGPU** runner.
The browser generates synthetic inputs, checks output samples and buffer guards,
and times real GEMMs. No model weights, CUDA runtime or Python process run on a
visitor's machine. Inspired by [Dioramai](https://dioramai.io/).

The C++ runtime selects portable tiled WGSL (4×4×16) or subgroup matrices
(8×8×8 or 16×16×16). All three use the
same inputs and correctness checks. GPU timestamp results have separate
leaderboards by kernel family. When timestamp queries are unavailable the site
measures host time through GPU completion, including submission and readback
overhead. The runner retries zero-duration batches and discards previous
samples if it changes the repetition count. If GPU timestamps remain at zero,
the site restarts the entire suite with host timing. The Timing column identifies unranked host results below the ranked GPU results.

## Build and preview

From the repository root:

```sh
python3 tools/webgpu/bootstrap.py
source .deps/webgpu/emsdk/emsdk_env.sh
cmake --preset wasm -DVURIGAMI_BUILD_BENCHMARKS=ON
cmake --build --preset wasm --target vurigami_benchmark_site -j 2
cd site
npm ci
npm run dev
```

Use Node 22.19+ (Node 24 is validated). The pinned Emscripten SDK includes Node
and npm. `npm run dev` runs the Worker and static site locally through Wrangler;
use its printed loopback URL. With an already-built runner, `python3 site/build.py`
packages `site/dist/` without npm. `python3 -m http.server 8000 --directory site/dist`
also serves a preview with JSON downloads; its API is intentionally unavailable.
WebGPU requires HTTPS or localhost. Remote testing needs an HTTPS deployment.

The SM75 matrix path on the tested Linux driver needs the process-local
NVIDIA FP16 workaround and Chromium experimental feature flags. The portable
path runs with standard WebGPU. The site cannot change browser flags.

The build copies only the static frontend, C++ runner glue/Wasm and generated
manifest. It includes hashes of the frozen suite, runner artifacts and relevant
sources. The frontend verifies Wasm bytes and script integrity before execution.
The server bundles the same manifest. Each submission must match the deployed build.
The leaderboard combines builds of the same suite version and shows the first
12 characters of each build ID. The full ID is available in the cell title and
the downloaded JSON. Build hashes identify software versions. All timings are self-reported.

## Measurement contract

`suite.json` freezes five shapes, each in column-major TN and NT: four
model-derived projection sizes from the existing corpora and one synthetic
long-K control. The numerical rows are self-contained; packaging needs no local
`workloads/` directory. The displayed dimensions are the public BLAS dimensions,
so M/N may be swapped relative to a framework's row-major layer description.
This is not end-to-end inference, decode/GEMV, BF16 or quantized performance.

Each case uses seven or more batches and at least 0.5 seconds of accumulated
measurement time. Ranked runs require GPU timestamps. Allocation, compilation,
calibration, warm-up and CPU checking are outside that total. Warm
buffers and existing automatic selection are used, with a 256 MiB bank budget
and 32 MiB workspace budget. Unsupported/excluded cases remain visible. The
stop control completes the current case, preserving downloadable partial data.
Becoming hidden during any part of a run makes the run ineligible for ranking.

The same rank-two FP16 pattern, independent CPU double-precision checks at 2,048
positions, and all eight buffer guards run before and after timing. This is
sampled verification, supplemented by the library's separate full-output GPU
conformance suite. Decimal strings preserve all 64-bit raw timestamp bits in
JavaScript; durations and per-invocation samples must agree exactly within
floating-point serialization tolerance.

Results show per-case median microseconds, TFLOP/s, coefficient of variation,
kernel and checks. The headline comparison is the geometric mean of all ten
per-case throughputs, not a workload-frequency-weighted inference estimate.
Only complete, uninterrupted, checked GPU runs are ranked. Rankings are
separate for each suite version, precision and kernel family. Profile labels describe the
library's calibration status, not a hardware certification. In the current
library NT selections already carry the extrapolated flag, including on SM75.

## GitHub Pages deployment

The public benchmark frontend can run on GitHub Pages at the repository's Pages
URL. The [Pages workflow](../.github/workflows/pages.yml) compiles the C++ runner
to Wasm, runs CPU/contract checks, and publishes **only `site/dist`**. It runs on
pushes to `master` or `main`, or manually through GitHub Actions.

In the repository, select **Settings → Pages → Build and deployment → Source →
GitHub Actions**. Commit/push the workflow and site changes, then check the
"Deploy Vurigami benchmark to GitHub Pages" workflow. The deploy job reports the
published URL. The default "Deploy from a branch" setting renders the repository
README; changing the output path in documentation does not change that setting.

The workflow uses the normal GitHub Actions token and Pages permissions; no
Cloudflare credentials are required for this frontend deployment. Published
files include the generated manifest, real Wasm/glue, notices and `.nojekyll`.
Assets use relative paths, supporting project URLs such as `/vurigami/`.

## Cloudflare deployment

Follow [Cloudflare setup](CLOUDFLARE.md) to connect a dedicated Vurigami
results Worker and D1 database to the static site. The Pages workflow publishes
a matching `vurigami-cloudflare` artifact. No credentials enter the Pages build.
With a blank `apiUrl` in `public/config.json` the browser uses the site origin.
A static preview without an API still supports local measurements and downloads.

## API and data

* `GET /api/config`: public enablement and public Turnstile site key.
* `GET /api/leaderboard` returns up to 100 results per timing source and kernel family for the deployed suite ID and precision across all builds. Each row includes `build_id`. The website requests `family=all&timing=all` by default. Pass a specific kernel family ID or `timing=gpu|host` to narrow the view. Omitting both parameters defaults to subgroup GPU results. GPU results are ranked within each family, followed by unranked host results ordered by submission date.
* `POST /api/submit`: `{run, turnstileToken}`. Requires the configured frontend origin,
  explicit enablement, all bindings, server-side Turnstile verification and the
  per-IP limit of six attempts per minute.
* `GET /api/runs/:id`: download an accepted run's full JSON record.

Submission bodies are bounded to 256 KiB even without a Content-Length header.
Scores are recomputed server-side from consistent raw windows; incomplete,
interrupted, mixed-build, duplicate-case and failed-check runs are rejected.
Run IDs are unique. D1 stores the run, the per-case summaries and the complete
JSON in a single batch. Deployments with an existing `RAW_RESULTS` binding can
continue to store JSON in R2. Keep that binding for access to older R2 records.

Visitors choose whether to publish their adapter details and optional hardware
labels. Full accepted JSON is public through the download route. IP addresses
are used to enforce the submission limit. Without a native rate-limit binding,
D1 stores a keyed, per-minute identifier and counter. The next request clears
counters older than the previous minute. Cloudflare may process request metadata. Worker observability
is disabled in the example configurations. Turnstile tokens/secrets are never
stored with runs. There is no claim that schema checks or Turnstile prevent
fabricated GPU timings: every public result is explicitly **self-reported**.

## Tests

```sh
python3 site/build.py
cd site
npm ci
npm test
npm run check
npm run test:cloudflare
cd ..
python3 tests/site/browser.py --output results/site-browser
```

Contract tests use language-neutral JSON fixtures. Worker tests execute the real
SQL migration/queries against SQLite, with in-memory R2 and challenge doubles;
they cover submission/list/download, invalid protocols, challenge/origin/size
checks, exact cohort filtering, duplicate runs and transactional failure cleanup.
The packaging test runs the Worker in local workerd with the D1 emulator and
a simulated Turnstile verifier. It submits both timing types, verifies their
separation, rejects duplicate IDs and round-trips all case data.

The physical Chromium test uses the packaged frontend and actual C++ Wasm on the
GPU, checks all ten cases and minimum durations, downloads the JSON, checks mobile
layout, and stops a second run between cases. `--url http://127.0.0.1:8787` can
target a running local Wrangler instance to exercise production headers too.
Outputs include raw results, a summary, driver logs and screenshots. Public
submission against live D1/Turnstile requires a configured deployment and is
not exercised by the offline test doubles.

## Next GPU families

Keep the current fixed suite unchanged while adding vendor/family kernel pools,
profiles and full-output validation. Keep future kernel families in separate
comparison groups. Add a new suite version when workload or timing policy changes.
