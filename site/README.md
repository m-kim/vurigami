# Vurigami browser benchmark

A public-facing shell around the existing **C++ → WebAssembly → WebGPU** runner.
The browser generates synthetic inputs, checks output samples and buffer guards,
and times real GEMMs. No model weights, CUDA runtime or Python process run on a
visitor's machine. Inspired by [Dioramai](https://dioramai.io/).

The first release measures the existing accelerated kernel family. It is not yet
a universal GPU benchmark: fixed 32-lane subgroups, 16×16×16 FP16→FP32 matrices,
FP16, experimental subgroup matrices and timestamp queries are required.
Chromium/Dawn with experimental features is the validated browser environment.
Browser feature support alone does not establish numerical or performance
portability. Other devices require the explicit extrapolated-profile opt-in;
their results remain labeled accordingly. Unsupported devices can download a
capability report locally. Capability-only reports are not submitted or ranked.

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

On the tested Linux driver, the existing process-local NVIDIA FP16 workaround
and Chromium experimental feature flags are needed. The automated GPU test uses
the same isolated Chromium launch as the project's previous measurements. A
normal browser may correctly report that required features are unavailable;
the website cannot enable browser flags for its visitors. No system driver or
browser settings are changed by the page.

The build copies only the static frontend, C++ runner glue/Wasm and generated
manifest. It includes hashes of the frozen suite, runner artifacts and relevant
sources. The frontend verifies Wasm bytes and script integrity before execution.
The server bundles the same manifest. Builds with different fingerprints are
separate leaderboard cohorts. Hashes identify a build; they do not attest that
an arbitrary client's submitted numbers are authentic.

## Measurement contract

`suite.json` freezes five shapes, each in column-major TN and NT: four
model-derived projection sizes from the existing corpora and one synthetic
long-K control. The numerical rows are self-contained; packaging needs no local
`workloads/` directory. The displayed dimensions are the public BLAS dimensions,
so M/N may be swapped relative to a framework's row-major layer description.
This is not end-to-end inference, decode/GEMV, BF16 or quantized performance.

Each case uses seven or more batches and **at least 0.5 seconds accumulated GPU
timestamp time**. Allocation, compilation, calibration, warm-up and CPU checking
are outside that total; it is not one continuous half-second dispatch. Warm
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
Only complete, uninterrupted, correctly checked runs with the exact deployment
suite/build/precision/kernel family are ranked. Profile labels describe the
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

GitHub Pages supports local GPU runs and JSON downloads. It does not execute the
Cloudflare Worker API, so public submission/leaderboard features remain disabled
without a separately configured API. For the combined frontend and API on one
origin, use the Cloudflare deployment below.

## Cloudflare deployment

The GitHub repository contains the source, suite, tests and reproducible build
instructions. Cloudflare Workers serves static assets and the API; D1 stores
run/case summaries and R2 stores full result JSON. A plain deployment using
`wrangler.jsonc` works without storage, with submissions disabled. No Cloudflare
resource, GitHub repository or production deployment is created by packaging.

For stored public results, create the resources in your Cloudflare account:

```sh
cd site
npx wrangler d1 create vurigami-results
npx wrangler r2 bucket create vurigami-results
cp wrangler.production.example.jsonc wrangler.local.jsonc
```

Replace the D1 ID and public Turnstile site key in `wrangler.local.jsonc`.
Configure a Turnstile widget for your deployed hostname. Choose an unused
rate-limit namespace ID for this account (the example uses `2001`). Then:

```sh
npx wrangler secret put TURNSTILE_SECRET_KEY --config wrangler.local.jsonc
npx wrangler d1 migrations apply vurigami-results --remote --config wrangler.local.jsonc
npx wrangler deploy --dry-run --config wrangler.local.jsonc
npx wrangler deploy --config wrangler.local.jsonc
```

Set the Worker custom domain through Cloudflare, and keep that hostname allowed
by Turnstile. Secret values belong in Cloudflare secrets, never source or public
assets. `.dev.vars`, `wrangler.local.jsonc`, dependency directories and generated
artifacts are ignored. Cloudflare documentation:
[static assets](https://developers.cloudflare.com/workers/static-assets/),
[D1 migrations](https://developers.cloudflare.com/d1/reference/migrations/),
[R2 Worker bindings](https://developers.cloudflare.com/r2/api/workers/workers-api-reference/),
[Turnstile verification](https://developers.cloudflare.com/turnstile/get-started/server-side-validation/).

The GitHub workflow builds and uploads the static site/Worker artifacts for
review. After configuring your Cloudflare account, deploy those exact artifacts
or run the same build in Workers Builds. Rebuilding changes the build fingerprint
if sources or binaries change. Production deployment is deliberately separate
from untrusted pull-request checks; this repository stores no deployment tokens.

## API and data

* `GET /api/config`: public enablement and public Turnstile site key.
* `GET /api/leaderboard`: up to 100 self-reported runs in this exact build cohort.
* `POST /api/submit`: `{run, turnstileToken}`. Requires same-origin submission,
  explicit enablement, all bindings, server-side Turnstile verification and the
  configured per-IP limit (six submissions/minute per Cloudflare location).
* `GET /api/runs/:id`: download an accepted run's full JSON record.

Submission bodies are bounded to 256 KiB even without a Content-Length header.
Scores are recomputed server-side from consistent raw windows; incomplete,
interrupted, mixed-build, duplicate-case and failed-check runs are rejected.
Run IDs are unique. SQL uses bound parameters and transactional summary writes;
each R2 attempt uses a distinct object key and is removed if its SQL insert fails.
A crash between R2 upload and SQL commit can leave an unreferenced object; R2/D1
do not provide a shared transaction. Old orphan cleanup is an operational task.

Visitors choose whether to publish their adapter details and optional hardware
labels. Full accepted JSON is public through the download route. IP addresses
are used by the edge rate limiter but are not written into D1 or R2 records;
Cloudflare's infrastructure may process request metadata. Worker observability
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
cd ..
python3 tests/site/browser.py --output results/site-browser
```

Contract tests use language-neutral JSON fixtures. Worker tests execute the real
SQL migration/queries against SQLite, with in-memory R2 and challenge doubles;
they cover submission/list/download, invalid protocols, challenge/origin/size
checks, exact cohort filtering, duplicate runs and transactional failure cleanup.
No network, Cloudflare credentials or GPU is needed for those tests.

The physical Chromium test uses the packaged frontend and actual C++ Wasm on the
GPU, checks all ten cases and minimum durations, downloads the JSON, checks mobile
layout, and stops a second run between cases. `--url http://127.0.0.1:8787` can
target a running local Wrangler instance to exercise production headers too.
Outputs include raw results, a summary, driver logs and screenshots. Public
submission against live D1/R2/Turnstile requires a configured deployment and is
not exercised by the offline test doubles.

## Next GPU families

Keep the current fixed suite unchanged while adding vendor/family kernel pools,
profiles and full-output validation. Add separate comparison paths for portable
WGSL, other matrix shapes or precisions rather than mixing their scores into
this accelerated family. Add a new suite version when workload or timing policy
changes. A capability report is useful evidence of missing coverage, not a zero
performance score.
