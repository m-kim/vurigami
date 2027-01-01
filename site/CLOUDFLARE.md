# Set up Vurigami through the Cloudflare dashboard

This setup uses GitHub Pages at `https://vurigami.com`, a separate Cloudflare
Worker, Turnstile and a dedicated D1 database. The dashboard does not read
`wrangler.jsonc`. You can leave that file alone.

## 1. Create the database tables

In the [Cloudflare dashboard](https://dash.cloudflare.com/), open **Storage &
databases → D1 SQL Database**. Select `vurigami-results` or create it if missing.
Keep the Dioramai database separate. Open **Console**.

For an empty database, run the contents of these files in order. Paste one file
at a time. Use the SQL files in the same folder as this guide in the release archive.

1. [0001_results.sql](migrations/0001_results.sql) creates the run and case tables.
2. [0002_timing.sql](migrations/0002_timing.sql) adds timing and submatrix columns, indexes and JSON storage.
3. [0003_submission_limits.sql](migrations/0003_submission_limits.sql) creates the rate-limit counters.

For an existing database, run `PRAGMA table_info(runs);` first. If both
`timing` and `submatrix_type` already exist, skip the first two files.
If the `runs` table exists without those columns, start at 0002. Apply 0002
only once. The third file is safe to repeat.

Verify the four tables with this query.

```sql
SELECT name FROM sqlite_master WHERE type='table'
AND name IN ('runs','case_results','run_records','submission_limits');
```

## 2. Configure Turnstile

Under **Turnstile**, use the dedicated Vurigami widget or choose **Add widget**.
Set the hostname to `vurigami.com` and choose **Managed**. Copy the site key and
the secret key separately. Only the site key is public.
[Widget instructions](https://developers.cloudflare.com/turnstile/get-started/widget-management/dashboard/)

## 3. Create the Worker and connect D1

Under **Workers & Pages**, create a Worker called `vurigami-results` with the
starter code, or open the existing Vurigami Worker. Copy the HTTPS address from
**Settings → Domains & Routes**. Use the workers.dev address without a trailing
slash or path.

Under **Bindings → Add binding**, select **D1 database**. The binding variable
is `DB` (uppercase). Select the `vurigami-results` database and save.

Under **Settings → Variables and Secrets**, add these values.

| Name | Type | Value |
| --- | --- | --- |
| `SITE_ORIGIN` | Text | `https://vurigami.com` |
| `SUBMISSIONS_ENABLED` | Text | `true` |
| `TURNSTILE_SITE_KEY` | Text | Public site key from the widget |
| `TURNSTILE_SECRET_KEY` | Secret | Private secret key from the widget |

Deploy the settings. Keep the secret out of the repository and frontend.
[Worker secrets](https://developers.cloudflare.com/workers/configuration/secrets/)

The dashboard Worker uses D1 to limit each IP address to six submission attempts
per fixed minute. It stores a keyed identifier that changes each minute. The
next submission clears counters older than the previous minute. No R2 bucket
or separate rate-limit binding is required.

## 4. Publish the matching frontend and Worker

The repository already points `site/public/config.json` at this Worker. If you
move the API, update this URL and the `connect-src` list in `site/public/_headers`.

```json
{"apiUrl":"https://vurigami-results.mark315.workers.dev"}
```

Publish the changes with **Deploy Vurigami benchmark to GitHub Pages**. In
GitHub Actions, open the successful run and download **vurigami-cloudflare**
from its artifacts. Unzip it. Open **Workers & Pages → vurigami-results →
Edit code**. Replace the starter script with the entire contents of the
extracted `worker.js` and deploy.

The Worker contains its frontend build ID. Use the artifact from the same Pages
run each time you publish a new build. For the locally packaged frontend in
`site/dist/`, the matching file is `build/vurigami-cloudflare/worker.js`.
The source file `site/worker.mjs` has imports and cannot be pasted by itself.

## 5. Verify the connection

Visit the Worker URL with `/api/config` appended. Check that
`submissionsEnabled` and `leaderboardEnabled` are true. Compare `buildId`
with [the live manifest](https://vurigami.com/manifest.json). The browser
disables submission on a mismatch. The leaderboard remains available for the
same suite version across builds.

Open [Vurigami](https://vurigami.com), keep the tab visible for all ten cases,
then choose **Share a benchmark result**. Review the fields, give consent,
complete Turnstile and submit. The receipt links to the public JSON. Host-timed
runs appear below the ranked results. GPU timestamp results are ranked by
submatrix type. In the D1 console, verify ten case rows per run.

```sql
SELECT r.id, r.received_at, r.gpu, r.submatrix_type, r.timing, COUNT(c.case_id) AS cases
FROM runs r JOIN case_results c ON c.run_id = r.id
GROUP BY r.id ORDER BY r.received_at DESC LIMIT 10;
```
