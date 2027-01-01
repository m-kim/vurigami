// Keep the deployable Worker together with the Pages build it validates.
import {cpSync,copyFileSync,mkdirSync,readFileSync,writeFileSync} from 'node:fs';
import {join} from 'node:path';

const out='../build/vurigami-cloudflare';
mkdirSync(out,{recursive:true});
// Both modules are dependency-free once the manifest and shared contract
// are inlined. Keep the dashboard artifact independent of the Wrangler CLI.
const manifest=JSON.parse(readFileSync('dist/manifest.json','utf8'));
const contract=readFileSync('public/benchmark-core.mjs','utf8').replace(/^export /gm,'');
const worker=readFileSync('worker.mjs','utf8')
  .replace(/^import manifest from '\.\/generated\/manifest\.json'.*;$/m,'')
  .replace(/^import .* from '\.\/public\/benchmark-core\.mjs';$/m,'')
  .replace('export function createHandler','function createHandler');
if(/^import /m.test(worker+contract))throw Error('Unexpected dependency in dashboard Worker');
const bundle=`const manifest=${JSON.stringify(manifest)};\n${contract}\n${worker}`;
await import('data:text/javascript;base64,'+Buffer.from(bundle).toString('base64'));
writeFileSync(join(out,'worker.js'),bundle);
copyFileSync('CLOUDFLARE.md',join(out,'CLOUDFLARE.md'));
copyFileSync('dist/manifest.json',join(out,'manifest.json'));
cpSync('migrations',join(out,'migrations'),{recursive:true});
