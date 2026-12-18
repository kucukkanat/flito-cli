// Render still previews of the showcase models (for the README and link previews).
//   cd tools && npm i --no-save playwright-core@1 && node render-previews.mjs
// Needs Google Chrome installed, and the repo served at http://localhost:8771 (python3 -m http.server 8771).
import { chromium } from 'playwright-core';
import { readFileSync } from 'node:fs';
const base = process.env.BASE || 'http://localhost:8771';
const items = JSON.parse(readFileSync(new URL('../docs/showcase/showcase.json', import.meta.url)));
const only = process.argv.slice(2);
const b = await chromium.launch({ channel: 'chrome' });
for (const it of items.filter(i => !only.length || only.includes(i.slug))) {
  const p = await b.newPage({ viewport: { width: 640, height: 640 }, deviceScaleFactor: 1 });
  await p.goto(`${base}/tools/render.html?src=${encodeURIComponent(`../docs/showcase/${it.slug}.glb`)}&orbit=${encodeURIComponent(it.orbit)}`);
  await p.waitForFunction(() => document.getElementById('m')?.loaded === true, null, { timeout: 180000 });
  await p.waitForTimeout(1500);
  await p.screenshot({ path: new URL(`../docs/showcase/${it.slug}-3d.png`, import.meta.url).pathname, omitBackground: true });
  await p.close();
  console.log('rendered', it.slug);
}
await b.close();
