// node render-one.mjs <glb relative to repo root> <out.png> [orbit] [size]  (repo served at :8771)
import { chromium } from 'playwright-core';
const [src, out, orbit = '70deg 80deg auto', size = '640'] = process.argv.slice(2);
const b = await chromium.launch({ channel: 'chrome' });
const p = await b.newPage({ viewport: { width: +size, height: +size } });
await p.goto(`http://localhost:8771/tools/render.html?src=${encodeURIComponent('../' + src)}&orbit=${encodeURIComponent(orbit)}`);
await p.waitForFunction(() => document.getElementById('m')?.loaded === true, null, { timeout: 180000 });
await p.waitForTimeout(1200);
await p.screenshot({ path: out });
await b.close();
