// Run in a clean consumer with the tarball, Vite and Playwright installed.
// Build with "vite build --base=/maps/" before starting this runner.
import { chromium } from 'playwright';
import { preview } from 'vite';
import { createServer } from 'node:http';
import { fixtureStore } from '../fixtures.mjs';

const stores = new Map();
const server = createServer(async (req, res) => {
  const cors = { 'Access-Control-Allow-Origin': '*', 'Access-Control-Allow-Headers': '*',
    'Access-Control-Allow-Methods': 'GET, HEAD, OPTIONS', 'Cache-Control': 'no-store' };
  try {
    if (req.method === 'OPTIONS') { res.writeHead(204, cors).end(); return; }
    const [, id, ...rest] = req.url.split('/');
    if (!stores.has(id)) stores.set(id, fixtureStore());
    const store = stores.get(id), path = '/' + rest.join('/');
    if (path.startsWith('/control/')) {
      let result = true;
      switch (path) {
        case '/control/append': store.append(); break;
        case '/control/counts': result = store.counts.get('/first'); break;
        case '/control/requested': await store.requested; break;
        case '/control/release': store.release(); break;
        case '/control/payloads': result = store.payloads(); break;
        default: throw Error('Unknown control ' + path);
      }
      res.writeHead(200, cors).end(JSON.stringify(result)); return;
    }
    const response = await store.fetch('http://fixtures.test' + path, { method: req.method, headers: req.headers });
    res.writeHead(response.status, { ...cors, ...Object.fromEntries(response.headers) });
    res.end(Buffer.from(await response.arrayBuffer()));
  } catch (e) { res.writeHead(500, cors).end(String(e)); }
});
await new Promise((resolve, reject) => server.once('error', reject).listen(0, '127.0.0.1', resolve));
let site, browser;
try {
  site = await preview({ base: '/maps/', preview: { host: '127.0.0.1', port: 0 } });
  browser = await chromium.launch();
  const page = await browser.newPage();
  await page.goto(site.resolvedUrls.local[0] + '?fixture=http://127.0.0.1:' + server.address().port);
  await page.waitForFunction(() => typeof window.checkPackage === 'function');
  await page.evaluate(() => window.checkPackage());
  console.log('Package acceptance passed on the page and in the dedicated worker');
} finally {
  for (const store of stores.values()) store.release();
  await browser?.close();
  await site?.close();
  server.close();
}
