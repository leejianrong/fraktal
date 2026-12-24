// Open the web export in a browser, wait for a live session to show up, print what the page reports.
//   node scripts/godot/web_probe.mjs chromium|firefox URL [SCREENSHOT.png]
// Needs playwright-core (set PLAYWRIGHT_CORE to its index.mjs) and, for Chromium, Google Chrome.
// The page publishes window.fraktalStatus once a second (godot/scripts/main.gd: _web_status).
// Exit 0 when frames arrived, a command was acknowledged and nothing errored; 1 otherwise.
import { pathToFileURL } from 'node:url';
const core = process.env.PLAYWRIGHT_CORE || 'playwright-core';
const { chromium, firefox } = await import(core.startsWith('/') ? pathToFileURL(core).href : core);
const [which, url, shot] = process.argv.slice(2);
const t0 = Date.now();
const browser = which === 'firefox'
  ? await firefox.launch({ headless: true })
  : await chromium.launch({ headless: true, channel: 'chrome',
      args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] });
const page = await browser.newPage({ viewport: { width: 960, height: 540 } });
const logs = [];
page.on('console', (m) => logs.push(m.text()));
page.on('pageerror', (e) => logs.push('PAGEERROR ' + e.message));
await page.goto(url);
let status = null, firstFrame = null;
for (let i = 0; i < 120; i++) {
  await page.waitForTimeout(1000);
  status = await page.evaluate(() => window.fraktalStatus || null);
  if (status && status.frames > 0 && firstFrame === null) firstFrame = (Date.now() - t0) / 1000;
  if (status && status.frames > 30 && status.acks > 0) break;
}
await page.waitForTimeout(3000);
const later = await page.evaluate(() => window.fraktalStatus || null);
if (shot) await page.screenshot({ path: shot });
const ok = !!later && later.frames > 30 && later.acks > 0 && later.errors.length === 0
  && later.tick > (status?.tick ?? 0) && later.cars + later.people > 0;
console.log(JSON.stringify({ browser: which, ok, first_frame_s: firstFrame, status: later, logs: logs.slice(-5) }));
await browser.close();
process.exit(ok ? 0 : 1);
