// node record.js URL OUTDIR --write-s 11 --monitor-s 8   (npm i playwright-core; uses the installed Edge)
// Encode: python3 concat.py OUTDIR; ffmpeg -f concat -safe 0 -i OUTDIR/list.txt -vf "fps=12.5,split[a][b];[a]palettegen=max_colors=256:stats_mode=full[p];[b][p]paletteuse=dither=none:diff_mode=rectangle" mantissa-demo.gif
// Records Mantissa's chat, then its Monitor, as PNG frames (CDP screencast, 1920x1200) with timestamps (frames.json).
let pw; try { pw = require('playwright'); } catch (e) { pw = require('playwright-core'); }
const fs = require('fs'), path = require('path');
const [url, out] = process.argv.slice(2);
const arg = (k, d) => { const i = process.argv.indexOf(k); return i > 0 ? Number(process.argv[i + 1]) : d; };
const SCALE = arg('--scale', 1.5), WRITE_S = arg('--write-s', 16), MON_S = arg('--monitor-s', 8);
const PROMPT = 'Write a Python script that reads expenses.csv and prints the total spent per category, with type hints and unit tests.';
(async () => {
  fs.mkdirSync(out, { recursive: true });
  const b = await pw.chromium.launch({ channel: 'msedge', headless: true, args: [`--force-device-scale-factor=${SCALE}`, '--lang=en-US'] });
  const ctx = await b.newContext({ viewport: { width: 1280, height: 800 }, deviceScaleFactor: SCALE, colorScheme: 'dark', locale: 'en-US' });
  const p = await ctx.newPage();
  await p.goto(url); await p.waitForSelector('#composer-input', { timeout: 120000 });
  await p.getByText('Ready', { exact: true }).first().waitFor({ timeout: 600000 });
  await p.waitForTimeout(1500);
  await p.locator('.think-chip, [aria-label^="Thinking:"]').first().click();      // thinking Off for this chat
  await p.locator('.think-pop__track').focus(); await p.keyboard.press('Home'); await p.waitForTimeout(200);
  await p.keyboard.press('Escape'); await p.waitForTimeout(300);
  await p.locator('#composer-input').focus();
  await p.screenshot({ path: path.join(out, 'before.png') });
  await p.mouse.move(1270, 790);
  const cdp = await ctx.newCDPSession(p);
  const frames = []; let n = 0;
  cdp.on('Page.screencastFrame', (f) => {
    const name = `f${String(n++).padStart(5, '0')}.png`;
    fs.writeFileSync(path.join(out, name), Buffer.from(f.data, 'base64'));
    frames.push({ name, t: f.metadata.timestamp });
    cdp.send('Page.screencastFrameAck', { sessionId: f.sessionId }).catch(() => {});
  });
  await cdp.send('Page.startScreencast', { format: 'png', maxWidth: Math.round(1280 * SCALE), maxHeight: Math.round(800 * SCALE), everyNthFrame: 4 });
  const t0 = Date.now(), mark = (m) => console.log(((Date.now() - t0) / 1000).toFixed(2), m);
  await p.waitForTimeout(600);
  await p.locator('#composer-input').click();
  for (const ch of PROMPT) {                                                   // a person typing: uneven keys, short stops
    await p.keyboard.type(ch);
    let d = 25 + Math.random() * 30;
    if (ch === ' ') d += Math.random() * 70;
    if (ch === ',' || ch === '.') d += 120 + Math.random() * 100;
    if (Math.random() < 0.03) d += 150 + Math.random() * 150;
    await p.waitForTimeout(d);
  }
  await p.waitForTimeout(400); mark('send');
  await p.keyboard.press('Enter');
  await p.waitForTimeout(WRITE_S * 1000); mark('monitor');
  await p.getByRole('button', { name: 'Monitor' }).or(p.locator('a:has-text("Monitor")')).first().click();
  await p.mouse.move(1270, 790);
  await p.waitForTimeout(MON_S * 1000); mark('end');
  await cdp.send('Page.stopScreencast');
  await p.waitForTimeout(300);
  fs.writeFileSync(path.join(out, 'frames.json'), JSON.stringify(frames));
  console.log(frames.length, 'frames');
  await b.close();
})();
