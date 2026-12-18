// node record-agent.js URL OUTDIR [--prompt-file F] [--allow-wait-s 1.2] [--end-s 90] [--preview-s 6] [--monitor-s 0]
// (npm i playwright-core; uses the installed Edge.)  Encode: python3 concat.py OUTDIR, then ffmpeg as in README.md.
// The 2.1 scene: a prompt typed at a person's pace, the model's plan, its files, a command's card answered with Allow,
// the answer and its chart, the script opened in the Preview and run there, then the Monitor.  PNG frames of a CDP
// screencast at 1920x1200 with their timestamps (frames.json); marks.json has when each step happened.
// While the prompt is typed nothing else runs, so every frame is kept (no keystroke is lost); once it is sent the
// screencast keeps one frame in four, so the capture leaves the CPU to the engine (see README.md).
let pw; try { pw = require('playwright'); } catch (e) { pw = require('playwright-core'); }
const fs = require('fs'), path = require('path');
const [url, out] = process.argv.slice(2);
const opt = (k, d) => { const i = process.argv.indexOf(k); return i > 0 ? process.argv[i + 1] : d; };
const num = (k, d) => Number(opt(k, d));
const SCALE = num('--scale', 1.5), ALLOW_WAIT = num('--allow-wait-s', 1.2), END_S = num('--end-s', 150);
const PREVIEW_S = num('--preview-s', 6), MON_S = num('--monitor-s', 0), CHANNEL = opt('--channel', 'msedge');
const PROMPT = opt('--prompt-file') ? fs.readFileSync(opt('--prompt-file'), 'utf8').trim()
  : 'Make expenses.csv with a month of sample expenses and a Python script that writes chart.html: a dark SVG chart with a tall vertical bar per category filling the window, data as JSON. Run it.';

(async () => {
  fs.mkdirSync(out, { recursive: true });
  const b = await pw.chromium.launch({ channel: CHANNEL === 'none' ? undefined : CHANNEL, headless: true,
    args: [`--force-device-scale-factor=${SCALE}`, '--lang=en-US'] });
  const ctx = await b.newContext({ viewport: { width: 1280, height: 800 }, deviceScaleFactor: SCALE, colorScheme: 'dark', locale: 'en-US' });
  const p = await ctx.newPage();
  await p.goto(url); await p.waitForSelector('#composer-input', { timeout: 120000 });
  await p.getByText('Ready', { exact: true }).first().waitFor({ timeout: 600000 });
  await p.waitForTimeout(1500);
  await p.locator('.think-chip').first().click();                                // thinking Off for this chat
  await p.locator('.think-pop__track').focus(); await p.keyboard.press('Home'); await p.waitForTimeout(200);
  await p.keyboard.press('Escape'); await p.waitForTimeout(300);
  await p.locator('#composer-input').focus();
  await p.screenshot({ path: path.join(out, 'before.png') });
  await p.mouse.move(1270, 790);

  const cdp = await ctx.newCDPSession(p);
  const frames = []; let n = 0, waiters = [];
  cdp.on('Page.screencastFrame', (f) => {
    const name = `f${String(n++).padStart(5, '0')}.png`;
    fs.writeFileSync(path.join(out, name), Buffer.from(f.data, 'base64'));
    frames.push({ name, t: f.metadata.timestamp });
    cdp.send('Page.screencastFrameAck', { sessionId: f.sessionId }).catch(() => {});
    const w = waiters; waiters = []; w.forEach((r) => r());
  });
  const nextFrame = (ms) => new Promise((r) => { waiters.push(r); setTimeout(r, ms); });
  const cast = (every) => cdp.send('Page.startScreencast', { format: 'png', maxWidth: Math.round(1280 * SCALE),
    maxHeight: Math.round(800 * SCALE), everyNthFrame: every });
  const t0 = Date.now(), marks = [];
  const mark = (m) => { const s = (Date.now() - t0) / 1000; marks.push({ s, m }); console.log(s.toFixed(2), m); };

  await cast(1);
  await p.waitForTimeout(600);
  await p.locator('#composer-input').click();
  for (const ch of PROMPT) {                                                     // a person typing: uneven keys, short stops
    const k0 = Date.now();
    await p.keyboard.type(ch);
    await nextFrame(250);                                                        // this keystroke is on a frame
    let d = 30 + Math.random() * 30;
    if (ch === ' ') d += Math.random() * 70;
    if (ch === ',' || ch === '.') d += 120 + Math.random() * 100;
    if (Math.random() < 0.03) d += 150 + Math.random() * 150;
    const left = d - (Date.now() - k0);
    if (left > 0) await p.waitForTimeout(left);
  }
  await p.waitForTimeout(400);
  await cdp.send('Page.stopScreencast'); await cast(4);
  mark('send');
  await p.keyboard.press('Enter');

  // the answer: each command's card gets Allow after a moment (as a person reads it); done when the Stop button has
  // been gone for 2.5 s with no card waiting
  let idleSince = 0, allows = 0;
  await p.locator('.send--stop').waitFor({ timeout: 30000 }).catch(() => {});
  while ((Date.now() - t0) / 1000 < END_S) {
    const ask = p.locator('[data-a="ask-once"]').last();
    if (await ask.isVisible().catch(() => false)) {
      mark('card'); await p.waitForTimeout(ALLOW_WAIT * 1000);
      await ask.click().catch(() => {}); allows++; mark('allow'); idleSince = 0;
      await p.mouse.move(1270, 790);
      continue;
    }
    const busy = await p.locator('.send--stop').isVisible().catch(() => false);
    if (busy) idleSince = 0; else if (!idleSince) idleSince = Date.now(); else if (Date.now() - idleSince > 2500) break;
    await p.waitForTimeout(150);
  }
  mark(`answered, ${allows} allowed`);
  await p.waitForTimeout(1500);

  // the script in the Preview, run there
  const page = p.locator('button[data-a="made-open"][data-made$=".html"]').first();
  const py = p.locator('button[data-a="made-open"][data-made$=".py"]').first();
  if (PREVIEW_S > 0 && await p.locator('.pv').isVisible().catch(() => false)) {   // it opened by itself on a picture
    mark('preview open'); await p.waitForTimeout(PREVIEW_S * 1000);
  } else if (PREVIEW_S > 0 && await page.isVisible().catch(() => false)) {        // the page the script made
    await page.scrollIntoViewIfNeeded().catch(() => {});
    await page.click(); mark('preview page'); await p.mouse.move(1270, 790); await p.waitForTimeout(PREVIEW_S * 1000);
  } else if (PREVIEW_S > 0 && await py.isVisible().catch(() => false)) {
    await py.scrollIntoViewIfNeeded().catch(() => {});
    await py.click(); mark('preview'); await p.waitForTimeout(1500);
    const run = p.locator('.pv button:has-text("Run")').first();
    if (await run.isVisible().catch(() => false)) { await run.click(); mark('run'); }
    await p.mouse.move(1270, 790);
    await p.waitForTimeout(PREVIEW_S * 1000);
  }

  if (MON_S > 0) {
    await p.getByRole('button', { name: 'Monitor' }).first().click(); mark('monitor');
    await p.mouse.move(1270, 790);
    await p.waitForTimeout(MON_S * 1000);
  }
  mark('end');
  await cdp.send('Page.stopScreencast');
  await p.waitForTimeout(300);
  await p.screenshot({ path: path.join(out, 'after.png') });
  fs.writeFileSync(path.join(out, 'frames.json'), JSON.stringify(frames));
  fs.writeFileSync(path.join(out, 'marks.json'), JSON.stringify(marks, null, 1));
  console.log(frames.length, 'frames');
  await b.close();
})();
