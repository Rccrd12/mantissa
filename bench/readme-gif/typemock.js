const { chromium } = require('playwright'); const fs = require('fs');
const PROMPT = 'Write a Python script that reads expenses.csv and prints the total spent per category, with type hints and unit tests.';
(async () => {
  const b = await chromium.launch({ args: ['--force-device-scale-factor=1.5', '--lang=en-US'] });
  const ctx = await b.newContext({ viewport: { width: 1280, height: 800 }, deviceScaleFactor: 1.5, colorScheme: 'dark', locale: 'en-US' });
  const p = await ctx.newPage(); await p.goto('http://127.0.0.1:8090/'); await p.waitForSelector('#composer-input'); await p.waitForTimeout(1500);
  await p.locator('#composer-input').click(); await p.mouse.move(1270, 790);
  fs.mkdirSync('/tmp/gifwork/mock', { recursive: true });
  const meta = [];
  for (let i = 0; i <= PROMPT.length; i++) {
    if (i > 0) await p.keyboard.type(PROMPT[i - 1]);
    await p.waitForTimeout(60);
    const bb = await p.locator('#composer-input').boundingBox();
    await p.screenshot({ path: `/tmp/gifwork/mock/p${String(i).padStart(3, '0')}.png` });
    meta.push({ i, bb });
  }
  fs.writeFileSync('/tmp/gifwork/mock/meta.json', JSON.stringify(meta));
  await b.close();
})();
