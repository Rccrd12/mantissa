// The README's "Why Mantissa" pictures of the app: node shots.js FOLDER OUT, with serve/ui_dev.py --browser running and
// FOLDER/models.json written by models.py.  No answer and no speed is in them, since the engine is the mock.
const {chromium} = require("playwright");
const fs = require("fs");
const [folder, out] = process.argv.slice(2);
const list = JSON.parse(fs.readFileSync(`${folder}/models.json`));
const URL = "http://127.0.0.1:8090/";

(async () => {
  const browser = await chromium.launch();
  const open = async (options) => {
    const context = await browser.newContext({deviceScaleFactor: 2, locale: "en-US", colorScheme: "dark", ...options});
    const p = await context.newPage();
    p.setDefaultTimeout(5000);
    const add = (path, more) => p.route(path, async (r) => r.fulfill({json: {...await (await r.fetch()).json(), ...more}}));
    await add("**/api/models", {...list, running: list.models[0].file, can_unload: true, restarts: true,
                                gpus: [{index: 0, name: "NVIDIA GeForce RTX 5070 Laptop GPU", vram_gb: 8}]});
    await add("**/health", {max_context: 65536, images: true, version: "2.2.0"});
    await p.goto(URL);
    await p.waitForTimeout(1500);
    return p;
  };
  const shot = async (p, name, x, y, width, height) => {
    await p.waitForTimeout(800);
    await p.screenshot({path: `${out}/${name}.png`, ...(width ? {clip: {x, y, width, height}} : {})});
  };
  const button = (p, name) => p.getByRole("button", {name}).first().click();

  let p = await open({viewport: {width: 1280, height: 800}});
  await shot(p, "why-simple", 330, 165, 920, 425);
  await button(p, "Models");
  await shot(p, "why-your-pc", 331, 112, 917, 478);
  await p.mouse.click(1218, 197);                      // the first model, closed
  await p.mouse.move(700, 700);
  await shot(p, "why-models", 312, 26, 954, 494);
  p = await open({viewport: {width: 1280, height: 800}});
  await button(p, "Settings");
  await p.getByText("Model tools").first().click();
  await shot(p, "why-private", 402, 36, 772, 360);
  p = await open({viewport: {width: 390, height: 780}, isMobile: true, hasTouch: true});
  await shot(p, "phone-1");
  await p.getByText("Switch").first().tap();
  await shot(p, "phone-2");
  await browser.close();
})();
