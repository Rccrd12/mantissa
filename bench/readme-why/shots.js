// The README's "Why Mantissa" pictures of the app: node shots.js FOLDER OUT, with serve/ui_dev.py --browser and
// scene.py running and FOLDER/models.json written by models.py.  No measured speed is in them: the engine is the mock.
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
  await p.waitForTimeout(500);
  await p.mouse.click(1218, 197);                      // the first model, closed
  await p.mouse.move(700, 700);
  await shot(p, "why-models", 312, 26, 954, 494);
  p = await open({viewport: {width: 390, height: 780}, isMobile: true, hasTouch: true});
  await shot(p, "phone-1");
  await p.getByText("Switch").first().tap();
  await shot(p, "phone-2");

  // scene.py's two scenes
  const c = await browser.newContext({viewport: {width: 1280, height: 860}, deviceScaleFactor: 2, locale: "en-US", colorScheme: "dark"});
  p = await c.newPage();
  p.setDefaultTimeout(5000);
  await p.goto("http://127.0.0.1:8091/");
  await p.waitForTimeout(1500);
  const say = async (text) => { await p.locator("textarea").first().fill(text); await p.keyboard.press("Enter"); };
  await say("Fix expenses.py and its README");
  await p.getByText("Review and put back").first().click({timeout: 15000});
  for (let i = 0; i < 2; i++) { await p.getByRole("dialog").getByText("Show changes").last().click(); await p.waitForTimeout(400); }
  await p.getByRole("dialog").screenshot({path: `${out}/why-files.png`});
  await p.keyboard.press("Escape");
  await say("Install matplotlib");
  const allow = await p.getByRole("button", {name: "Allow", exact: true}).boundingBox();
  await shot(p, "why-ask", 390, allow.y - 210, 794, 255);
  await browser.close();
})();
