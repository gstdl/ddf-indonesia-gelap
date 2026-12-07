// Capture the rendered layout of every slide of 20261208_DDF.html into tmp/ddf/layout.json, plus 1280x720 reference
// screenshots in tmp/ddf/ref/ for calibrate.py verify (screenshots are only compared against, never put in the deck).
// Runs in omp's JavaScript eval (WebKit, the `browser` global): %load or paste this file.
const fs = require("fs");
const crypto = require("crypto");
const path = require("path");
const root = path.resolve(".");
const deckFile = "file://" + path.join(root, "presentations/2026-12-08/20261208_DDF.html");
const extractor = fs.readFileSync(path.join(root, "presentations/2026-12-08/pptx/extract_layout.js"), "utf8");
fs.mkdirSync(path.join(root, "tmp/ddf/ref"), { recursive: true });

const tab = await browser.open({ name: "pptx-capture", url: deckFile });
const result = await tab.run(async ({ page }, deckFile, extractor) => {
  await page.setViewport({ width: 1280, height: 720, deviceScaleFactor: 1 });
  const count = await page.evaluate(() => document.querySelectorAll(".slide").length);
  const slides = [], shots = [];
  for (let i = 1; i <= count; i++) {
    await page.goto(deckFile + "#" + i, { waitUntil: "load" });
    await page.reload({ waitUntil: "load" });
    await page.evaluate(async () => {
      await document.fonts.ready;
      await Promise.all([...document.images].map((im) => (im.complete ? 0 : new Promise((r) => { im.onload = im.onerror = r; }))));
    });
    await new Promise((r) => setTimeout(r, 800));
    // The deck changes slide on any click or arrow key in its window, so check the active slide around both steps.
    const active = () => page.evaluate(() => [...document.querySelectorAll(".slide")].findIndex((s) => s.classList.contains("active")) + 1);
    if ((await active()) !== i) throw new Error(`slide ${i} expected, ${await active()} active before capture`);
    shots.push(await page.screenshot({ encoding: "base64" }));
    slides.push(await page.evaluate(extractor));
    if ((await active()) !== i) throw new Error(`slide ${i} expected, ${await active()} active after capture`);
  }
  return { slides, shots };
}, { args: [deckFile, extractor], timeout: 300 });
await browser.close({ name: "pptx-capture" });

// Store each image once, keyed by content hash.
const images = {};
const key = (src) => { const h = crypto.createHash("sha1").update(src).digest("hex").slice(0, 16); images[h] = src; return h; };
for (const slide of result.slides) {
  slide.background.src = key(slide.background.src);
  for (const item of slide.items) if (item.k === "img") item.src = key(item.src);
}
fs.writeFileSync(path.join(root, "tmp/ddf/layout.json"), JSON.stringify({ images, slides: result.slides }));
result.shots.forEach((b64, i) => fs.writeFileSync(path.join(root, `tmp/ddf/ref/slide_${String(i + 1).padStart(2, "0")}.png`), Buffer.from(b64, "base64")));
console.log(`captured ${result.slides.length} slides, ${Object.keys(images).length} images`);
