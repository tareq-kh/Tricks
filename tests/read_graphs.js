// Opens the graphs in a browser and prints what they show, before and after a new line in the log.
const { chromium } = require("playwright");
const fs = require("fs");

const [address, log, line] = process.argv.slice(2);

function shown() {
  const texts = (query) => [...document.querySelectorAll(query)].map((node) => node.innerText.replace(/\s+/g, " "));
  return {
    state: document.getElementById("state").textContent,
    tiles: texts("#tiles > div"),
    waiting: texts(".waiting"),
    dots: [...document.querySelectorAll("#exams svg")].map((svg) => svg.querySelectorAll("circle").length),
    charts: [...document.querySelectorAll("svg")].map((svg) => svg.getAttribute("aria-label")),
    exams: [...document.querySelectorAll("#exam-table tr")].slice(1).map((row) => [...row.cells].map((cell) => cell.textContent)),
  };
}

(async () => {
  const browser = await chromium.launch();
  const page = await browser.newPage();
  const errors = [];
  page.on("pageerror", (error) => errors.push(error.message));
  await page.goto(address);
  await page.waitForSelector("#main:not([hidden])");
  const before = await page.evaluate(shown);
  fs.appendFileSync(log, line);
  await page.evaluate(() => update());
  const after = await page.evaluate(shown);
  await page.locator("#exams svg").first().hover();
  const tip = await page.innerText("#tip");
  await page.getByRole("link", { name: "Play against the newest networks" }).click();
  await page.waitForFunction(() => typeof now !== "undefined" && now);
  const table = await page.evaluate(() => ({ trained, players: options.players }));
  await browser.close();
  console.log(JSON.stringify({ before, after, tip, table, errors }));
})();
