// Plays whole matches on trix.html the way a person does, choosing at random, and prints what the
// page showed as JSON. test_table.py runs this and checks everything against the engine.
//
//   node tests/play_by_mouse.js '[{"seed": 7, "rules": {"redeal": false}, "players": ["person", "simple", "search", "simple"], "by": "mouse"}]'
//
// With "by": "bots" the rule-based players play the match among themselves, without showing it. With
// "by": "networks" the trained networks from the file "networks" play two deals of it. If they are not
// "patient", they think as little as on a slow phone. With "by": "visitor" someone plays a match on the
// page online, from the folder "site", and the answer has what the page sent.

const fs = require("node:fs");
const http = require("node:http");
const path = require("node:path");
const { chromium } = require("playwright");

const PAGE = `file://${path.resolve(__dirname, "../trix.html")}`;
const SCREENS = {
  mouse: { viewport: { width: 1200, height: 700 } },
  keyboard: { viewport: { width: 720, height: 600 } },
  finger: { viewport: { width: 390, height: 780 }, hasTouch: true, isMobile: true },
};

/** What the page shows once it waits for a person. Runs in the page, and reads what a person sees. */
function look() {
  const panel = document.querySelector("#panel:not([hidden])");
  const elements = [...document.querySelectorAll(".card.can"), ...(panel?.querySelectorAll("button:enabled") ?? [])];
  if (!elements.length) return null;

  const number = (cell) => Number(cell.textContent.replace("−", "-"));
  const row = (tr) => [tr.cells[0].firstChild.textContent.trim(), ...[...tr.cells].slice(1).map(number)];
  const suit = (use) => "CDHS"[use.getAttribute("href").at(-1)];
  const face = (card) => card.querySelector("text").textContent.replace("10", "T") + suit(card.querySelector("use"));
  const words = (button) => button.querySelector("strong")?.textContent ?? button.textContent;
  // Near the corner, which stays visible when another card covers the rest.
  const corner = (element) => {
    const { x, y, width, height } = element.getBoundingClientRect();
    return [x + width * 0.12, y + height * 0.2];
  };
  const save = localStorage.getItem("trix-match");
  const barred = document.querySelector(".card.cannot");
  return {
    save,
    made: JSON.parse(save).moves.length,
    title: panel?.querySelector("h2").textContent,
    choices: elements.map((element) => (element.matches(".card") ? face : words)(element)),
    corners: elements.map(corner),
    covered: elements.filter((element) => !element.contains(document.elementFromPoint(...corner(element)))).length,
    barred: barred && corner(barred),
    hint: elements.findIndex((element) => element.matches(".hinted")),
    expected: elements.map((element) => element.dataset.expected?.replace("−", "-") ?? null),
    result: [...(panel?.querySelectorAll("tbody tr") ?? [])].map(row),
    sheet: [...document.querySelectorAll("#pad :is(tbody, tfoot) tr")].map(row),
    plates: [...document.querySelectorAll(".seat .total")].map(number),
  };
}

/** Lets everyone think to the end, however busy this computer is, so that the engine can check the moves. */
const wait = (page, patience = Infinity) => page.evaluate((patience) => (THINKING.patience = patience), patience);

async function play(browser, { seed, rules, players, by }) {
  const context = await browser.newContext(SCREENS[by]);
  context.setDefaultTimeout(5000);
  await context.addInitScript(`globalThis.look = ${look}`);
  const page = await context.newPage();
  const problems = [];
  page.on("pageerror", (error) => problems.push(error.message));
  const check = (condition, message) => condition || problems.push(message);

  let dice = seed;
  const random = (below) => (dice = (dice * 48271) % 2147483647) % below;
  const press = async (target) => {
    if (by === "mouse") return target.click();
    if (by === "finger") return target.tap();
    for (let i = 0; i < 100 && !(await target.evaluate((element) => element === document.activeElement)); i++) {
      await page.keyboard.press("Tab");
    }
    return page.keyboard.press("Enter");
  };
  const button = (name) => page.getByRole("button", { name, exact: true });
  const command = async (name) => {
    if (await button("Menu").isVisible()) await press(button("Menu"));
    await press(button(name));
  };
  /** Waits until the page wants something else from a person than `before`, in this match. */
  const waiting = (before) => page.evaluate(([seed, save, title]) => new Promise((done, fail) => {
    const check = () => {
      const now = look();
      if (now?.save.startsWith(`{"seed":${seed},`) && (now.save !== save || now.title !== title)) done(now);
      else setTimeout(check, 1);
    };
    check();
    setTimeout(() => fail(new Error("nothing happens any more")), 5000);
  }), [seed, before?.save, before?.title]);

  let last = [0, 0];
  const choose = async ({ choices, corners }) => {
    let choice = random(choices.length);
    if (by === "finger") {
      // Two quick taps on one spot count as a double tap, which plays only once.
      const isFar = ([x, y]) => Math.hypot(x - last[0], y - last[1]) > 60;
      const far = [...choices.keys()].filter((i) => isFar(corners[i]));
      if (far.length) choice = far[random(far.length)];
      else await page.waitForTimeout(400);
      last = corners[choice];
      await page.touchscreen.tap(...last);
    } else if (by === "mouse") {
      await page.mouse.click(...corners[choice]);
    } else {
      await press(page.locator(".card.can, #panel button:enabled").nth(choice));
    }
  };

  await page.goto(PAGE);
  await wait(page);
  await command("Settings");
  await page.getByLabel("At once").check();
  for (const [seat, kind] of players.entries()) await page.locator(`#player-${seat}`).selectOption(kind);
  await press(button("Done"));
  await command("New match");
  for (const [rule, value] of Object.entries(rules)) {
    if (rule === "contract_order") await page.locator("#rule-order").selectOption(value.join(","));
    else await page.locator(`#rule-${rule}`).setChecked(value);
  }
  await page.locator("#seed").fill(String(seed));
  await press(button("Start"));

  const [turns, deals] = [[], []];
  let now = await waiting();
  while (now.choices[0] !== "New match") {
    if (now.choices[0] === "Next deal") {
      deals.push([now.title, now.result]);
      const before = now;
      if (deals.length === 3) await page.reload().then(() => wait(page));
      else await press(button("Next deal"));
      now = await waiting(before);
      check(String(now.sheet) === String(before.sheet), "the score sheet changed between two deals");
      continue;
    }
    check(!now.covered, "something that can be chosen lies under something else");
    if (random(8) === 0) {
      await press(button("Hint"));
      now = await (await page.waitForFunction(() => look().hint >= 0 && look())).jsonValue();
    }
    if (now.barred && by === "mouse" && random(8) === 0) {
      await page.mouse.click(...now.barred);
      check((await page.evaluate(look)).save === now.save, "a card that is not allowed was played");
    }
    turns.push(now);
    await choose(now);
    let next = await waiting(now);
    if (now.choices.length > 1 && random(8) === 0) {
      await press(button("Take back"));
      const back = await waiting(next);
      check(back.save === now.save, "taking a move back led somewhere else");
      await choose(back);
      next = await waiting(back);
    }
    now = next;
  }
  const end = now;

  await command("Save or load");
  const save = await page.locator("#match-text").inputValue();
  const other = await context.newPage();
  await other.goto(PAGE);
  await other.evaluate(() => document.getElementById("save").click());
  const before = await other.evaluate(() => game.save());
  await other.locator("#match-text").fill(save.replace('"moves":[', '"moves":["2C",'));
  await other.locator("#load").click();
  check((await other.evaluate(() => game.save())) === before, "a text that does not work changed the match");
  await other.locator("#match-text").fill(save);
  await other.locator("#load").click();
  const loaded = await (await other.waitForFunction(() => look())).jsonValue();
  check(String(loaded.sheet) === String(end.sheet), "a loaded match has another score sheet");

  await context.close();
  return { save, turns, deals, end, problems };
}

async function playAmongBots(browser, { seed, rules }) {
  const page = await browser.newPage();
  await page.goto(PAGE);
  const save = await page.evaluate(async ([seed, rules]) => {
    await game.open();
    game.start(seed, { ...USUAL_RULES, ...rules });
    while (game.look().phase !== "over") {
      game.play(game.guess(false));
      game.deal();
    }
    return game.save();
  }, [seed, rules]);
  await page.close();
  return { save };
}

async function playAmongNetworks(browser, { seed, networks, patient }) {
  const page = await browser.newPage();
  await page.goto(PAGE);
  await wait(page, patient ? Infinity : 0);
  await page.getByRole("button", { name: "Settings" }).click();
  await page.getByLabel("At once").check();
  const note = async (file) => {
    await page.locator("#networks").setInputFiles(file);
    await page.waitForFunction((before) => document.getElementById("networks-note").textContent !== before, notes.at(-1));
    notes.push(await page.locator("#networks-note").textContent());
  };
  const notes = [await page.locator("#networks-note").textContent()];
  await note(__filename);
  await note(networks);
  await page.locator("#player-0").selectOption("network");
  const players = await page.locator("#players select").evaluateAll((all) => all.map((one) => one.value));
  await page.getByRole("button", { name: "Done" }).click();
  await page.evaluate((seed) => newMatch(seed, USUAL_RULES), seed);
  await page.getByRole("button", { name: "Next deal" }).click({ timeout: 60_000 });
  await page.waitForFunction(() => now.phase === "deal" && now.deal === 2, null, { timeout: 60_000 });
  const save = await page.evaluate(() => game.save());
  await page.close();
  return { save, notes, players };
}

/**
 * Serves the page online as Vercel does, but nothing works at first: the networks break off halfway, or
 * are not there at all as long as `missing` is true, and the first match does not get through.
 */
async function serve(site, state) {
  const server = http.createServer(async (request, response) => {
    const file = path.join(site, request.url === "/" ? "index.html" : request.url);
    if (request.method === "POST") {
      let text = "";
      for await (const piece of request.setEncoding("utf8")) text += piece;
      state.sent.push([request.url, text]);
      return response.writeHead(state.sent.length === 1 ? 500 : 204).end();
    }
    if (!fs.existsSync(file) || (state.missing && request.url === "/network.trix")) return response.writeHead(503).end();
    const bytes = fs.readFileSync(file);
    const type = file.endsWith(".html") ? "text/html" : "application/octet-stream";
    if (type === "text/html") return response.writeHead(200, { "content-type": type }).end(bytes);
    const { range } = request.headers;
    state.asked.push(range ?? "all");
    const start = Number(range?.match(/^bytes=(\d+)-$/)[1] ?? 0);
    response.writeHead(range ? 206 : 200, { "content-type": type, "content-length": bytes.length - start, etag: range ? '"7"' : 'W/"7"' });
    if (state.asked.length > 1) return response.end(bytes.subarray(start));
    response.write(bytes.subarray(0, bytes.length / 2), () => setTimeout(() => response.destroy(), 200));
  });
  await new Promise((done) => server.listen(0, "127.0.0.1", done));
  return server;
}

/** Plays among simple players on the page online. */
async function playOnline(browser, { seed, site, name, agrees, missing }) {
  const state = { sent: [], asked: [], missing };
  const server = await serve(site, state);
  const page = await browser.newPage();
  await page.goto(`http://127.0.0.1:${server.address().port}/`);
  await page.getByLabel("Your name, if you like").fill(name);
  await page.getByRole("button", { name: agrees ? "Send my matches" : "Don't send" }).click();
  let without = null;
  if (missing) {
    await page.getByRole("button", { name: "Try again" }).click();
    await page.getByRole("button", { name: "Play the simpler players" }).click();
    await page.waitForFunction(() => document.querySelector("#panel [data-move]:enabled, .card.can"));
    without = await page.evaluate(() => [trained, version, ...options.players]);
    state.missing = false;
    await page.reload();
  }
  await page.waitForFunction(() => trained && document.querySelector("#panel [data-move]:enabled, .card.can"));
  const seats = await page.evaluate(() => options.players);
  await page.evaluate((seed) => {
    Object.assign(options, { speed: "instant", players: ["person", "simple", "simple", "simple"] });
    newMatch(seed, USUAL_RULES);
  }, seed);

  /** Plays the first legal move until this many deals are over. */
  const playTo = (deals) => page.evaluate(async (deals) => {
    while (!(isOver() && !settling && now.deal === deals)) {
      document.querySelector("#next, #panel [data-move]:enabled, .card.can")?.click();
      await new Promise((done) => setTimeout(done));
    }
  }, deals);
  const arrived = (count) => page.waitForFunction((count) => !count || record.arrived === now.moves.length, count);
  await playTo(5);
  await arrived(agrees);
  await page.reload();
  await page.waitForFunction(() => trained && document.querySelector("#panel [data-move]:enabled, .card.can"));
  await page.evaluate(() => $("hint").click());
  await page.waitForFunction(() => advice);
  await playTo(20);
  await arrived(agrees);
  const save = await page.evaluate(() => game.save());
  // Whoever loads a match only to look at it sends nothing.
  await page.evaluate((save) => {
    $("match-text").value = save;
    loadMatch();
  }, save);
  await page.waitForTimeout(500);
  await page.close();
  server.close();
  return { seats, sent: state.sent, asked: state.asked, without, save };
}

(async () => {
  const browser = await chromium.launch();
  const ways = { bots: playAmongBots, networks: playAmongNetworks, visitor: playOnline };
  const playOne = (match) => (ways[match.by] ?? play)(browser, match);
  const matches = await Promise.all(JSON.parse(process.argv[2]).map(playOne));
  await browser.close();
  console.log(JSON.stringify(matches));
})();
