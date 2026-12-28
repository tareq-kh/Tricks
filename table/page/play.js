// How the match runs: the other players' turns, your clicks, the questions and the buttons.

// For each speed, in milliseconds: how long a player thinks, how long a full trick or a spoken word
// stays, and how long a card takes to move.
const SPEEDS = {
  slow: [1300, 2300, 450],
  normal: [550, 1200, 320],
  fast: [180, 550, 200],
  instant: [0, 0, 0],
};

// How many deals the search bot and the trained networks play out before they move. Where that takes
// longer than their patience, in milliseconds, they move with fewer.
const THINKING = { most: 500, least: 100, patience: 1000 };

const options = { speed: "normal", players: ["person", "search", "search", "search"], openHands: false, name: "" };
let now; // the match, as the engine describes it
let run = 0; // goes up whenever the match takes another course, which stops whatever was going on
let settling = false; // whether the last move is still being shown
let peeking = false; // whether the last trick is being shown again
let advice = null; // what the strongest player says about this turn, once you have asked for a hint
let trained = false; // whether there are trained networks. Without them, the search bot plays in their place
let version = ""; // which networks these are, as the server calls them
let question = ""; // what the panel says
let shownDeal = -1; // the deal whose cards were dealt on the screen
let byKeyboard = false; // whether the last thing pressed was a key
let hurry = () => {}; // ends the pause that is going on

const isPerson = (seat) => options.players[seat] === "person";
const isOver = () => now.phase === "deal" || now.phase === "over";
const isSecret = () => now.phase === "double" || now.phase === "redeal";
const isPlaying = () => now.phase === "tricks" || now.phase === "layout";
const mustPass = () => now.phase === "layout" && now.legal[0] === PASS;

/** Shows the match as it is now. */
function render() {
  const seat = now.to_move;
  const inTricks = Boolean(now.contract) && now.contract !== "trix";
  const count = now.plays.length;
  const start = count - (count % 4) - (peeking || (settling && count % 4 === 0) ? 4 : 0);
  const waits = !settling && !isOver() && isPerson(seat) && !mustPass();
  const plays = waits && !peeking && isPlaying();
  // Nobody may see that another player is being asked something. It looks like the owner's turn.
  const turn = isSecret() && !isPerson(seat) ? now.owner : seat;
  show(now, {
    rules: game.rules,
    open: SEATS.map((_, seat) => isPerson(seat) || options.openHands || (isOver() && !settling)),
    trick: inTricks ? now.plays.slice(Math.max(start, 0), start + 4) : [],
    turn: settling || isOver() ? null : turn,
    can: { cards: plays ? now.legal : [], hand: plays ? now.hands[seat] : [] },
    dealing: now.phase === "choose" && shownDeal !== now.deal,
  });
  if (now.phase === "choose") shownDeal = now.deal;
  ask(settling || peeking ? "" : openQuestion());
  showAdvice(advice);
  $("status").textContent = statusText();
  $("hint").disabled = !waits || peeking;
  $("back").disabled = lastChoice() < 0;
  $("replay").disabled = now.moves.length === 0;
  $("last").disabled = !inTricks || count < 4;
  $("last").setAttribute("aria-pressed", peeking);
  $("open-hands").setAttribute("aria-pressed", options.openHands);
}

function statusText() {
  const seat = now.to_move;
  if (settling && now.contract !== "trix" && now.plays.length && now.plays.length % 4 === 0) {
    const [taker] = winner(now.plays.slice(-4));
    return `${SEATS[taker]} ${taker === 0 ? "take" : "takes"} the trick`;
  }
  if (settling || isOver() || isSecret()) return "";
  if (!isPerson(seat)) return `${SEATS[seat]} to ${now.phase === "choose" ? "pick a contract" : "play"}`;
  const who = seat === 0 ? "" : `${SEATS[seat]}: `;
  if (advice && isPlaying()) return who + meaning();
  if (now.phase === "layout") return who + (mustPass() ? "Nothing fits, so you pass." : "Lay a card.");
  if (now.phase !== "tricks") return "";
  const inTrick = now.plays.length % 4;
  const hand = now.hands[seat];
  if (inTrick === 0) {
    const barred = hand.some((card) => suitOf(card) === 2) && !now.legal.some((card) => suitOf(card) === 2);
    return who + (barred ? "You lead. No hearts yet." : "You lead.");
  }
  const led = suitOf(now.plays.at(-inTrick)[1]);
  if (now.legal.every((card) => suitOf(card) === led)) return `${who}Follow ${SUIT_NAMES[led]}.`;
  const free = now.legal.length === hand.length;
  return `${who}No ${SUIT_NAMES[led]}: ${free ? "any card" : "a penalty card"}.`;
}

/** What the numbers of a hint are. Every contract comes sooner or later, so there only the difference counts. */
function meaning() {
  if (isPlaying() || now.phase === "double") return "Points you can expect from this deal";
  // The networks also count what the other contracts of this kingdom are worth.
  const until = trained && now.phase === "choose" ? ", by the end of this kingdom" : "";
  return `Points compared with the average player${until}`;
}

/** Lets the others play until a person has to decide or a deal is over. */
async function carryOn() {
  const mine = ++run;
  settling = peeking = false;
  advice = null;
  now = game.look();
  for (;;) {
    render();
    if (isOver()) {
      sendMatch();
      return;
    }
    if (isPerson(now.to_move) && !mustPass()) {
      // A clicked card is gone, and the focus with it. Someone at the keyboard needs it back.
      if (byKeyboard) document.querySelector("#panel [data-move]:enabled, .card.can")?.focus({ preventScroll: true });
      return;
    }
    // No pause while someone is asked in secret, or the pause would give it away.
    const [move] = await Promise.all([decide(mine), isSecret() || pause(SPEEDS[options.speed][0])]);
    if (mine !== run) return;
    await make(move, mine);
    if (mine !== run) return;
  }
}

/** What the computer does for the seat to move. Secret questions get an answer at once from everyone. */
async function decide(mine) {
  if (now.legal.length === 1) return now.legal[0];
  const player = options.players[now.to_move];
  return isSecret() || player === "simple" ? game.guess(player === "network") : think(mine, player === "network");
}

/** Thinks ahead, with the networks or as the search bot. It takes short steps, so that the page stays awake. */
async function think(mine, trained) {
  const late = performance.now() + THINKING.patience;
  let best;
  let deals = 0;
  const isDone = () => deals >= (performance.now() < late ? THINKING.most : THINKING.least);
  while (!isDone() && mine === run) {
    for (const end = performance.now() + 12; !isDone() && performance.now() < end; deals += 10) best = game.think(10, trained);
    await new Promise((done) => setTimeout(done));
  }
  return best;
}

/** Makes a move and gives everyone time to see it. */
async function make(move, mine) {
  const { to_move: seat, phase } = now;
  advice = null;
  game.play(move);
  now = game.look();
  remember();
  const isFull = phase === "tricks" && now.plays.length % 4 === 0;
  settling = isFull || move >= CHOOSE || isOver();
  peeking = false;
  tell(seat, move, phase);
  render();
  if (settling) await pause(SPEEDS[options.speed][1]);
  if (mine !== run) return;
  settling = false;
  if (move === REDEAL) {
    game.deal();
    now = game.look();
  }
}

const pause = (time) => new Promise((done) => {
  hurry = done;
  setTimeout(done, time);
});

/** Says aloud what others can hear: contracts, doubles, new cards and passes in Trix. */
function tell(seat, move, phase) {
  let words = "";
  if (move < PASS) $("news").textContent = `${SEATS[seat]}: ${nameOf(move)}`;
  else if (move === PASS && phase === "layout") words = "Pass";
  else if (move === REDEAL) words = "New cards!";
  else if (move >= CHOOSE && move < DOUBLE[46]) words = NAMES[CONTRACTS[move - CHOOSE]].full;
  else if (move > PASS) words = `Double ${signOf(+Object.keys(DOUBLE).find((card) => DOUBLE[card] === move))}`;
  if (!words) return;
  $("news").textContent = `${SEATS[seat]}: ${words}`;
  const bubble = document.querySelector(`#seat-${seat} .says`);
  bubble.textContent = words;
  bubble.classList.add("on");
  clearTimeout(bubble.timer);
  bubble.timer = setTimeout(() => bubble.classList.remove("on"), Math.max(SPEEDS[options.speed][1], 500));
}

/** Shows this in the panel, or closes it. A panel that stays the same keeps its focus. */
function ask(html) {
  $("panel").hidden = !html;
  if (html === question) return;
  question = html;
  $("panel").innerHTML = html;
  $("next")?.focus({ preventScroll: true });
}

/** What a person has to decide in the panel, or the result of a finished deal, as HTML. */
function openQuestion() {
  if (isOver()) return outcome();
  if (isPlaying() || !isPerson(now.to_move)) return "";
  const who = now.to_move === 0 ? "" : `${SEATS[now.to_move]}: `;
  const note = advice ? `<p class="note">${meaning()}</p>` : "";
  if (now.phase === "choose") {
    return `<h2>${who}${now.used.length ? "Pick your next contract" : "Your kingdom. Pick a contract"}</h2>${note}
      <div class="contracts">${CONTRACTS.map((contract, i) => `
        <button data-move="${CHOOSE + i}" ${now.legal.includes(CHOOSE + i) ? "" : "disabled"}>
          <b lang="ar">${NAMES[contract].arabic}</b><strong>${NAMES[contract].full}</strong><small>${priceOf(contract, game.rules)}</small>
        </button>`).join("")}</div>`;
  }
  if (now.phase === "redeal") {
    return `<h2>${who}Demand new cards?</h2>
      <p>You hold the lowest cards, so you may throw this deal in. The owner then picks a contract again.</p>
      <p>If you keep this hand, nobody learns anything.</p>${note}
      <div class="buttons"><button class="main" data-move="${REDEAL}">New cards</button><button data-move="${PASS}">Keep this hand</button></div>`;
  }
  const price = now.asked === 46 ? 75 : 25;
  return `<h2>${who}Double ${signOf(now.asked)}?</h2>
    <p>Everyone sees that you hold it. Whoever takes it loses ${2 * price}, and you win ${price}.</p>
    <p>${game.rules.own_double_pays_leader
      ? `If you win it yourself after someone else led, you lose ${2 * price} and they win ${price}.`
      : `If you win it yourself, you lose ${price}, as usual.`}</p>${note}
    <div class="buttons"><button class="main" data-move="${DOUBLE[now.asked]}">Double it</button><button data-move="${PASS}">Keep quiet</button></div>`;
}

/** The result of a deal, or of the whole match after the last one. */
function outcome() {
  const { contract, points, doubled } = now.results.at(-1);
  const taker = SEATS[now.captured.findIndex((cards) => cards.includes(46))];
  const holder = SEATS[doubled.findIndex((cards) => cards.includes(46))];
  const why = {
    king: `${taker} took K♥.${holder ? ` ${holder} had doubled it.` : ""}`,
    queens: "All four queens are taken.",
    diamonds: "All the diamonds are taken.",
    ltoosh: "All 13 tricks are taken.",
    trix: `${SEATS[now.plays.at(-1)[0]]} ran out third, so the deal is over.`,
  }[contract];
  const order = [0, 1, 2, 3].sort((a, b) => now.scores[b] - now.scores[a] || a - b);
  const best = order.filter((seat) => now.scores[seat] === now.scores[order[0]]).map((seat) => SEATS[seat]);
  const place = ["", "second", "third", "last"][order.filter((seat) => now.scores[seat] > now.scores[0]).length];
  const title = now.phase === "deal"
    ? NAMES[contract].full
    : best.length > 1 ? `${best.join(" and ")} share first place` : best[0] === "You" ? "You win the match" : `${best[0]} wins the match`;
  const note = now.phase === "deal" ? why : place && !best.includes("You") ? `You come ${place}.` : "";
  return `<h2>${title}</h2><p>${note}</p>
    <table class="outcome"><thead><tr><th scope="col">Player</th><th scope="col">This deal</th><th scope="col">Total</th></tr></thead>
    <tbody>${(now.phase === "deal" ? [0, 1, 2, 3] : order).map((seat) => `
      <tr class="${seat === 0 ? "you" : ""}"><th scope="row">${SEATS[seat]}</th><td>${signed(points[seat])}</td><td>${signed(now.scores[seat])}</td></tr>`).join("")}
    </tbody></table>
    <div class="buttons"><button id="next" class="main">${now.phase === "deal" ? "Next deal" : "New match"}</button></div>`;
}

/** A click on a card or on an answer. */
async function choose(move) {
  if (!isPerson(now.to_move) || !now.legal.includes(move) || mustPass()) return;
  const mine = ++run;
  await make(move, mine);
  if (mine === run) carryOn();
}

/** Asks the strongest player about this turn. */
async function giveHint() {
  const mine = run;
  $("hint").disabled = true;
  noteAid("hint");
  const best = await think(mine, true);
  if (mine !== run) return;
  const points = now.legal.map((move) => [move, signed(Math.round(game.expected(move)))]);
  advice = { best, points: Object.fromEntries(points) };
  render();
  document.querySelector(`#felt [data-move="${best}"]`).focus({ preventScroll: true });
}

/** The last move where a person had a real choice, or -1. */
const lastChoice = () => now.turns.findLastIndex(([seat, , choices]) => isPerson(seat) && choices > 1);

/** Goes back to when this many moves had been made. */
function goBack(count, aid) {
  noteAid(aid);
  record.arrived = 0;
  game.start(game.seed, game.rules, now.moves.slice(0, count));
  remember();
  carryOn();
}

function replayDeal() {
  const done = isOver() ? now.deal - 1 : now.deal;
  const first = (deal) => now.turns.findIndex((turn) => turn[1] === deal);
  goBack(first(done) >= 0 ? first(done) : first(done - 1), "replay");
}

/** Shows the last trick again for a moment, or until the next click. */
function peek() {
  peeking = !peeking;
  clearTimeout(peek.timer);
  peek.timer = setTimeout(() => {
    peeking = false;
    render();
  }, 3000);
  render();
}

function newMatch(seed, rules, ...aids) {
  game.start(seed, rules);
  startRecord(...aids);
  shownDeal = -1;
  remember();
  carryOn();
}

const randomSeed = () => 1 + crypto.getRandomValues(new Uint32Array(1))[0] % 999_999_999;

// The browser keeps the match and the settings, where it allows that.
function remember() {
  try {
    localStorage.setItem("trix-match", game.save());
    localStorage.setItem("trix-options", JSON.stringify(options));
    if (MATCHES) localStorage.setItem("trix-record", JSON.stringify(record));
  } catch { /* then a reload starts a new match */ }
}

function recall(name) {
  try {
    return localStorage.getItem(name);
  } catch {
    return null;
  }
}

function setSpeed() {
  document.documentElement.style.setProperty("--move", `${SPEEDS[options.speed][2]}ms`);
}

function openNewMatch() {
  for (const rule of SWITCHES) $(`rule-${rule}`).checked = game.rules[rule];
  $("rule-order").value = game.rules.contract_order?.join(",") ?? "";
  $("seed").value = "";
  $("seed-now").textContent = game.seed;
  $("new-dialog").returnValue = ""; // Escape would give the last answer again
  $("new-dialog").showModal();
  $("start").focus();
}

function startNewMatch() {
  const rules = Object.fromEntries(SWITCHES.map((rule) => [rule, $(`rule-${rule}`).checked]));
  rules.contract_order = $("rule-order").value ? $("rule-order").value.split(",") : null;
  const seed = Number($("seed").value.replace(/\D/g, ""));
  const isChosen = seed > 0 && Number.isSafeInteger(seed);
  newMatch(isChosen ? seed : randomSeed(), { ...USUAL_RULES, ...rules }, ...(isChosen ? ["number"] : []));
}

function openSettings() {
  for (const input of document.querySelectorAll("[name=speed]")) input.checked = input.value === options.speed;
  showPlayers();
  showSending();
  $("settings-dialog").showModal();
}

function showPlayers() {
  SEATS.forEach((_, seat) => ($(`player-${seat}`).value = options.players[seat]));
  $("networks-note").textContent = trained
    ? "They are here, and think ahead before every move."
    : "Choose the file network.trix from your training. Until then, the search bot plays in their place.";
}

/** Lets the networks in this file play. The first time, they take the seats of the search bots. */
async function welcome(file) {
  if (!game.learn(await unpacked(file))) return false;
  trained = true;
  if (!options.players.includes("network")) {
    options.players = options.players.map((player) => (player === "search" ? "network" : player));
  }
  return true;
}

/** The file as it was before gzip made it smaller. Any other file stays as it is. */
async function unpacked(file) {
  const [first, second] = new Uint8Array(file);
  if (first !== 0x1f || second !== 0x8b) return file;
  return new Response(new Blob([file]).stream().pipeThrough(new DecompressionStream("gzip"))).arrayBuffer();
}

async function readNetworks({ target }) {
  if (!target.files.length) return;
  const good = await welcome(await target.files[0].arrayBuffer()).catch(() => false);
  remember();
  showPlayers();
  if (!good) $("networks-note").textContent = "This file has no networks for this table.";
}

/** Takes the networks that lie next to this page, as they do online and with graphs.py. */
async function fetchNetworks() {
  // A page from the disk may not read other files, and without a server there may be none.
  if (!MATCHES) return takeNetworks().catch(() => {});
  for (;;) {
    try {
      return await takeNetworks();
    } catch (error) {
      // Online, nobody should play against other players than they think.
      version = `none: ${error.name}`;
      if (!(await askToRetry())) return;
    }
  }
}

async function takeNetworks() {
  const answer = await download("network.trix", MATCHES ? 4 : 1, (part) => {
    $("status").textContent = `The AI is on its way … ${part >= 0 ? `${Math.floor(100 * part)}%` : ""}`;
  });
  if (!(await welcome(answer.file))) throw new Error("no networks for this table");
  version = answer.version;
}

/** Asks whether to try again if the networks did not arrive. */
async function askToRetry() {
  const dialog = $("retry-dialog");
  if ($("send-dialog").open) await new Promise((done) => $("send-dialog").addEventListener("close", done, { once: true }));
  dialog.returnValue = "";
  dialog.showModal();
  await new Promise((done) => dialog.addEventListener("close", done, { once: true }));
  return dialog.returnValue !== "without";
}

function openSave() {
  $("match-text").value = game.save();
  $("save-note").textContent = "";
  $("save-dialog").showModal();
  $("copy").focus();
}

async function copyMatch() {
  try {
    await navigator.clipboard.writeText($("match-text").value);
    $("save-note").textContent = "Copied.";
  } catch {
    $("match-text").select();
    $("save-note").textContent = "The browser did not allow it. The text is selected, so copy it yourself.";
  }
}

function loadMatch() {
  try {
    game.load($("match-text").value);
  } catch (error) {
    const why = error.constructor === Error ? error.message : "it is not a saved match";
    $("save-note").textContent = `This text cannot be loaded: ${why}.`;
    return;
  }
  $("save-dialog").close();
  startRecord("loaded");
  record.arrived = game.look().moves.length; // whoever only looks at a match sends nothing
  remember();
  carryOn();
}

function listen() {
  $("felt").addEventListener("click", (event) => {
    const button = event.target.closest("button");
    if (!button) {
      hurry();
      if (peeking) peek();
    } else if (event.detail === 2) {
      // The second half of a double click is not meant for what has only just appeared there.
    } else if (button.dataset.move) {
      choose(+button.dataset.move);
    } else if (button.id === "next" && now.phase === "over") {
      openNewMatch();
    } else if (button.id === "next") {
      game.deal();
      carryOn();
    }
  });
  $("hint").addEventListener("click", giveHint);
  $("back").addEventListener("click", () => goBack(lastChoice(), "back"));
  $("replay").addEventListener("click", replayDeal);
  $("last").addEventListener("click", peek);
  $("open-hands").addEventListener("click", () => {
    options.openHands = !options.openHands;
    noteAid("hands");
    remember();
    render();
  });
  $("new").addEventListener("click", openNewMatch);
  $("new-dialog").addEventListener("close", (event) => event.target.returnValue === "start" && startNewMatch());
  $("save").addEventListener("click", openSave);
  $("copy").addEventListener("click", copyMatch);
  $("match-text").addEventListener("focus", () => $("match-text").select());
  $("load").addEventListener("click", loadMatch);
  $("settings").addEventListener("click", openSettings);
  $("networks").addEventListener("change", readNetworks);
  $("ask-again").addEventListener("click", askToSend);
  $("settings-dialog").addEventListener("change", ({ target }) => {
    if (target.name === "speed") options.speed = target.value;
    options.players = SEATS.map((_, seat) => $(`player-${seat}`).value);
    setSpeed();
    remember();
  });
  $("settings-dialog").addEventListener("close", carryOn);
  // What claude.ai opens next to its own buttons needs them to stay.
  $("nav").addEventListener("click", ({ target }) => target.closest("claude-comment, claude-share") || $("nav").hidePopover());
  addEventListener("keydown", () => (byKeyboard = true), true);
  addEventListener("pointerdown", () => (byKeyboard = false), true);
  new ResizeObserver(() => now && render()).observe($("felt"));
}

async function begin(kept = {}) {
  setTable();
  try {
    await game.open();
  } catch (error) {
    $("status").textContent = `The game could not start here: ${error.message}`;
    return;
  }
  try {
    Object.assign(options, kept.options ?? JSON.parse(recall("trix-options")));
  } catch { /* the usual settings do */ }
  setSpeed();
  game.start(randomSeed(), USUAL_RULES);
  startRecord();
  // There is time to answer while the networks are on their way.
  const asked = MATCHES && options.sends === undefined && askToSend();
  await fetchNetworks();
  const match = kept.match ?? recall("trix-match");
  try {
    if (match) {
      game.load(match);
      startRecord("loaded");
      record = JSON.parse(recall("trix-record")) ?? record;
    }
  } catch { /* a match that cannot be read any more: play the new one */ }
  await asked;
  $("felt").classList.remove("waiting");
  listen();
  window.claude?.hot?.snapshot(() => ({ match: game.save(), options }));
  carryOn();
}

if (window.claude?.hot?.ready) window.claude.hot.ready(begin);
else begin(window.claude?.hot?.data ?? {});
