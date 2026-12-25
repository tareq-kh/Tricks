// How the match runs: the other players' turns, your clicks, the questions and the buttons.

// For each speed: how long a player thinks, how long a finished trick stays, how fast cards move.
const SPEEDS = {
  slow: [1300, 2300, 450],
  normal: [650, 1300, 340],
  fast: [200, 600, 200],
  instant: [0, 0, 0],
};

const options = { speed: "normal", people: [true, false, false, false], openHands: false };
let now; // the match, as the engine describes it
let run = 0; // goes up whenever the match takes another course, which stops whatever was going on
let peeking = false; // whether the last trick is shown again
let shownDeals = -1; // how many deals were finished when the cards were last dealt
let byKeyboard = false; // whether the last thing pressed was a key

const isPerson = (seat) => options.people[seat];
const isSecret = () => now.phase === "double" || now.phase === "redeal";
const isPlaying = () => now.phase === "tricks" || now.phase === "layout";
const mustPass = () => now.phase === "layout" && now.legal[0] === PASS;

/** Shows the match as it is now. A finished trick can stay in the middle for a moment. */
function render(finished = false) {
  const inTricks = now.contract && now.contract !== "trix";
  const count = now.plays.length;
  const start = count - (count % 4) - (finished || peeking ? 4 : 0);
  const trick = inTricks ? now.plays.slice(start, start + 4) : [];
  const over = now.phase === "deal" || now.phase === "over";
  // Nobody may see that another player is being asked something. It looks like the owner's turn.
  const turn = over || finished ? null : isSecret() && !isPerson(now.to_move) ? now.owner : now.to_move;
  const yours = isPlaying() && !finished && !peeking && isPerson(now.to_move) && !mustPass();
  show(now, {
    rules: game.rules,
    open: SEATS.map((_, seat) => isPerson(seat) || options.openHands || over),
    trick,
    turn,
    can: { cards: yours ? now.legal : [], hand: yours ? now.hands[now.to_move] : [] },
    dealing: now.phase === "choose" && shownDeals !== now.deal,
  });
  if (now.phase === "choose") shownDeals = now.deal;
  $("status").textContent = finished || over ? "" : statusText();
  $("hint").disabled = over || finished || !isPerson(now.to_move) || mustPass();
  $("back").disabled = lastChoice() < 0;
  $("replay").disabled = now.moves.length === 0;
  $("last").disabled = !inTricks || count < 4;
  $("last").setAttribute("aria-pressed", peeking);
  $("open-hands").setAttribute("aria-pressed", options.openHands);
}

function statusText() {
  const seat = now.to_move;
  if (isSecret() && !isPerson(seat)) return "";
  if (!isPerson(seat)) return `${SEATS[seat]} to ${now.phase === "choose" ? "pick a contract" : "play"}`;
  const who = seat === 0 ? "" : `${SEATS[seat]}: `;
  if (now.phase === "layout") return who + (mustPass() ? "Nothing fits, so you pass." : "Your turn. Lay a card.");
  if (now.phase !== "tricks") return "";
  const inTrick = now.plays.length % 4;
  const hand = now.hands[seat];
  if (inTrick === 0) {
    const barred = hand.some((card) => suitOf(card) === 2) && !now.legal.some((card) => suitOf(card) === 2);
    return who + (barred ? "You lead, but not a heart yet." : "You lead.");
  }
  const led = suitOf(now.plays.at(-inTrick)[1]);
  if (now.legal.every((card) => suitOf(card) === led)) return `${who}Follow ${SUIT_NAMES[led]}.`;
  const free = now.legal.length === hand.length;
  return `${who}No ${SUIT_NAMES[led]}: ${free ? "play any card" : "throw a penalty card"}.`;
}

/** Lets the others play until a person has to decide or a deal is over. */
async function carryOn() {
  const mine = ++run;
  peeking = false;
  now = game.look();
  for (;;) {
    render();
    ask();
    if (now.phase === "deal" || now.phase === "over") return;
    if (isPerson(now.to_move) && !mustPass()) {
      // A clicked card is gone, and the focus with it. Someone at the keyboard needs it back.
      if (byKeyboard) document.querySelector("#panel [data-move]:enabled, .card.can")?.focus({ preventScroll: true });
      return;
    }
    // No pause while someone is asked in secret, or the pause would give it away.
    if (!isSecret()) await pause(SPEEDS[options.speed][0]);
    if (mine !== run) return;
    await make(mustPass() ? PASS : game.botMove(), mine);
    if (mine !== run) return;
  }
}

/** Makes a move and gives everyone time to see it. */
async function make(move, mine = run) {
  const { to_move: seat, phase } = now;
  const [thinking, looking] = SPEEDS[options.speed];
  game.play(move);
  now = game.look();
  remember();
  peeking = false;
  ask(null);
  tell(seat, move, phase);
  const trickIsFull = phase === "tricks" && now.plays.length % 4 === 0;
  const isNews = move >= CHOOSE;
  render(trickIsFull);
  if (trickIsFull) await pause(looking);
  else if (isNews || now.phase === "deal" || now.phase === "over") await pause(looking);
  if (mine === run && move === REDEAL) {
    game.deal();
    now = game.look();
  }
}

const pause = (time) => new Promise((done) => setTimeout(done, time));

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

/** Opens the question that the match is waiting for, or closes the panel. */
function ask(state = now) {
  const panel = $("panel");
  const seat = state?.to_move;
  const over = state?.phase === "deal" || state?.phase === "over";
  const asks = state && (over || (isPerson(seat) && ["choose", "double", "redeal"].includes(state.phase)));
  panel.hidden = !asks;
  if (!asks) return;
  const who = seat === 0 ? "" : `${SEATS[seat]}: `;
  if (over) {
    panel.innerHTML = outcome(state);
  } else if (state.phase === "choose") {
    panel.innerHTML = `<h2>${who}${state.used.length ? "Pick your next contract" : "Your kingdom. Pick a contract"}</h2>
      <div class="contracts">${CONTRACTS.map((contract, i) => `
        <button data-move="${CHOOSE + i}" ${state.legal.includes(CHOOSE + i) ? "" : "disabled"}>
          <b lang="ar">${NAMES[contract].arabic}</b><strong>${NAMES[contract].full}</strong><small>${priceOf(contract, game.rules)}</small>
        </button>`).join("")}</div>`;
  } else if (state.phase === "double") {
    const price = state.asked === 46 ? 75 : 25;
    panel.innerHTML = `<h2>${who}Double ${signOf(state.asked)}?</h2>
      <p>Everyone will see that you hold it. Whoever takes it loses ${2 * price}, and you win ${price}.</p>
      <p>If you do not double, nobody learns anything.</p>
      <div class="buttons"><button class="main" data-move="${DOUBLE[state.asked]}">Double it</button><button data-move="${PASS}">Keep quiet</button></div>`;
  } else {
    panel.innerHTML = `<h2>${who}Demand new cards?</h2>
      <p>With these low cards you may throw the deal in. The owner then picks a contract again.</p>
      <div class="buttons"><button class="main" data-move="${REDEAL}">New cards</button><button data-move="${PASS}">Keep this hand</button></div>`;
  }
  if (over) $("next").focus({ preventScroll: true });
}

/** The result of a deal, or of the whole match after the last one. */
function outcome(state) {
  const { contract, points } = state.results.at(-1);
  const last = state.plays.at(-1);
  const why = {
    king: "K♥ is taken.",
    queens: "All four queens are taken.",
    diamonds: "All the diamonds are taken.",
    ltoosh: "All 13 tricks are taken.",
    trix: `${SEATS[last[0]]} ran out third, so the deal is over.`,
  }[contract];
  const order = [0, 1, 2, 3].sort((a, b) => state.scores[b] - state.scores[a] || a - b);
  const best = order.filter((seat) => state.scores[seat] === state.scores[order[0]]).map((seat) => SEATS[seat]);
  const place = ["", "second", "third", "last"][order.filter((seat) => state.scores[seat] > state.scores[0]).length];
  const title = state.phase === "deal"
    ? NAMES[contract].full
    : best.length > 1 ? `${best.join(" and ")} share first place` : best[0] === "You" ? "You win the match" : `${best[0]} wins the match`;
  const note = state.phase === "deal" ? why : place && !best.includes("You") ? `You come ${place}.` : "";
  return `<h2>${title}</h2><p>${note}</p>
    <table class="outcome"><thead><tr><th scope="col">Player</th><th scope="col">This deal</th><th scope="col">Total</th></tr></thead>
    <tbody>${(state.phase === "deal" ? [0, 1, 2, 3] : order).map((seat) => `
      <tr class="${seat === 0 ? "you" : ""}"><th scope="row">${SEATS[seat]}</th><td>${signed(points[seat])}</td><td>${signed(state.scores[seat])}</td></tr>`).join("")}
    </tbody></table>
    <div class="buttons"><button id="next" class="main">${state.phase === "deal" ? "Next deal" : "New match"}</button></div>`;
}

/** A click on a card or on an answer. */
async function choose(move) {
  if (!isPerson(now.to_move) || !now.legal.includes(move) || mustPass()) return;
  const mine = ++run;
  await make(move, mine);
  if (mine === run) carryOn();
}

/** The last move where a person had a real choice, or -1. */
const lastChoice = () => now.turns.findLastIndex(([seat, , choices]) => isPerson(seat) && choices > 1);

/** Goes back to when this many moves had been made. */
function goBack(count) {
  game.start(game.seed, game.rules, now.moves.slice(0, count));
  remember();
  carryOn();
}

function replayDeal() {
  const done = now.phase === "deal" || now.phase === "over" ? now.deal - 1 : now.deal;
  const first = (deal) => now.turns.findIndex((turn) => turn[1] === deal);
  goBack(first(done) >= 0 ? first(done) : first(done - 1));
}

async function peek() {
  peeking = !peeking;
  render();
  const mine = run;
  if (!peeking) return;
  await pause(2500);
  if (mine === run && peeking) {
    peeking = false;
    render();
  }
}

function newMatch(seed, rules) {
  game.start(seed, rules);
  remember();
  carryOn();
}

const randomSeed = () => 1 + crypto.getRandomValues(new Uint32Array(1))[0] % 999_999_999;

// The browser keeps the match and the settings, where it allows that.
function remember() {
  try {
    localStorage.setItem("trix-match", game.save());
    localStorage.setItem("trix-options", JSON.stringify(options));
  } catch { /* then a reload starts a new match */ }
}

function recall(name) {
  try {
    return localStorage.getItem(name);
  } catch {
    return null;
  }
}

function openMenu(open) {
  $("nav").classList.toggle("on", open);
  $("menu").setAttribute("aria-expanded", open);
}

function setSpeed() {
  document.documentElement.style.setProperty("--move", `${SPEEDS[options.speed][2]}ms`);
}

function openNewMatch() {
  for (const rule of SWITCHES) $(`rule-${rule}`).checked = game.rules[rule];
  $("rule-order").value = game.rules.contract_order?.join(",") ?? "";
  $("seed").value = "";
  $("new-dialog").showModal();
}

function startNewMatch() {
  const rules = Object.fromEntries(SWITCHES.map((rule) => [rule, $(`rule-${rule}`).checked]));
  rules.contract_order = $("rule-order").value ? $("rule-order").value.split(",") : null;
  const seed = Number($("seed").value.replace(/\D/g, ""));
  newMatch(seed > 0 && Number.isSafeInteger(seed) ? seed : randomSeed(), { ...USUAL_RULES, ...rules });
}

function openSettings() {
  for (const input of document.querySelectorAll("[name=speed]")) input.checked = input.value === options.speed;
  for (const input of document.querySelectorAll("[name=person]")) input.checked = options.people[+input.value];
  $("settings-dialog").showModal();
}

function openSave() {
  $("match-text").value = game.save();
  $("save-note").textContent = "";
  $("save-dialog").showModal();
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
    $("save-note").textContent = `This text does not work: ${error.message}.`;
    return;
  }
  $("save-dialog").close();
  remember();
  carryOn();
}

function listen() {
  $("felt").addEventListener("click", (event) => {
    if (event.target.closest("#next")) {
      if (now.phase === "over") return openNewMatch();
      game.deal();
      return carryOn();
    }
    const choice = event.target.closest("[data-move]:not(:disabled)");
    if (choice) choose(+choice.dataset.move);
  });
  $("hint").addEventListener("click", () => {
    const choice = document.querySelector(`#felt [data-move="${game.botMove()}"]`);
    choice.classList.add("hinted");
    choice.focus({ preventScroll: true });
  });
  $("back").addEventListener("click", () => goBack(lastChoice()));
  $("replay").addEventListener("click", replayDeal);
  $("last").addEventListener("click", peek);
  $("open-hands").addEventListener("click", () => {
    options.openHands = !options.openHands;
    remember();
    render();
  });
  $("new").addEventListener("click", openNewMatch);
  $("new-dialog").addEventListener("close", (event) => event.target.returnValue === "start" && startNewMatch());
  $("save").addEventListener("click", openSave);
  $("copy").addEventListener("click", copyMatch);
  $("load").addEventListener("click", loadMatch);
  $("settings").addEventListener("click", openSettings);
  $("settings-dialog").addEventListener("change", ({ target }) => {
    if (target.name === "speed") options.speed = target.value;
    if (target.name === "person") options.people[+target.value] = target.checked;
    setSpeed();
    remember();
  });
  $("settings-dialog").addEventListener("close", carryOn);
  $("scores").addEventListener("click", () => $("pad").classList.add("on"));
  $("close-pad").addEventListener("click", () => $("pad").classList.remove("on"));
  $("menu").addEventListener("click", () => openMenu(!$("nav").classList.contains("on")));
  $("nav").addEventListener("click", () => openMenu(false));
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
  const match = kept.match ?? recall("trix-match");
  try {
    if (match) game.load(match);
  } catch { /* a match that cannot be read any more: play the new one */ }
  listen();
  window.claude?.hot?.snapshot(() => ({ match: game.save(), options }));
  carryOn();
}

if (window.claude?.hot?.ready) window.claude.hot.ready(begin);
else begin(window.claude?.hot?.data ?? {});
