// Puts the match on the screen.

const SEATS = ["You", "Right", "Across", "Left"];
const NAMES = {
  king: { full: "King of Hearts", short: "King", arabic: "شيخ الكبة" },
  queens: { full: "Queens", short: "Queens", arabic: "بنات" },
  diamonds: { full: "Diamonds", short: "Diamonds", arabic: "ديناري" },
  ltoosh: { full: "Ltoosh", short: "Ltoosh", arabic: "لطوش" },
  trix: { full: "Trix", short: "Trix", arabic: "تركس" },
};

const PLAYERS = { person: "Played by you", search: "Search bot", simple: "Rule-based bot" };

const $ = (id) => document.getElementById(id);
const signed = (points) => (points < 0 ? `−${-points}` : points > 0 ? `+${points}` : "0");

/** What a contract costs or pays, in a few words. */
function priceOf(contract, rules) {
  return {
    king: "−75 for taking K♥",
    queens: "−25 for each queen",
    diamonds: `−${rules.swapped_points ? 15 : 10} for each diamond`,
    ltoosh: `−${rules.swapped_points ? 10 : 15} for each trick`,
    trix: "Out first: +200, then 150, 100, 50",
  }[contract];
}

/** Makes everything that stays on the page for good: cards, plates, notebook and the choice of players. */
function setTable() {
  const crown = `<svg viewBox="0 0 20 16" aria-label="owns the kingdom"><path d="M1 3l5 4 4-7 4 7 5-4-2 12H3z"/></svg>`;
  SEATS.forEach((name, seat) => $("bar").insertAdjacentHTML("beforebegin", `
    <section class="seat" id="seat-${seat}" aria-label="${name}">
      <h2>${name} ${crown}</h2><span class="total"></span><span class="now"></span><span class="says"></span>
    </section>`));
  // In the order of a sorted hand, so that the Tab key goes from left to right.
  for (const suit of [3, 2, 0, 1]) {
    for (let card = suit; card < 52; card += 4) {
      $("cards").insertAdjacentHTML("beforeend",
        `<button class="card down gone" id="card-${card}" data-move="${card}" disabled><span>${drawFace(card)}</span></button>`);
    }
  }
  for (let card = 0; card < 52; card++) {
    $("slots").insertAdjacentHTML("beforeend", `<i id="slot-${card}">${signOf(card)}</i>`);
  }
  const cells = "<td></td>".repeat(4);
  document.querySelector("#pad thead").innerHTML = `<tr><th scope="col">Kingdom</th>${SEATS.map((name) => `<th scope="col">${name}</th>`).join("")}</tr>`;
  document.querySelector("#pad tbody").innerHTML = [0, 1, 2, 3].map((kingdom) =>
    `<tr class="kingdom" id="kingdom-${kingdom}"><th scope="row"></th>${cells}</tr>` +
    CONTRACTS.map((contract) => `<tr class="contract" id="line-${kingdom}-${contract}">
      <th scope="row">${NAMES[contract].short} <span lang="ar">${NAMES[contract].arabic.split(" ")[0]}</span></th>${cells}</tr>`).join(""),
  ).join("");
  document.querySelector("#pad tfoot").innerHTML = `<tr id="totals"><th scope="row">Total</th>${cells}</tr>`;
  const kinds = Object.entries(PLAYERS).map(([kind, name]) => `<option value="${kind}">${name}</option>`).join("");
  $("players").innerHTML = SEATS.map((name, seat) =>
    `<label class="field"><span>${name}</span> <select id="player-${seat}">${kinds}</select></label>`).join("");
}

/**
 * Shows the match. `trick` holds the cards in the middle, `can` the cards that may be clicked, and
 * `dealing` is true when the cards have just been dealt.
 */
function show(now, { rules, open, trick, turn, can, dealing }) {
  const size = measure($("felt").clientWidth, $("felt").clientHeight);
  const style = $("felt").style;
  style.setProperty("--card", `${size.card}px`);
  style.setProperty("--middle", `${size.middle}px`);
  style.setProperty("--bar", `${size.barTop}px`);
  style.setProperty("--panel", `${size.panel}px`);
  style.setProperty("--columns", size.columns);
  $("felt").classList.toggle("layout", now.contract === "trix");

  showCards(now, size, { open, trick, can, dealing });
  showSlots(now, size);
  showSeats(now, size, turn);
  showNotebook(now);

  const contract = now.contract;
  $("plaque").hidden = !contract;
  if (contract) {
    const [arabic, english, price] = $("plaque").children;
    arabic.textContent = NAMES[contract].arabic;
    english.textContent = NAMES[contract].full;
    price.textContent = size.narrow ? "" : priceOf(contract, rules);
  }
  const deal = Math.min(now.deal + (now.phase === "deal" ? 0 : 1), 20);
  $("progress").textContent = size.narrow ? `Deal ${deal} of 20` : `Kingdom ${Math.ceil(deal / 5)} of 4\nDeal ${deal} of 20`;
}

function showCards(now, size, { open, trick, can, dealing }) {
  const best = trick.length === 4 ? winner(trick) : null;
  placeCards(now, size, trick, open).forEach((place, card) => {
    const element = $(`card-${card}`);
    element.style.setProperty("--x", `${place.x}px`);
    element.style.setProperty("--y", `${place.y}px`);
    element.style.setProperty("--turn", `${place.turn}deg`);
    element.style.setProperty("--scale", place.width / size.card);
    element.style.zIndex = place.order;
    element.style.transitionDelay = dealing ? `calc(var(--move) * ${((place.order * 7) % 13) / 8})` : "";
    const playable = can.cards.includes(card);
    element.disabled = !playable;
    element.classList.toggle("down", !place.up);
    element.classList.toggle("gone", place.gone);
    element.classList.toggle("can", playable);
    element.classList.toggle("cannot", !playable && can.hand.includes(card));
    element.classList.toggle("best", best?.[1] === card);
    element.classList.toggle("twice", !place.gone && now.doubled.some((cards) => cards.includes(card)));
    const visible = place.up && !place.gone;
    element.ariaHidden = !visible;
    element.ariaLabel = visible ? nameOf(card) : null;
  });
}

/** Marks the move that the search bot would make, and writes on every choice what it expects from it. */
function showAdvice(advice) {
  for (const choice of document.querySelectorAll("#felt [data-move]")) {
    const move = Number(choice.dataset.move);
    const points = advice?.points[move];
    choice.classList.toggle("hinted", move === advice?.best);
    if (points) choice.dataset.expected = points;
    else delete choice.dataset.expected;
    choice.title = points ? `The search bot expects ${points}` : "";
  }
}

/** Who takes a trick: the highest card of the suit led. */
function winner(trick) {
  const led = trick.filter(([, card]) => suitOf(card) === suitOf(trick[0][1]));
  return led.reduce((best, play) => (play[1] > best[1] ? play : best));
}

/** The places printed on the felt for Trix. A dashed one is open to the next card. */
function showSlots(now, size) {
  if (now.contract !== "trix") return;
  const laid = new Set(now.plays.map(([, card]) => card));
  for (let card = 0; card < 52; card++) {
    const slot = slotOf(card, size);
    const element = $(`slot-${card}`);
    const strip = size.grid.columns ? size.grid.down - 3 : slot.width * 1.4;
    element.style.cssText = `left: ${slot.x}px; top: ${slot.y + (strip - slot.width * 1.4) / 2}px; width: ${slot.width}px; height: ${strip}px`;
    element.classList.toggle("open", !laid.has(card) && (rankOf(card) === 9 || laid.has(card - 4) || laid.has(card + 4)));
  }
}

function showSeats(now, size, turn) {
  SEATS.forEach((_, seat) => {
    const plate = $(`seat-${seat}`);
    plate.style.left = `${size.seats[seat].x}px`;
    plate.style.top = `${size.seats[seat].y}px`;
    plate.classList.toggle("turn", seat === turn);
    plate.classList.toggle("owner", seat === ownerOf(now));
    plate.querySelector(".total").textContent = signed(now.scores[seat]);
    const points = now.phase === "deal" || now.phase === "over" ? 0 : now.points[seat];
    plate.querySelector(".now").textContent = points ? signed(points) : "";
    plate.querySelector(".now").classList.toggle("good", points > 0);
  });
}

/** Whose kingdom is on the table. After its last deal the engine already names the next owner. */
const ownerOf = (now) => (now.phase === "deal" || now.phase === "over" ? now.results.at(-1)?.owner : now.owner);

function showNotebook(now) {
  const write = (cells, points, blank = false) => points.forEach((value, seat) => {
    cells[seat].textContent = blank ? "" : signed(value);
    cells[seat].classList.toggle("minus", !blank && value < 0);
  });
  const add = (a, b) => a.map((value, seat) => value + b[seat]);
  const first = now.results[0]?.owner ?? now.owner;
  const playing = now.phase !== "deal" && now.phase !== "over";
  for (let kingdom = 0; kingdom < 4; kingdom++) {
    const results = now.results.slice(kingdom * 5, kingdom * 5 + 5);
    const started = results.length > 0 || (playing && Math.floor(now.deal / 5) === kingdom);
    const row = $(`kingdom-${kingdom}`);
    row.firstElementChild.textContent = `${kingdom + 1}. ${SEATS[(first + kingdom) % 4]}`;
    write(row.querySelectorAll("td"), results.map((result) => result.points).reduce(add, [0, 0, 0, 0]), !results.length);
    for (const contract of CONTRACTS) {
      const line = $(`line-${kingdom}-${contract}`);
      const result = results.find((result) => result.contract === contract);
      const current = !result && playing && started && now.contract === contract;
      line.classList.toggle("current", current);
      write(line.querySelectorAll("td"), result?.points ?? now.points, !result && !current);
    }
  }
  write($("totals").querySelectorAll("td"), now.scores);
}
