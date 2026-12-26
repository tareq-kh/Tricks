// The match. The rules and the computer players run in WebAssembly, built from Rust.

const CONTRACTS = ["king", "queens", "diamonds", "ltoosh", "trix"];

// The 64 moves: play a card (0 to 51), pass, choose a contract, double a card, demand new cards.
const [PASS, CHOOSE, REDEAL] = [52, 53, 63];
const DOUBLE = { 46: 58, 40: 59, 41: 60, 42: 61, 43: 62 };
const MOVES = [
  ...Array.from({ length: 52 }, (_, card) => "23456789TJQKA"[rankOf(card)] + "CDHS"[suitOf(card)]),
  "pass", ...CONTRACTS, "double KH", "double QC", "double QD", "double QH", "double QS", "redeal",
];

const USUAL_RULES = {
  doubling: true,
  contract_order: null,
  free_heart_leads: false,
  forced_discard: false,
  own_double_pays_leader: true,
  swapped_points: false,
  redeal: true,
  stop_early: true,
};
// The order in which `start` in table/src/lib.rs reads the switches.
const SWITCHES = Object.keys(USUAL_RULES).filter((rule) => rule !== "contract_order");

const game = {
  wasm: null,
  seed: 0,
  rules: USUAL_RULES,

  async open() {
    const text = document.getElementById("engine").textContent.trim();
    const bytes = Uint8Array.from(atob(text), (letter) => letter.charCodeAt(0));
    this.wasm = (await WebAssembly.instantiate(bytes)).instance.exports;
  },

  /** Takes trained networks from their file. False if it is something else. */
  learn(file) {
    const start = this.wasm.room(file.byteLength);
    new Uint8Array(this.wasm.memory.buffer, start, file.byteLength).set(new Uint8Array(file));
    return Boolean(this.wasm.learn());
  },

  /** Starts a match and replays these moves, given by name. Then the next cards are dealt. */
  start(seed, rules, moves = []) {
    const switches = SWITCHES.reduce((bits, rule, i) => bits | (rules[rule] << i), 0);
    const order = (rules.contract_order ?? []).reduce(
      (code, contract, i) => code | ((CONTRACTS.indexOf(contract) + 1) << (3 * i)), 0);
    this.wasm.start(BigInt(seed), switches, order);
    this.deal();
    for (const name of moves) {
      if (!this.play(MOVES.indexOf(name))) throw new Error(`${name} is not a legal move there`);
      this.deal();
    }
    [this.seed, this.rules] = [seed, rules];
  },

  /** Deals the next cards. Nothing happens in the middle of a deal. */
  deal() {
    this.wasm.deal();
  },

  /** Plays a move for the seat to move. False if it is not legal. */
  play(move) {
    return move >= 0 && Boolean(this.wasm.play(move));
  },

  // Two players do the next two things: the trained networks, or the rule-based player if `trained`
  // is false or there are none.

  /** What this player would do at once for the seat to move. */
  guess(trained) {
    return this.wasm.guess(trained);
  },

  /** Plays out more deals for the seat to move, with this player in all seats. Returns the best move by now. */
  think(deals, trained) {
    return this.wasm.think(deals, trained);
  },

  /** The points to expect from a legal move, after some thinking. */
  expected(move) {
    return this.wasm.expected(move);
  },

  /** Everything about the match, with every card visible. */
  look() {
    const start = this.wasm.look();
    const bytes = new Uint8Array(this.wasm.memory.buffer, start, this.wasm.length());
    return JSON.parse(new TextDecoder().decode(bytes));
  },

  /** The match as text, which `trix.Match.load` in Python reads too. */
  save() {
    const { moves, scores } = this.look();
    return JSON.stringify({ seed: this.seed, rules: this.rules, moves, scores });
  },

  /** Goes on with a saved match. If the text is no good, the match stays as it is. */
  load(text) {
    const before = this.save();
    try {
      const { seed, rules, moves, scores } = JSON.parse(text);
      if (!Number.isSafeInteger(seed) || seed < 0) throw new Error("the match number is missing");
      this.start(seed, { ...USUAL_RULES, ...rules }, moves);
      if (scores && String(this.look().scores) !== String(scores)) {
        throw new Error("the scores do not fit the moves");
      }
    } catch (error) {
      const old = JSON.parse(before);
      this.start(old.seed, old.rules, old.moves);
      throw error;
    }
  },
};
