// What a match looks like when the page online sends it. Everything else is turned away.

const MOVE = /^([2-9TJQKA][CDHS]|pass|redeal|king|queens|diamonds|ltoosh|trix|double (KH|Q[CDHS]))$/;
const PLAYERS = ["person", "network", "search", "simple"];
const AIDS = ["hint", "back", "replay", "hands", "number", "loaded"];
const CONTRACTS = ["king", "queens", "diamonds", "ltoosh", "trix"];
const SWITCHES = [
  "doubling", "free_heart_leads", "forced_discard", "own_double_pays_leader", "swapped_points", "redeal", "stop_early",
];

export const LONGEST = 30_000; // letters. A whole match has about 8,000

const isText = (text, longest) => typeof text === "string" && text.length <= longest;
const isList = (list, longest, isGood) => Array.isArray(list) && list.length <= longest && list.every(isGood);

/** The match in this text, with nothing but the fields that belong there. Null if it is something else. */
export function read(text) {
  let sent;
  try {
    sent = JSON.parse(text) ?? {};
  } catch {
    return null;
  }
  const { id, name, aids, players, network, seed, rules, moves, scores } = sent;
  const { contract_order: order, ...switches } = rules ?? {};
  const isGood =
    isText(id, 36) && /^[0-9a-f-]{36}$/.test(id) &&
    isText(name, 30) &&
    isText(network, 100) &&
    isList(aids, AIDS.length, (aid) => AIDS.includes(aid)) &&
    isList(players, 4, (player) => PLAYERS.includes(player)) && players.length === 4 &&
    Number.isSafeInteger(seed) && seed > 0 &&
    (order === null || (isList(order, 5, (contract) => CONTRACTS.includes(contract)) && new Set(order).size === 5)) &&
    Object.keys(switches).sort().join() === [...SWITCHES].sort().join() &&
    Object.values(switches).every((value) => typeof value === "boolean") &&
    isList(moves, 3000, (move) => isText(move, 9) && MOVE.test(move)) &&
    isList(scores, 4, Number.isSafeInteger) && scores.length === 4;
  return isGood ? { id, name, aids, players, network, seed, rules, moves, scores } : null;
}
