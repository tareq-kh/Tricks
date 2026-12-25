// How the 52 cards look. A card is drawn on a sheet of 100 by 140.

const RANK_NAMES = ["Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine", "Ten", "Jack", "Queen", "King", "Ace"];
const SUIT_NAMES = ["clubs", "diamonds", "hearts", "spades"];
const RANK_SIGNS = ["2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K", "A"];
const SUIT_SIGNS = ["♣", "♦", "♥", "♠"];

const rankOf = (card) => card >> 2;
const suitOf = (card) => card & 3;
const isRed = (card) => suitOf(card) === 1 || suitOf(card) === 2;
const signOf = (card) => RANK_SIGNS[rankOf(card)] + SUIT_SIGNS[suitOf(card)];
const nameOf = (card) => `${RANK_NAMES[rankOf(card)]} of ${SUIT_NAMES[suitOf(card)]}`;

// Where the suit signs of a number card go, for each rank from 2 to 10.
const PIPS = [
  [[50, 32], [50, 108]],
  [[50, 32], [50, 70], [50, 108]],
  [[37, 32], [63, 32], [37, 108], [63, 108]],
  [[37, 32], [63, 32], [50, 70], [37, 108], [63, 108]],
  [[37, 32], [63, 32], [37, 70], [63, 70], [37, 108], [63, 108]],
  [[37, 32], [63, 32], [50, 51], [37, 70], [63, 70], [37, 108], [63, 108]],
  [[37, 32], [63, 32], [50, 51], [37, 70], [63, 70], [50, 89], [37, 108], [63, 108]],
  [[37, 30], [63, 30], [37, 56.5], [63, 56.5], [50, 70], [37, 83.5], [63, 83.5], [37, 110], [63, 110]],
  [[37, 30], [63, 30], [50, 43], [37, 56.5], [63, 56.5], [37, 83.5], [63, 83.5], [50, 97], [37, 110], [63, 110]],
];

const pip = (suit, x, y, size) =>
  `<use href="#suit-${suit}" x="${x - size / 2}" y="${y - size / 2}" width="${size}" height="${size}"${
    y > 70 ? ` transform="rotate(180 ${x} ${y})"` : ""
  }/>`;

/** The front of a card, as SVG. */
function drawFace(card) {
  const [rank, suit] = [rankOf(card), suitOf(card)];
  const ten = rank === 8 ? " ten" : "";
  const corner = `<text x="13" y="28" class="rank${ten}">${RANK_SIGNS[rank]}</text>${pip(suit, 13, 43, 19)}`;
  let middle;
  if (rank < 9) {
    middle = PIPS[rank].map(([x, y]) => pip(suit, x, y, 20)).join("");
  } else if (rank === 12) {
    middle = `<use href="#star" x="22" y="42" width="56" height="56" class="halo"/>${pip(suit, 50, 70, 40)}`;
  } else {
    const figure = `<use href="#figure-${RANK_SIGNS[rank]}" width="100" height="70"/>`;
    middle = `<g clip-path="url(#frame)"><rect width="100" height="140" class="ground"/>${figure}
      <g transform="rotate(180 50 70)">${figure}</g><rect x="25" y="67.5" width="50" height="5" class="belt"/></g>
      <rect x="25" y="10" width="50" height="120" rx="3" class="edge"/>`;
  }
  return `<svg class="face ${isRed(card) ? "red" : "black"}" viewBox="0 0 100 140" aria-hidden="true">
    ${corner}<g transform="rotate(180 50 70)">${corner}</g>${middle}</svg>`;
}
