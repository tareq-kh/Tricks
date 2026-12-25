// Where everything lies on the felt. Places are centres, in pixels.

const between = (low, value, high) => Math.max(low, Math.min(value, high));

/** The sizes and places that depend only on how large the felt is. */
function measure(width, height) {
  const narrow = width < 600;
  const card = narrow ? between(40, (width - 10) / 7, 76) : between(56, Math.min(width / 9.6, height / 5.7), 124);
  const tall = card * 1.4;
  const small = narrow ? 34 : between(36, card * 0.5, 46);
  const plate = narrow ? 84 : 126;
  const barTop = height - tall * (narrow ? 1.78 : 1) - 56;
  const topCards = (narrow ? 32 : 8) + small * 0.7;
  const topPlate = topCards + small * 0.2 + 25;
  const [top, bottom] = [topPlate + 34, barTop - 8];
  const middle = (top + bottom) / 2;
  const side = narrow ? top + 24 : middle - small * 0.7;
  const seats = [
    { x: plate / 2 + 8, y: barTop + (narrow ? -30 : 20) },
    { x: width - plate / 2 - 8, y: side },
    { x: width / 2, y: topPlate },
    { x: plate / 2 + 8, y: side },
  ];
  const grid = trixGrid(width - 2 * plate - 36, bottom - top);
  // A panel stays between the plates, or covers them where the felt is narrow.
  const panel = Math.min(width - (narrow ? 20 : 2 * plate + 40), 620);
  const columns = width < 500 ? 2 : panel < 490 ? 3 : 5;
  return { width, height, narrow, card, tall, small, plate, barTop, topCards, top, bottom, middle, seats, grid, panel, columns };
}

/** How large the Trix cards can be: in a row for each suit, or in columns where rows get too small. */
function trixGrid(width, height) {
  const inRows = Math.min(width / 13.2, height / 4 / 1.5);
  if (inRows >= 36) return { columns: false, card: inRows, across: inRows * 1.07, down: inRows * 1.48 };
  const card = Math.min(width / 4.2, height / 6.6, 76);
  return { columns: true, card, across: Math.min(width / 4, card * 1.12), down: Math.min((height - card * 1.4) / 12, card * 0.6) };
}

/** The place of a card in Trix. In columns the cards overlap, and only the lowest shows in full. */
function slotOf(card, { width, middle, grid }) {
  const [rank, line] = [rankOf(card), [2, 3, 1, 0][suitOf(card)]];
  const [x, y] = grid.columns ? [line - 1.5, 6 - rank] : [rank - 6, line - 1.5];
  return { x: width / 2 + x * grid.across, y: middle + y * grid.down, width: grid.card, order: 13 - rank };
}

/** Suits in an order that keeps two of the same colour apart. */
function suitOrder(cards) {
  const holds = (suit) => cards.some((card) => suitOf(card) === suit);
  if (!holds(2)) return [3, 1, 0];
  if (!holds(0)) return [2, 3, 1];
  return [3, 2, 0, 1];
}

/** The cards of a hand, sorted by the suits it was dealt. */
function sorted(hand, dealt) {
  const suits = suitOrder(dealt);
  const key = (card) => suits.indexOf(suitOf(card)) * 13 + rankOf(card);
  return [...hand].sort((a, b) => key(a) - key(b));
}

/**
 * The place of every card: x, y, width, turn, order from below, and whether its face shows.
 *
 * `trick` holds the cards to show in the middle, and `open` says for each seat whether its hand
 * is visible.
 */
function placeCards(now, size, trick, open) {
  const places = Array.from({ length: 52 }, () => ({
    x: size.width / 2, y: size.middle, width: size.small, turn: 0, order: 0, up: false, gone: true,
  }));
  const put = (card, place) => Object.assign(places[card], { turn: 0, up: true, gone: false }, place);
  const inTrick = new Set(trick.map(([, card]) => card));

  for (let seat = 0; seat < 4; seat++) {
    const hand = now.hands[seat].filter((card) => !inTrick.has(card));
    const mine = now.plays.filter(([player]) => player === seat).map(([, card]) => card);
    if (seat === 0) {
      placeHand(open[0] ? sorted(hand, [...hand, ...mine]) : shuffled(hand, now.deal), size, (card, place) => put(card, { ...place, up: open[0] }));
    } else {
      placeFan(now, seat, hand, [...hand, ...mine], size, open[seat], put);
    }
    placeTaken(now, seat, inTrick, size, places, put);
  }

  const [dx, dy] = [size.card * 0.78, Math.min(size.card * 0.72, (size.bottom - size.top - size.tall * 0.92) / 2)];
  trick.forEach(([seat, card], i) => put(card, {
    x: size.width / 2 + [0, dx, 0, -dx][seat],
    y: size.middle + [dy, 0, -dy, 0][seat],
    width: size.card * 0.92,
    turn: [-2, 3, 2, -4][seat],
    order: 40 + i,
  }));
  if (now.contract === "trix") now.plays.forEach(([, card]) => put(card, slotOf(card, size)));
  return places;
}

/** Your own hand along the edge: one row, or two when the felt is narrow. */
function placeHand(cards, size, put) {
  const rows = size.narrow && cards.length > 7 ? [cards.slice(0, Math.ceil(cards.length / 2)), cards.slice(Math.ceil(cards.length / 2))] : [cards];
  rows.forEach((row, line) => {
    const step = Math.min(size.card * (size.narrow ? 1 : 0.72), (size.width - 16 - size.card) / Math.max(row.length - 1, 1));
    const y = size.height - 8 - size.tall / 2 - (rows.length - 1 - line) * size.tall * 0.78;
    row.forEach((card, i) => put(card, {
      x: size.width / 2 + (i - (row.length - 1) / 2) * step, y, width: size.card, order: 20 + line * 13 + i,
    }));
  });
}

// A hidden hand lies in no particular order, so that the place a card leaves says nothing.
const shuffled = (cards, deal) => [...cards].sort((a, b) => ((a * 37 + deal * 17) % 53) - ((b * 37 + deal * 17) % 53));

/** The hand of another player: a fan next to the name plate, with doubled cards open at its inner end. */
function placeFan(now, seat, hand, dealt, size, open, put) {
  const { x, y } = size.seats[seat];
  const above = seat === 2;
  const first = above ? size.topCards : y + 28 + size.small * 0.7;
  if (open) {
    const step = above ? size.small * 0.38 : (size.plate - size.small) / 6;
    const length = above ? 13 : 7;
    sorted(hand, dealt).forEach((card, i) => {
      const inRow = Math.min(hand.length - (i - (i % length)), length);
      const line = Math.floor(i / length);
      put(card, { x: x + ((i % length) - (inRow - 1) / 2) * step, y: first + line * size.small * 0.62, width: size.small, order: 6 + i });
    });
    return;
  }
  const doubled = hand.filter((card) => now.doubled[seat].includes(card));
  const hidden = hand.filter((card) => !doubled.includes(card));
  const step = (size.plate * 0.94 - size.small) / 12;
  shuffled(hidden, now.deal).forEach((card, i) => {
    put(card, { x: x + (i - (hidden.length - 1) / 2) * step, y: first, width: size.small, order: 6 + i, up: false });
  });
  const inward = seat === 1 ? -1 : 1;
  doubled.forEach((card, i) => put(card, {
    x: x + inward * ((hidden.length / 2) * step + size.small * (0.45 + 0.6 * i)),
    y: first + size.small * 0.12,
    width: size.small,
    order: 20 + i,
  }));
}

/** What a player has taken: penalty cards face up, or one card face down for each Ltoosh trick. */
function placeTaken(now, seat, inTrick, size, places, put) {
  const taken = now.captured[seat].filter((card) => !inTrick.has(card));
  const plate = size.seats[seat];
  for (const card of taken) Object.assign(places[card], { x: plate.x, y: plate.y, order: 60 });
  const tricks = now.plays.filter((_, i) => i % 4 === 0).map(([, card]) => card);
  const show = {
    king: (card) => card === 46,
    queens: (card) => rankOf(card) === 10,
    diamonds: (card) => suitOf(card) === 1,
    ltoosh: (card) => tricks.includes(card),
  }[now.contract];
  const shown = taken.filter((card) => show?.(card));

  const width = size.small * (size.narrow ? 0.72 : 0.78);
  const [step, down] = [width * 0.42, width * 0.62];
  const edge = size.plate / 2 + 8 + width / 2;
  // Beside the plate, or where that is in the way: above your own, below those at the sides.
  let [x, y, length] = [plate.x + (seat === 1 ? -edge : edge), plate.y, 7];
  if (seat === 0 && size.narrow) length = 13;
  else if (seat === 0) [x, y, length] = [8 + width / 2, plate.y - 30 - width * 0.7, 13];
  else if (seat !== 2 && size.narrow) [x, y, length] = [x + (seat === 1 ? 1 : -1) * (8 + width), plate.y + 32 + size.small * 2.1, 5];
  shown.forEach((card, i) => {
    const inRow = Math.min(shown.length - (i - (i % length)), length);
    // The fans at the right end where the others begin, so that every corner stays visible.
    const place = seat === 1 ? (i % length) - (inRow - 1) : i % length;
    put(card, { x: x + place * step, y: y + Math.floor(i / length) * down, width, order: 6 + i, up: now.contract !== "ltoosh" });
  });
}
