// Sends the matches that people play online to whoever runs the table, if they agree to it.

// Where the matches go. Only the page online has such a place: see vercel.json.
const MATCHES = document.documentElement.dataset.matches;

// What only this match has: the name under which it is kept, what the person used that a real table
// does not offer, and how many moves had been made when it last arrived.
let record = { id: "", aids: [], arrived: 0 };

function startRecord(...aids) {
  if (!MATCHES) return;
  if (options.openHands) aids.push("hands");
  record = { id: crypto.randomUUID(), aids, arrived: 0 };
}

function noteAid(aid) {
  if (!record.aids.includes(aid)) record.aids.push(aid);
}

/** Asks whether the matches may be sent. Without an answer, nothing changes. */
async function askToSend() {
  const dialog = $("send-dialog");
  $("send-name").value = options.name;
  dialog.returnValue = "";
  dialog.showModal();
  await new Promise((done) => dialog.addEventListener("close", done, { once: true }));
  if (dialog.returnValue) options.sends = dialog.returnValue === "yes";
  options.name = $("send-name").value.trim();
  remember();
  showSending();
}

function showSending() {
  $("sending").hidden = !MATCHES;
  $("sending-now").textContent = options.sends ? "Your matches are sent, to improve the AI." : "Your matches are not sent.";
}

/** Sends the match after every kingdom. The newest one takes the place of what was there before. */
async function sendMatch() {
  if (!MATCHES || !options.sends || now.deal % 5 || record.arrived === now.moves.length) return;
  const { id, aids } = record;
  const made = now.moves.length;
  const players = options.players.map((player) => (player === "network" && !trained ? "search" : player));
  const body = JSON.stringify({ id, name: options.name, aids, players, network: version, ...JSON.parse(game.save()) });
  for (const seconds of [2, 10, 0]) {
    const answer = await fetch(MATCHES, { method: "POST", body, keepalive: true }).catch(() => null);
    if (record.id !== id) return;
    if (answer?.ok) {
      record.arrived = made;
      return remember();
    }
    await new Promise((done) => setTimeout(done, 1000 * seconds));
  }
}
