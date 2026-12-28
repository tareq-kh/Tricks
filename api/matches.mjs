// Keeps the matches that people play online, in the storage of the project on Vercel. Whoever knows the
// address of a file can read it. The random name of the match keeps others from finding it.

import { put } from "@vercel/blob";
import { LONGEST, read } from "../table/record.mjs";

const answer = (status) => new Response(null, { status });

export async function POST(request) {
  const from = request.headers.get("origin");
  if (from && new URL(from).host !== request.headers.get("host")) return answer(403);
  const text = await request.text();
  if (text.length > LONGEST) return answer(413);
  const match = read(text);
  if (!match) return answer(400);
  await put(`matches/${match.id}.json`, JSON.stringify(match), {
    access: "public",
    // The first name is for a store that was connected with the prefix GAMES.
    token: process.env.GAMES_READ_WRITE_TOKEN ?? process.env.BLOB_READ_WRITE_TOKEN,
    addRandomSuffix: false,
    allowOverwrite: true, // the match goes on, and is sent again after every kingdom
    cacheControlMaxAge: 60, // seconds, the least there is
    contentType: "application/json",
  });
  return answer(204);
}
