// Keeps the matches that people play online, in the private storage of the project on Vercel.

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
    access: "private",
    addRandomSuffix: false,
    allowOverwrite: true, // the match goes on, and is sent again after every kingdom
    contentType: "application/json",
  });
  return answer(204);
}
