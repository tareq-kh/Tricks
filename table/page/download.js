// Fetches a large file, even if the connection breaks: phones stop a download when the page is out of sight.

const PAUSE = 1500; // ms before the next try

/**
 * The file and its version. Gives up after so many tries without a single new byte.
 * `show` learns which part of the file is here, from 0 to 1, or NaN if nobody knows.
 */
async function download(address, most, show) {
  let [pieces, size, whole, version] = [[], 0, 0, ""];
  for (let tries = 1; ; tries++) {
    try {
      const answer = await fetch(address, size ? { headers: { Range: `bytes=${size}-` } } : {});
      if (answer.status === 416) [pieces, size] = [[], 0]; // nothing is left there
      if (!answer.ok) throw new Error(`the server says ${answer.status}`);
      const now = answer.headers.get("etag") ?? "";
      if (size && (answer.status !== 206 || plain(now) !== plain(version))) {
        // This is the whole file, or a piece of another one. Start again.
        [pieces, size] = [[], 0];
        if (answer.status === 206) continue;
      }
      if (!size) [version, whole] = [now, Number(answer.headers.get("content-length"))];
      for (const reader = answer.body.getReader(); ; ) {
        const { done, value } = await reader.read();
        if (done) return { file: await new Blob(pieces).arrayBuffer(), version };
        pieces.push(value);
        size += value.length;
        tries = 0;
        show(whole ? Math.min(size / whole, 1) : NaN);
      }
    } catch (error) {
      if (tries >= most) throw error;
    }
    await new Promise((done) => setTimeout(done, PAUSE));
    if (document.hidden) await new Promise((done) => document.addEventListener("visibilitychange", done, { once: true }));
  }
}

// A server marks the version of a compressed answer as weak.
const plain = (version) => version.replace(/^W\//, "");
