/** Helpers shared by the headless-Chrome scripts in this directory. */

import { existsSync, readFileSync, statSync } from 'node:fs';
import { extname, resolve, sep } from 'node:path';

export const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'application/javascript; charset=utf-8',
  '.mjs': 'application/javascript; charset=utf-8',
  '.wasm': 'application/wasm',
  '.json': 'application/json; charset=utf-8',
  '.tif': 'image/tiff',
};

export function findChrome(override) {
  const candidates = [
    override,
    process.env.CHROME_BIN,
    '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
    '/Applications/Chromium.app/Contents/MacOS/Chromium',
    '/usr/bin/google-chrome',
    '/usr/bin/google-chrome-stable',
    '/usr/bin/chromium',
    '/usr/bin/chromium-browser',
  ].filter(Boolean);
  for (const c of candidates) {
    if (existsSync(c)) return c;
  }
  throw new Error('Could not find Chrome/Chromium binary. Pass --chrome /path/to/chrome.');
}

export function isWithinRoot(candidatePath, rootDir) {
  const r = resolve(rootDir);
  const p = resolve(candidatePath);
  return p === r || p.startsWith(r.endsWith(sep) ? r : r + sep);
}

export function safeResolveUnder(rootDir, relPath) {
  let decoded;
  try {
    decoded = decodeURIComponent(relPath);
  } catch {
    return null;
  }
  if (decoded.includes('\0')) return null;
  const target = resolve(rootDir, decoded);
  return isWithinRoot(target, rootDir) ? target : null;
}

/** Parse a `Range` header, suffix ranges included; `null` means unsatisfiable or malformed. */
export function parseByteRange(rangeHeader, total) {
  const suf = /^bytes=-(\d+)$/.exec(rangeHeader);
  if (suf) {
    const n = Number(suf[1]);
    if (!Number.isSafeInteger(n) || n <= 0 || total === 0) return null;
    const start = Math.max(0, total - n);
    return { start, end: total - 1 };
  }
  const m = /^bytes=(\d+)-(\d*)$/.exec(rangeHeader);
  if (!m) return null;
  const start = Number(m[1]);
  const end = m[2] ? Math.min(Number(m[2]), total - 1) : total - 1;
  if (!Number.isSafeInteger(start) || !Number.isSafeInteger(end)) return null;
  if (start >= total || start > end) return null;
  return { start, end };
}

export function readFileOrReplyError(res, filePath) {
  try {
    return readFileSync(filePath);
  } catch (err) {
    const status = err && err.code === 'ENOENT' ? 404 : 500;
    res.writeHead(status, { 'content-type': 'text/plain; charset=utf-8' });
    res.end(status === 404 ? 'Not Found' : 'Internal Server Error');
    return null;
  }
}

/** Serve a file with CORS headers and single `bytes=start-[end]` ranges; other ranges get a 200. */
export function sendRange(req, res, filePath, { delayMs = 0, onRange } = {}) {
  const buf = readFileSync(filePath);
  const st = statSync(filePath);
  const etag = `"${st.size}-${Math.floor(st.mtimeMs)}"`;
  const headers = {
    'Content-Type': MIME[extname(filePath)] || 'application/octet-stream',
    'Accept-Ranges': 'bytes',
    ETag: etag,
    'Access-Control-Allow-Origin': '*',
    'Access-Control-Allow-Methods': 'GET, HEAD, OPTIONS',
    'Access-Control-Allow-Headers': 'Range, If-Match, If-None-Match',
    'Access-Control-Expose-Headers': 'Content-Range, Content-Length, Accept-Ranges, ETag',
  };
  const respond = () => {
    if (res.writableEnded) return;
    if (req.method === 'OPTIONS') {
      res.writeHead(204, headers);
      res.end();
      return;
    }
    const range = req.headers.range;
    if (range) {
      onRange?.();
      const m = /^bytes=(\d+)-(\d*)$/.exec(range);
      if (m) {
        const start = Number(m[1]);
        const end = m[2] ? Math.min(Number(m[2]), buf.length - 1) : buf.length - 1;
        if (start >= buf.length || start > end) {
          res.writeHead(416, { ...headers, 'Content-Range': `bytes */${buf.length}` });
          res.end();
          return;
        }
        const slice = buf.subarray(start, end + 1);
        res.writeHead(206, {
          ...headers,
          'Content-Range': `bytes ${start}-${end}/${buf.length}`,
          'Content-Length': String(slice.length),
        });
        res.end(slice);
        return;
      }
    }
    res.writeHead(200, { ...headers, 'Content-Length': String(buf.length) });
    res.end(buf);
  };
  if (delayMs > 0) {
    setTimeout(respond, delayMs);
  } else {
    respond();
  }
}

/** Page-side source of `compareRgba(wasm, oracle)` for 256x256 RGBA tiles. */
export const COMPARE_RGBA_SOURCE = `
const EXPECTED_BYTES = 256 * 256 * 4;

function compareRgba(w, o) {
  if (!w || !o || w.length !== EXPECTED_BYTES || o.length !== EXPECTED_BYTES) {
    return {
      lengthMismatch: true,
      wLen: w ? w.length : -1,
      oLen: o ? o.length : -1,
    };
  }
  const n = 256 * 256;
  let oracleOpaque = 0, wasmOpaque = 0, bothOpaque = 0;
  let alphaDiffCount = 0, alphaSumAbs = 0, alphaMaxDiff = 0;
  let rgbSumAbs = 0, rgbMaxDiff = 0;
  for (let i = 0; i < n; i++) {
    const k = i * 4;
    const waVal = w[k + 3], oaVal = o[k + 3];
    const wa = waVal > 0, oa = oaVal > 0;
    if (oa) oracleOpaque++;
    if (wa) wasmOpaque++;
    const da = Math.abs(waVal - oaVal);
    if (da > 0) {
      alphaDiffCount++;
      alphaSumAbs += da;
      if (da > alphaMaxDiff) alphaMaxDiff = da;
    }
    if (wa && oa) {
      bothOpaque++;
      const dr = Math.abs(w[k] - o[k]);
      const dg = Math.abs(w[k + 1] - o[k + 1]);
      const db = Math.abs(w[k + 2] - o[k + 2]);
      rgbSumAbs += dr + dg + db;
      const md = Math.max(dr, dg, db);
      if (md > rgbMaxDiff) rgbMaxDiff = md;
    }
  }
  const coverageLossPct = oracleOpaque > 0
    ? +(((oracleOpaque - bothOpaque) / oracleOpaque) * 100).toFixed(3)
    : (wasmOpaque > 0 ? 100 : 0);
  return {
    lengthMismatch: false,
    oracleOpaque,
    wasmOpaque,
    bothOpaque,
    coverageLossPct,
    alphaDiffCount,
    alphaMismatchPct: +((alphaDiffCount / n) * 100).toFixed(3),
    alphaMae: +(alphaSumAbs / n).toFixed(3),
    alphaMaxDiff,
    rgbMae: bothOpaque ? +(rgbSumAbs / (bothOpaque * 3)).toFixed(3) : 0,
    rgbMaxDiff,
  };
}
`;
