/* ==========================================================================
   Drone Show Portrait
   Plain HTML + CSS + JS, one <canvas>. No libraries, no network.
   Sections:
     1. utilities            6. drone placement
     2. canvas / layout      7. animation (the 27 s show)
     3. photo processing     8. fireworks
     4. face / skin / bust   9. sound (Web Audio, synthesized)
     5. name font           10. UI + main loop
   ========================================================================== */
(function () {
'use strict';

/* ---------------- 1. utilities ---------------- */
const TAU = Math.PI * 2;
const clamp = (v, a, b) => v < a ? a : (v > b ? b : v);
const lerp = (a, b, t) => a + (b - a) * t;
// smoothstep and the smootherstep (Ken Perlin) easing used everywhere
const sstep = (x) => { x = clamp(x, 0, 1); return x * x * (3 - 2 * x); };
const sstep3 = (x) => { x = clamp(x, 0, 1); return x * x * x * (x * (x * 6 - 15) + 10); };
const easeOut = (x) => 1 - Math.pow(1 - clamp(x, 0, 1), 3);

function mulberry(seed) {
  let a = seed >>> 0;
  return function () {
    a |= 0; a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// percentile of a numeric array (copy is sorted; fine for one-time use)
function percentile(arr, p) {
  if (!arr.length) return 0;
  const s = Float64Array.from(arr).sort();
  return s[clamp(Math.floor(p * (s.length - 1)), 0, s.length - 1)];
}

/* ---------------- 2. canvas ---------------- */
const canvas = document.getElementById('scene');
const ctx = canvas.getContext('2d');
let W = 0, H = 0, DPR = 1;
let skyGrad = null, skylineCV = null;

function resize() {
  DPR = Math.min(window.devicePixelRatio || 1, 2);
  W = window.innerWidth; H = window.innerHeight;
  canvas.width = Math.round(W * DPR);
  canvas.height = Math.round(H * DPR);
  ctx.setTransform(DPR, 0, 0, DPR, 0, 0);
  skyGrad = ctx.createLinearGradient(0, 0, 0, H * 0.965);
  skyGrad.addColorStop(0, '#010207');
  skyGrad.addColorStop(1, '#0a0b1a');
  buildSkyline();
  // layoutDirty is set by the debounced resize handler below
}
let resizeTimer = null;
window.addEventListener('resize', () => {
  resize();
  // rebuilding drones on every drag event is wasteful - debounce it
  clearTimeout(resizeTimer);
  resizeTimer = setTimeout(() => { layoutDirty = true; }, 150);
});

/* ---------------- 3. photo processing ----------------
   Everything below works on a small copy of the photo, 360 px wide.
   Result P contains plain arrays we can index like pixels.            */
const SMALL_W = 360;
let P = null;          // processed photo (null = no photo / couldn't load)
let photoImg = null;  // current HTMLImageElement or canvas

function makeCanvas(w, h) {
  const c = document.createElement('canvas');
  c.width = Math.max(1, Math.round(w)); c.height = Math.max(1, Math.round(h));
  return c;
}

// k-means (k clusters, fixed iterations) on RGB samples -> {centroids, counts}
function kmeans(samples, k, iters) {
  const n = samples.length;
  // seed centroids with spread-out samples
  const cents = [];
  for (let i = 0; i < k; i++) {
    const s = samples[Math.floor((i + 0.5) * n / k)];
    cents.push([s[0], s[1], s[2]]);
  }
  const assign = new Int32Array(n);
  for (let it = 0; it < iters; it++) {
    // assign
    for (let i = 0; i < n; i++) {
      const s = samples[i]; let best = 0, bd = 1e18;
      for (let c = 0; c < k; c++) {
        const dx = s[0] - cents[c][0], dy = s[1] - cents[c][1], dz = s[2] - cents[c][2];
        const d = dx * dx + dy * dy + dz * dz;
        if (d < bd) { bd = d; best = c; }
      }
      assign[i] = best;
    }
    // update
    const sum = Array.from({ length: k }, () => [0, 0, 0, 0]);
    for (let i = 0; i < n; i++) {
      const c = assign[i], s = samples[i];
      sum[c][0] += s[0]; sum[c][1] += s[1]; sum[c][2] += s[2]; sum[c][3]++;
    }
    for (let c = 0; c < k; c++) {
      if (sum[c][3] > 0) {
        cents[c][0] = sum[c][0] / sum[c][3];
        cents[c][1] = sum[c][1] / sum[c][3];
        cents[c][2] = sum[c][2] / sum[c][3];
      }
    }
  }
  const counts = cents.map(() => 0);
  for (let i = 0; i < n; i++) counts[assign[i]]++;
  return { cents, counts };
}

// Analyse a drawable image (HTMLImageElement or canvas). Returns P or null.
function analyzePhoto(img, depth) {
  depth = depth || 0;
  const iw = img.width || img.naturalWidth, ih = img.height || img.naturalHeight;
  if (!iw || !ih) return null;
  const sw = SMALL_W, sh = Math.max(1, Math.round(SMALL_W * ih / iw));
  const cv = makeCanvas(sw, sh);
  const g = cv.getContext('2d', { willReadFrequently: true });
  g.drawImage(img, 0, 0, sw, sh);
  const im = g.getImageData(0, 0, sw, sh).data;

  const n = sw * sh;
  const R = new Float32Array(n), G = new Float32Array(n), B = new Float32Array(n);
  const A = new Uint8Array(n);
  for (let i = 0; i < n; i++) {
    R[i] = im[i * 4]; G[i] = im[i * 4 + 1]; B[i] = im[i * 4 + 2]; A[i] = im[i * 4 + 3];
  }

  /* ---- (a) background removal ---- */
  // samples: top 3 rows + outer 3 columns of the upper 62%
  const samples = [];
  const upperRows = Math.floor(sh * 0.62);
  for (let y = 0; y < Math.min(3, sh); y++)
    for (let x = 0; x < sw; x++) samples.push([R[y * sw + x], G[y * sw + x], B[y * sw + x]]);
  for (let y = 0; y < upperRows; y++)
    for (let x = 0; x < Math.min(3, sw); x++) {
      samples.push([R[y * sw + x], G[y * sw + x], B[y * sw + x]]);
      samples.push([R[y * sw + sw - 1 - x], G[y * sw + sw - 1 - x], B[y * sw + sw - 1 - x]]);
    }
  const km = kmeans(samples, 4, 10);
  // keep clusters with >=10% of samples as background colours
  const bgCents = [];
  for (let c = 0; c < 4; c++) if (km.counts[c] >= samples.length * 0.10) bgCents.push(km.cents[c]);
  if (!bgCents.length) bgCents.push(km.cents[0]);

  const bgDist = new Float32Array(n);
  const sampleDists = [];
  const d2c = (r, g, b, c) => {
    const dr = r - c[0], dg = g - c[1], db = b - c[2];
    return Math.sqrt(dr * dr + dg * dg + db * db);
  };
  for (let i = 0; i < n; i++) {
    let bd = 1e18;
    for (const c of bgCents) { const d = d2c(R[i], G[i], B[i], c); if (d < bd) bd = d; }
    bgDist[i] = bd;
  }
  for (let i = 0; i < samples.length; i++) {
    const s = samples[i]; let bd = 1e18;
    for (const c of bgCents) { const d = d2c(s[0], s[1], s[2], c); if (d < bd) bd = d; }
    sampleDists.push(bd);
  }
  const spread = percentile(sampleDists, 0.85);
  const tol = clamp(spread * 1.6 + 16, 24, 72);

  // protected oval (first pass): centred 50%x, 42%y, radii 13%W 18%H
  const pCX = sw * 0.5, pCY = sh * 0.42, pRX = sw * 0.13, pRY = sh * 0.18;
  const inProtected = (x, y) => {
    const dx = (x - pCX) / pRX, dy = (y - pCY) / pRY;
    return dx * dx + dy * dy < 1;
  };

  // flood fill from all four borders through bgDist < tol (alpha<128 counts as bg)
  const reach = new Uint8Array(n); // 1 = background
  const q = new Int32Array(n); let qh = 0, qt = 0;
  const tryPush = (x, y) => {
    if (x < 0 || y < 0 || x >= sw || y >= sh) return;
    const i = y * sw + x;
    if (reach[i]) return;
    if (inProtected(x, y)) return;
    if (A[i] < 128 || bgDist[i] < tol) { reach[i] = 1; q[qt++] = i; }
  };
  for (let x = 0; x < sw; x++) { tryPush(x, 0); tryPush(x, sh - 1); }
  for (let y = 0; y < sh; y++) { tryPush(0, y); tryPush(sw - 1, y); }
  while (qh < qt) {
    const i = q[qh++], x = i % sw, y = (i / sw) | 0;
    tryPush(x + 1, y); tryPush(x - 1, y); tryPush(x, y + 1); tryPush(x, y - 1);
  }

  // subject = not reached; keep only the largest connected piece
  const subject = new Uint8Array(n);
  const seen = new Uint8Array(n);
  let bestSize = 0, bestComp = null;
  const compQ = new Int32Array(n);
  for (let i = 0; i < n; i++) {
    if (reach[i] || seen[i] || A[i] < 128) continue;
    // BFS this component
    let qh2 = 0, qt2 = 0; compQ[qt2++] = i; seen[i] = 1;
    const comp = [];
    while (qh2 < qt2) {
      const j = compQ[qh2++]; comp.push(j);
      const x = j % sw, y = (j / sw) | 0;
      const nb = [j + 1, j - 1, j + sw, j - sw];
      for (const k of nb) {
        if (k < 0 || k >= n) continue;
        const nx = k % sw;
        if (Math.abs(nx - x) > 1) continue; // no wrap-around
        if (reach[k] || seen[k] || A[k] < 128) continue;
        seen[k] = 1; compQ[qt2++] = k;
      }
    }
    if (comp.length > bestSize) { bestSize = comp.length; bestComp = comp; }
  }
  let frac = bestSize / n;
  let softOval = false;
  if (frac < 0.05 || frac > 0.92) {
    // can't separate -> soft head-and-shoulders oval around the face area
    softOval = true; bestComp = null;
  } else {
    for (const i of bestComp) subject[i] = 1;
  }
  if (softOval) {
    // ellipse centred a bit above middle, generous shoulders
    const cx = sw * 0.5, cy = sh * 0.46, rx = sw * 0.24, ry = sh * 0.36;
    for (let y = 0; y < sh; y++) for (let x = 0; x < sw; x++) {
      const dx = (x - cx) / rx, dy = (y - cy) / ry, d = dx * dx + dy * dy;
      if (d < 1) subject[y * sw + x] = d < 0.75 ? 1 : (1 - d) / 0.25 > 0.5 ? 1 : 0;
    }
  }

  /* ---- (b) face finding ---- */
  const lum0 = new Float32Array(n);
  for (let i = 0; i < n; i++) lum0[i] = 0.299 * R[i] + 0.587 * G[i] + 0.114 * B[i];

  // is the photo nearly colourless?
  let chSum = 0, chCnt = 0;
  for (let i = 0; i < n; i += 7) {
    const mx = Math.max(R[i], G[i], B[i]), mn = Math.min(R[i], G[i], B[i]);
    chSum += mx - mn; chCnt++;
  }
  const bwPhoto = (chSum / chCnt) < 16;

  const cand = new Uint8Array(n);
  const skinLum = [];
  if (!bwPhoto) {
    // skin test in YCbCr
    for (let i = 0; i < n; i++) {
      if (!subject[i]) continue;
      const r = R[i], g = G[i], b = B[i];
      const Y = 0.299 * r + 0.587 * g + 0.114 * b;
      const Cb = 128 - 0.1687 * r - 0.3313 * g + 0.5 * b;
      const Cr = 128 + 0.5 * r - 0.4187 * g - 0.0813 * b;
      if (Y > 30 && Cr > 136 && Cr < 178 && Cb > 80 && Cb < 132 && r > b) {
        cand[i] = 1; skinLum.push(Y);
      }
    }
  } else {
    // black & white: bright pixels in the upper 70% of the subject
    let sTop = sh, sBot = 0;
    const lums = [];
    for (let i = 0; i < n; i++) if (subject[i]) { const y = (i / sw) | 0; if (y < sTop) sTop = y; if (y > sBot) sBot = y; }
    const cutY = sTop + (sBot - sTop) * 0.7;
    for (let i = 0; i < n; i++) if (subject[i] && (i / sw | 0) <= cutY) lums.push(lum0[i]);
    const thr = percentile(lums, 0.62);
    for (let i = 0; i < n; i++) if (subject[i] && (i / sw | 0) <= cutY && lum0[i] >= thr) { cand[i] = 1; skinLum.push(lum0[i]); }
  }
  // keep only skin pixels brighter than 0.55 x the 90th percentile skin brightness
  const skinThr = percentile(skinLum, 0.9) * 0.55;
  for (let i = 0; i < n; i++) if (cand[i] && lum0[i] < skinThr) cand[i] = 0;

  // connected blobs of candidates
  const minBlob = Math.max(30, n * 0.0004);
  const blobs = [];
  const vis = new Uint8Array(n);
  for (let i = 0; i < n; i++) {
    if (!cand[i] || vis[i]) continue;
    let qh2 = 0, qt2 = 0; compQ[qt2++] = i; vis[i] = 1;
    let x0 = sw, x1 = 0, y0 = sh, y1 = 0, cx = 0, cy = 0, cnt = 0;
    const rows = new Map(); // y -> {minX,maxX}
    while (qh2 < qt2) {
      const j = compQ[qh2++]; cnt++;
      const x = j % sw, y = (j / sw) | 0;
      cx += x; cy += y;
      if (x < x0) x0 = x; if (x > x1) x1 = x;
      if (y < y0) y0 = y; if (y > y1) y1 = y;
      let rr = rows.get(y); if (!rr) { rr = { minX: sw, maxX: -1 }; rows.set(y, rr); }
      if (x < rr.minX) rr.minX = x; if (x > rr.maxX) rr.maxX = x;
      const nb = [j + 1, j - 1, j + sw, j - sw];
      for (const k of nb) {
        if (k < 0 || k >= n) continue;
        const nx = k % sw;
        if (Math.abs(nx - x) > 1) continue;
        if (!cand[k] || vis[k]) continue;
        vis[k] = 1; compQ[qt2++] = k;
      }
    }
    if (cnt >= minBlob) {
      blobs.push({ area: cnt, x0, x1, y0, y1, cx: cx / cnt, cy: cy / cnt, rows });
    }
  }

  // subject bounds (for scoring)
  let sX0 = sw, sX1 = 0, sY0 = sh, sY1 = 0, sN = 0;
  for (let i = 0; i < n; i++) if (subject[i]) {
    const x = i % sw, y = (i / sw) | 0;
    if (x < sX0) sX0 = x; if (x > sX1) sX1 = x;
    if (y < sY0) sY0 = y; if (y > sY1) sY1 = y;
    sN++;
  }
  if (!sN) { sX0 = 0; sX1 = sw - 1; sY0 = 0; sY1 = sh - 1; }
  const imgCX = sw / 2, imgCY = sh / 2;
  const maxDist = Math.hypot(sw, sh) / 2;

  let bestBlob = null, bestScore = -1;
  for (const b of blobs) {
    const bw = b.x1 - b.x0 + 1, bh = b.y1 - b.y0 + 1;
    const aspect = bh / bw;
    const shape = (aspect >= 0.7 && aspect <= 3) ? 1 : 0.35;
    const fill = b.area / (bw * bh);
    const fillS = fill > 0.4 ? 1 : (fill > 0.25 ? 0.6 : 0.3);
    let edge = 1;
    // touches image edge?
    for (const [y, rr] of b.rows) {
      if (rr.minX === 0 || rr.maxX === sw - 1) { edge = 0.12; break; }
    }
    const sizeP = b.area > n * 0.25 ? 0.1 : 1;
    const distC = Math.hypot(b.cx - imgCX, b.cy - imgCY);
    const centrality = clamp(1 - distC / maxDist, 0, 1);
    const subjH = Math.max(1, sY1 - sY0);
    const closeness = clamp(1 - (b.y0 - sY0) / subjH, 0, 1);
    const score = Math.sqrt(b.area) * shape * fillS * edge * sizeP * centrality * closeness;
    if (score > bestScore) { bestScore = score; bestBlob = b; }
  }

  let face = null; // {cx, cy, rx, ry, top, w, h} in small-px coords
  if (bestBlob) {
    // size the face from the TOP 45% of the blob's rows
    const bandH = Math.max(1, Math.round((bestBlob.y1 - bestBlob.y0 + 1) * 0.45));
    const bandTop = bestBlob.y0, bandBot = bestBlob.y0 + bandH - 1;
    const widths = [];
    let cxSum = 0, cySum = 0, rowsUsed = 0;
    for (let y = bandTop; y <= bandBot; y++) {
      const rr = bestBlob.rows.get(y);
      if (!rr) continue;
      widths.push(rr.maxX - rr.minX + 1);
      cxSum += (rr.minX + rr.maxX) / 2; cySum += y; rowsUsed++;
    }
    if (widths.length) {
      const fw = percentile(widths, 0.7);
      const fh = fw * 1.32;
      const fcx = cxSum / rowsUsed;
      const fcy = cySum / rowsUsed;
      const ftop = bestBlob.y0 - fw * 0.08;
      face = { cx: fcx, cy: ftop + fh / 2, rx: fw / 2 * 1.06, ry: fh / 2 * 1.06, top: ftop, w: fw, h: fh };
    }
  }
  if (!face) {
    // fallback: use the protected oval as the face
    face = { cx: pCX, cy: pCY, rx: pRX * 1.3, ry: pRY * 1.3, top: pCY - pRY * 1.3, w: pRX * 2.6, h: pRY * 2.6 };
  }

  /* ---- (c) small person -> crop the ORIGINAL and redo once ---- */
  if (depth === 0 && face.h < sh * 0.24 && face.w < sw * 0.26) {
    const scaleX = iw / sw, scaleY = ih / sh;
    const cw = Math.min(iw, face.w * 3.6 * scaleX);
    const ch = Math.min(ih, face.h * 3.3 * scaleY);
    const cx0 = clamp(face.cx * scaleX - cw / 2, 0, iw - cw);
    const cy0 = clamp((face.top - face.h * 0.75) * scaleY, 0, ih - ch);
    const crop = makeCanvas(cw, ch);
    crop.getContext('2d').drawImage(img, cx0, cy0, cw, ch, 0, 0, cw, ch);
    const again = analyzePhoto(crop, 1);
    if (again) return again;
  }

  /* ---- (d) exposure: stretch + gamma, scale RGB by newL/oldL ---- */
  const lums = [];
  for (let i = 0; i < n; i++) if (subject[i]) lums.push(lum0[i]);
  const p2 = percentile(lums, 0.02), p98 = percentile(lums, 0.985);
  const rng = Math.max(1e-6, p98 - p2);
  // face 60th percentile brightness (inside face oval)
  const faceLums = [];
  for (let y = Math.max(0, (face.cy - face.ry) | 0); y <= Math.min(sh - 1, (face.cy + face.ry) | 0); y++)
    for (let x = Math.max(0, (face.cx - face.rx) | 0); x <= Math.min(sw - 1, (face.cx + face.rx) | 0); x++) {
      const i = y * sw + x;
      if (!subject[i]) continue;
      const dx = (x - face.cx) / face.rx, dy = (y - face.cy) / face.ry;
      if (dx * dx + dy * dy < 1) faceLums.push(lum0[i]);
    }
  const faceL60raw = percentile(faceLums, 0.6);
  const t60 = clamp((faceL60raw - p2) / rng, 1e-4, 0.9999);
  const gamma = clamp(Math.log(0.66) / Math.log(t60), 0.3, 4);
  const L = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const t = clamp((lum0[i] - p2) / rng, 0, 1);
    L[i] = Math.pow(t, gamma);
  }
  // scale each pixel's RGB by newL/oldL (keeps hue)
  for (let i = 0; i < n; i++) {
    const oldL = lum0[i];
    if (oldL < 1e-4) { R[i] = G[i] = B[i] = 0; continue; }
    const f = clamp(L[i] * 255 / oldL, 0, 4);
    R[i] = clamp(R[i] * f, 0, 255);
    G[i] = clamp(G[i] * f, 0, 255);
    B[i] = clamp(B[i] * f, 0, 255);
  }
  // recompute luminance after exposure
  for (let i = 0; i < n; i++) lum0[i] = 0.299 * R[i] + 0.587 * G[i] + 0.114 * B[i];

  /* ---- (e) skin map ---- */
  // average colour of the centre half of the face oval
  let ar = 0, ag = 0, ab = 0, an = 0, faceLumSum = 0;
  for (let y = Math.max(0, (face.cy - face.ry * 0.5) | 0); y <= Math.min(sh - 1, (face.cy + face.ry * 0.5) | 0); y++)
    for (let x = Math.max(0, (face.cx - face.rx * 0.5) | 0); x <= Math.min(sw - 1, (face.cx + face.rx * 0.5) | 0); x++) {
      const i = y * sw + x;
      const dx = (x - face.cx) / (face.rx * 0.5), dy = (y - face.cy) / (face.ry * 0.5);
      if (dx * dx + dy * dy < 1 && subject[i]) {
        ar += R[i]; ag += G[i]; ab += B[i]; an++;
      }
    }
  if (an > 0) { ar /= an; ag /= an; ab /= an; }
  // face brightness = mean luminance over the whole face oval
  let flSum = 0, flN = 0;
  for (let y = Math.max(0, (face.cy - face.ry) | 0); y <= Math.min(sh - 1, (face.cy + face.ry) | 0); y++)
    for (let x = Math.max(0, (face.cx - face.rx) | 0); x <= Math.min(sw - 1, (face.cx + face.rx) | 0); x++) {
      const i = y * sw + x;
      const dx = (x - face.cx) / face.rx, dy = (y - face.cy) / face.ry;
      if (dx * dx + dy * dy < 1 && subject[i]) { flSum += lum0[i]; flN++; }
    }
  const faceBright = flN ? flSum / flN / 255 : 0.5;
  const FACE_L = Math.max(0.3, faceBright);
  const skin = new Uint8Array(n);
  for (let i = 0; i < n; i++) {
    if (!subject[i]) continue;
    const dr = R[i] - ar, dg = G[i] - ag, db = B[i] - ab;
    const dist = Math.sqrt(dr * dr + dg * dg + db * db);
    if (dist < 62 && lum0[i] / 255 > 0.6 * faceBright) skin[i] = 1;
  }

  /* ---- (f) bust shape: gentle bottom curve ---- */
  // subject bbox first (defines AW/AH for the curve)
  let bX0 = sw, bX1 = 0, bY0 = sh, bY1 = 0;
  for (let i = 0; i < n; i++) if (subject[i]) {
    const x = i % sw, y = (i / sw) | 0;
    if (x < bX0) bX0 = x; if (x > bX1) bX1 = x;
    if (y < bY0) bY0 = y; if (y > bY1) bY1 = y;
  }
  if (bX1 <= bX0 || bY1 <= bY0) return null;
  const AW0 = bX1 - bX0 + 1, AH0 = bY1 - bY0 + 1;
  const fcxAbs = face.cx;
  const bust = new Uint8Array(n);
  for (let y = bY0; y <= bY1; y++) {
    const yy = y - bY0;
    for (let x = bX0; x <= bX1; x++) {
      const i = y * sw + x;
      if (!subject[i]) continue;
      const dx = (x - fcxAbs) / (AW0 / 2);
      const limit = AH0 * 0.985 - AH0 * 0.06 * dx * dx;
      if (yy < limit) bust[i] = 1;
    }
  }
  // final bbox of the bust (the portrait box)
  let fX0 = sw, fX1 = 0, fY0 = sh, fY1 = 0, fN = 0;
  for (let i = 0; i < n; i++) if (bust[i]) {
    const x = i % sw, y = (i / sw) | 0;
    if (x < fX0) fX0 = x; if (x > fX1) fX1 = x;
    if (y < fY0) fY0 = y; if (y > fY1) fY1 = y;
    fN++;
  }
  if (fN < 50) return null;
  const AW = fX1 - fX0 + 1, AH = fY1 - fY0 + 1;

  // integral image of luminance for the 17x17 local average
  const IW = sw + 1;
  const SAT = new Float64Array((sw + 1) * (sh + 1));
  for (let y = 0; y < sh; y++) {
    let rowsum = 0;
    for (let x = 0; x < sw; x++) {
      rowsum += lum0[y * sw + x];
      SAT[(y + 1) * IW + x + 1] = SAT[y * IW + x + 1] + rowsum;
    }
  }
  const localAvg = (x, y) => {
    const x0 = Math.max(0, x - 8), x1 = Math.min(sw, x + 9);
    const y0 = Math.max(0, y - 8), y1 = Math.min(sh, y + 9);
    const s = SAT[y1 * IW + x1] - SAT[y0 * IW + x1] - SAT[y1 * IW + x0] + SAT[y0 * IW + x0];
    return s / Math.max(1, (x1 - x0) * (y1 - y0));
  };

  let skinN = 0, bustN = 0;
  for (let i = 0; i < n; i++) { if (skin[i]) skinN++; if (bust[i]) bustN++; }
  return {
    sw, sh, AW, AH, ox: fX0, oy: fY0, skinN, bustN,
    R: R.map(v => v / 255), G: G.map(v => v / 255), B: B.map(v => v / 255),
    lum: lum0.map(v => v / 255),
    subject, skin, bust,
    face: { cx: face.cx - fX0, cy: face.cy - fY0, rx: face.rx, ry: face.ry,
            top: face.top - fY0, w: face.w, h: face.h },
    FACE_L, avgSkin: [ar / 255, ag / 255, ab / 255],
    localAvg, softOval, bwPhoto
  };
}
// note: arrays above are plain JS arrays (map) for compactness; indexing is fast enough.

/* ---------------- 4. layout ---------------- */
let L = null;         // layout constants for current W,H,name
let layoutDirty = true;

function computeLayout() {
  const name = state.name;
  const textH = name ? Math.min(H * 0.06, W * 0.1) : 0;
  const gap = name ? H * 0.02 : 0;
  const horizon = H * 0.965;
  const room = horizon - H * (W > H ? 0.14 : 0.11);
  const scale = Math.min(W * 0.9 / P.AW, (room - textH - gap) / P.AH);
  const pW = P.AW * scale, pH = P.AH * scale;
  const blockH = pH + gap + textH;
  const spare = room - blockH;
  let top;
  if (W > H) top = spare - H * 0.04;          // hover just above the skyline
  else top = spare * 0.45;                   // upper middle on phones
  top = Math.max(top, H * 0.025);
  const left = (W - pW) / 2;
  const textTop = top + pH + gap;
  // globe: centre 47% down the portrait+name block
  const gcy = top + blockH * 0.47;
  const gcx = W / 2;
  const gradR = 0.4 * Math.min(pW, blockH);
  // portrait-space -> screen mapping
  const mapX = (u) => left + u * scale;
  const mapY = (v) => top + v * scale;
  L = { textH, gap, horizon, room, scale, pW, pH, blockH, top, left, textTop,
        gcx, gcy, gradR, mapX, mapY };
  // face centre in screen coords (face coords are relative to bust origin already)
  L.faceScrCx = mapX(P.face.cx);
  L.faceScrCy = mapY(P.face.cy);
  L.faceScrRx = P.face.rx * scale;
  L.faceScrRy = P.face.ry * scale;
  return L;
}

/* ---------------- 5. name font (single-stroke drone letters) ---------------- */
// Glyphs are polylines in a 4x6 box, y down. Each entry: array of strokes,
// each stroke an array of [x,y] points.
const FONT = {
  'O': [[[1,0],[3,0],[4,1],[4,5],[3,6],[1,6],[0,5],[0,1],[1,0]]],
  'P': [[[0,6],[0,0],[3,0],[4,1],[4,2],[3,3],[0,3]]],
  'A': [[[0,6],[2,0],[4,6]],[[.7,4],[3.3,4]]],
  'B': [[[0,6],[0,0],[3,0],[4,1],[4,2],[3,3],[0,3]],[[3,3],[4,4],[4,5],[3,6],[0,6]]],
  'C': [[[4,1],[3,0],[1,0],[0,1],[0,5],[1,6],[3,6],[4,5]]],
  'D': [[[0,0],[0,6],[2.5,6],[4,4.5],[4,1.5],[2.5,0],[0,0]]],
  'E': [[[4,0],[0,0],[0,6],[4,6]],[[0,3],[3,3]]],
  'F': [[[4,0],[0,0],[0,6]],[[0,3],[3,3]]],
  'G': [[[4,1],[3,0],[1,0],[0,1],[0,5],[1,6],[3,6],[4,5],[4,3.5],[2.5,3.5]]],
  'H': [[[0,0],[0,6]],[[4,0],[4,6]],[[0,3],[4,3]]],
  'I': [[[1,0],[3,0]],[[2,0],[2,6]],[[1,6],[3,6]]],
  'J': [[[4,0],[4,5],[3,6],[1,6],[0,5]]],
  'K': [[[0,0],[0,6]],[[4,0],[0,3.5]],[[1.3,2.6],[4,6]]],
  'L': [[[0,0],[0,6],[4,6]]],
  'M': [[[0,6],[0,0],[2,3],[4,0],[4,6]]],
  'N': [[[0,6],[0,0],[4,6],[4,0]]],
  'Q': [[[1,0],[3,0],[4,1],[4,5],[3,6],[1,6],[0,5],[0,1],[1,0]],[[2.5,4.5],[4,6]]],
  'R': [[[0,6],[0,0],[3,0],[4,1],[4,2],[3,3],[0,3]],[[2,3],[4,6]]],
  'S': [[[4,1],[3,0],[1,0],[0,1],[0,2],[1,3],[3,3],[4,4],[4,5],[3,6],[1,6],[0,5]]],
  'T': [[[0,0],[4,0]],[[2,0],[2,6]]],
  'U': [[[0,0],[0,5],[1,6],[3,6],[4,5],[4,0]]],
  'V': [[[0,0],[2,6],[4,0]]],
  'W': [[[0,0],[1,6],[2,3],[3,6],[4,0]]],
  'X': [[[0,0],[4,6]],[[4,0],[0,6]]],
  'Y': [[[0,0],[2,3],[4,0]],[[2,3],[2,6]]],
  'Z': [[[0,0],[4,0],[0,6],[4,6]]],
  '0': [[[1,0],[3,0],[4,1],[4,5],[3,6],[1,6],[0,5],[0,1],[1,0]]],
  '1': [[[1,1],[2,0],[2,6]],[[1,6],[3,6]]],
  '2': [[[0,1],[1,0],[3,0],[4,1],[4,2],[0,6],[4,6]]],
  '3': [[[0,1],[1,0],[3,0],[4,1],[4,2],[3,3],[1.5,3]],[[3,3],[4,4],[4,5],[3,6],[1,6],[0,5]]],
  '4': [[[3,6],[3,0],[0,4],[4,4]]],
  '5': [[[4,0],[0,0],[0,3],[3,3],[4,4],[4,5],[3,6],[0,6]]],
  '6': [[[4,.5],[3,0],[1,0],[0,1],[0,5],[1,6],[3,6],[4,5],[4,4],[3,3],[0,3]]],
  '7': [[[0,0],[4,0],[1.5,6]]],
  '8': [[[1,3],[0,2],[0,1],[1,0],[3,0],[4,1],[4,2],[3,3],[1,3],[0,4],[0,5],[1,6],[3,6],[4,5],[4,4],[3,3]]],
  '9': [[[4,3],[1,3],[0,2],[0,1],[1,0],[3,0],[4,1],[4,5],[3,6],[1,6]]],
  '-': [[[1,3],[3,3]]],
  '!': [[[2,0],[2,4.2]],[[2,6],[2,6]]],
  '.': [[[2,6],[2,6]]],
  '♥': [[[2,6],[0,3],[0,1],[1,0],[2,1],[3,0],[4,1],[4,3],[2,6]]]
};

// Sample points along the name's strokes. Returns list of {x,y} in "unit"
// coordinates (1 unit = textH/6 px, letters 4x6, 1.6 units between letters).
function namePoints(name) {
  const chars = name.toUpperCase().slice(0, 24).split('');
  const pts = [];
  let cursor = 0;
  const STEP = 0.78; // drones every 0.78 font units along each stroke
  for (const ch of chars) {
    if (ch === ' ') { cursor += 3; continue; }
    const glyph = FONT[ch];
    if (!glyph) { cursor += 5.6; continue; }
    for (const stroke of glyph) {
      for (let s = 0; s < stroke.length - 1; s++) {
        const [x0, y0] = stroke[s], [x1, y1] = stroke[s + 1];
        const len = Math.hypot(x1 - x0, y1 - y0);
        if (len < 1e-6) { pts.push({ x: cursor + x0, y: y0 }); continue; }
        const dirx = (x1 - x0) / len, diry = (y1 - y0) / len;
        // carry distance so spacing stays even across segments
        let d = (pts._carry || 0);
        while (d < len) {
          pts.push({ x: cursor + x0 + dirx * d, y: y0 + diry * d });
          d += STEP;
        }
        pts._carry = d - len;
      }
      pts._carry = 0; // new stroke restarts spacing
    }
    cursor += 5.6;
    pts._carry = 0;
  }
  delete pts._carry;
  return { pts, unitsWide: cursor - 1.6 };
}

/* ---------------- 6. drone placement ---------------- */
// A drone stores everything needed to place it on screen for any t.
// Photo-space coords u,v are relative to the bust box (0..AW, 0..AH).
let drones = [];
let skinArea = 0;

function patchAvg(ix, iy, rad) { // average processed colour in a (2r+1)^2 patch; image coords
  const x0 = clamp(Math.round(ix - rad), 0, P.sw - 1), x1 = clamp(Math.round(ix + rad), 0, P.sw - 1);
  const y0 = clamp(Math.round(iy - rad), 0, P.sh - 1), y1 = clamp(Math.round(iy + rad), 0, P.sh - 1);
  let r = 0, g = 0, b = 0, l = 0, dk = 0, br = 0, cnt = 0;
  const darkT = P.FACE_L * 0.38, brightT = P.FACE_L * 0.9;
  for (let y = y0; y <= y1; y++) for (let x = x0; x <= x1; x++) {
    const i = y * P.sw + x;
    r += P.R[i]; g += P.G[i]; b += P.B[i]; l += P.lum[i]; cnt++;
    if (P.lum[i] < darkT) dk++;
    if (P.lum[i] > brightT) br++;
  }
  return { r: r / cnt, g: g / cnt, b: b / cnt, l: l / cnt, darkFrac: dk / cnt, brightFrac: br / cnt, n: cnt };
}

// colour grading like an ASCII-art portrait: boost saturation, scale to 255
function gradeColor(r, g, b, isLine) {
  let c = [r * 1.35 + 30 / 255, g * 1.35 + 20 / 255, b * 1.35 + 25 / 255];
  const mean = (c[0] + c[1] + c[2]) / 3;
  c = c.map(v => Math.max(0, (v - mean) * 1.45 + mean));
  const mx = Math.max(c[0], c[1], c[2]);
  if (mx > 0) c = c.map(v => v / mx);
  if (isLine) c = c.map(v => v * 0.62 + 0.3); // lifted toward white so lines read
  return c;
}

function hueSat(r, g, b) {
  const mx = Math.max(r, g, b), mn = Math.min(r, g, b);
  const d = mx - mn;
  const l = (mx + mn) / 2;
  let h = 0;
  if (d > 1e-6) {
    if (mx === r) h = 60 * (((g - b) / d) % 6);
    else if (mx === g) h = 60 * ((b - r) / d + 2);
    else h = 60 * ((r - g) / d + 4);
  }
  if (h < 0) h += 360;
  const s = d / (1 - Math.abs(2 * l - 1) + 1e-6);
  return [h, s];
}

// spatial hash for min-distance checks (coords in photo px)
function makeHash(cell) {
  const m = new Map();
  return {
    key(x, y) { return ((x / cell) | 0) + ',' + ((y / cell) | 0); },
    add(i, x, y) {
      const k = this.key(x, y);
      let a = m.get(k); if (!a) { a = []; m.set(k, a); }
      a.push(i);
    },
    // is any stored point within r of (x,y)? checks the cells the circle can touch
    near(x, y, r) {
      const c = Math.ceil(r / cell);
      const cx = (x / cell) | 0, cy = (y / cell) | 0;
      for (let gy = cy - c; gy <= cy + c; gy++) for (let gx = cx - c; gx <= cx + c; gx++) {
        const a = m.get(gx + ',' + gy);
        if (!a) continue;
        for (const i of a) {
          const dx = drones[i].u - x, dy = drones[i].v - y;
          if (dx * dx + dy * dy < r * r) return true;
        }
      }
      return false;
    }
  };
}

function inFaceOval(u, v, grow) {
  const f = P.face;
  const dx = (u - f.cx) / (f.rx * (grow || 1)), dy = (v - f.cy) / (f.ry * (grow || 1));
  return dx * dx + dy * dy < 1;
}

function buildDrones() {
  drones = [];
  const k = L.scale;                 // photo px -> screen px
  // density tuned up from the original 2400 for a clearer portrait
  const sp = Math.max(5, Math.sqrt(skinArea * k * k /
    (3800 * 0.62 * clamp(L.pW / 900, 0.6, 1))));   // screen px
  const spP = sp / k;                // same spacing in photo px
  const rad = Math.max(1, Math.round(spP * 0.4));  // colour patch radius, photo px

  const hash = makeHash(Math.max(2, spP * 0.7));
  const addDrone = (u, v, type, col, extra) => {
    const d = { u, v, type, col, d: Math.random() * 0.22,
                blink: false, hidden: false, swayW: 0 };
    if (extra) Object.assign(d, extra);
    drones.push(d);
    hash.add(drones.length - 1, u, v);
    return d;
  };

  /* pass 1 - silhouette: even drones along the REAL subject edge */
  // edge px = bust px touching non-subject (the true background edge)
  const edgePts = [];
  let ecx = 0, ecy = 0;
  for (let y = P.oy; y <= P.oy + P.AH - 1; y++) for (let x = P.ox; x <= P.ox + P.AW - 1; x++) {
    const i = y * P.sw + x;
    if (!P.bust[i]) continue;
    const edge =
      (x === 0 || !P.subject[i - 1]) || (x === P.sw - 1 || !P.subject[i + 1]) ||
      (y === 0 || !P.subject[i - P.sw]) || (y === P.sh - 1 || !P.subject[i + P.sw]);
    if (edge) {
      const u = x - P.ox, v = y - P.oy;
      edgePts.push([u, v]); ecx += u; ecy += v;
    }
  }
  ecx /= Math.max(1, edgePts.length); ecy /= Math.max(1, edgePts.length);
  edgePts.sort((a, b) => Math.atan2(a[1] - ecy, a[0] - ecx) - Math.atan2(b[1] - ecy, b[0] - ecx));
  const minEdge = 0.85 * spP;
  let lastE = null;
  for (const [u, v] of edgePts) {
    if (lastE && Math.hypot(u - lastE[0], v - lastE[1]) < minEdge) continue;
    // colour from a point 2.2*rad inside the edge (toward the subject centre)
    const dx = ecx - u, dy = ecy - v, dd = Math.hypot(dx, dy) || 1;
    const su = u + dx / dd * rad * 2.2 + P.ox, sv = v + dy / dd * rad * 2.2 + P.oy;
    const pa = patchAvg(su, sv, rad);
    const col = gradeColor(pa.r, pa.g, pa.b, false);
    addDrone(u, v, 'sil', col);
    lastE = [u, v];
  }

  /* pass 2 - skin fill: clean even hex grid, only on face/skin */
  // bounds: face oval grown a little, unioned with the skin region (neck etc.)
  let sb = { x0: 1e9, x1: -1e9, y0: 1e9, y1: -1e9 };
  for (let y = P.oy; y < P.oy + P.AH; y++) for (let x = P.ox; x < P.ox + P.AW; x++) {
    if (P.skin[y * P.sw + x]) {
      const u = x - P.ox, v = y - P.oy;
      if (u < sb.x0) sb.x0 = u; if (u > sb.x1) sb.x1 = u;
      if (v < sb.y0) sb.y0 = v; if (v > sb.y1) sb.y1 = v;
    }
  }
  const fb = { x0: Math.min(P.face.cx - P.face.rx * 1.5, sb.x0 - spP),
               x1: Math.max(P.face.cx + P.face.rx * 1.5, sb.x1 + spP),
               y0: Math.min(P.face.cy - P.face.ry * 1.5, sb.y0 - spP),
               y1: Math.max(P.face.cy + P.face.ry * 1.5, sb.y1 + spP) };
  const rowStep = spP * 0.866, colStep = spP;
  const minSkin = 0.55 * spP;
  const DBG = window.__dbg = window.__dbg || {};
  DBG.gridTested = 0; DBG.gridOk = 0; DBG.gridGap = 0; DBG.gridNear = 0; DBG.gridNoBust = 0;
  for (let row = 0, ry = fb.y0; ry <= fb.y1; row++, ry += rowStep) {
    const off = (row % 2) ? colStep / 2 : 0;
    for (let rx = fb.x0 + off; rx <= fb.x1; rx += colStep) {
      const u = rx, v = ry;
      if (u < 0 || v < 0 || u >= P.AW || v >= P.AH) continue;
      const gi = ((v + P.oy) | 0) * P.sw + ((u + P.ox) | 0);
      if (!P.bust[gi]) { DBG.gridNoBust++; continue; }
      DBG.gridTested++;
      const onFace = inFaceOval(u, v, 1);
      let ok = onFace;
      if (!ok) {
        // more than half the patch must be skin
        const x0 = Math.max(0, Math.round(u + P.ox - rad)), x1 = Math.min(P.sw - 1, Math.round(u + P.ox + rad));
        const y0 = Math.max(0, Math.round(v + P.oy - rad)), y1 = Math.min(P.sh - 1, Math.round(v + P.oy + rad));
        let sk = 0, cnt = 0;
        for (let y = y0; y <= y1; y++) for (let x = x0; x <= x1; x++) {
          const i = y * P.sw + x; cnt++; if (P.skin[i]) sk++;
        }
        ok = sk / cnt > 0.5;
      }
      if (!ok) continue;
      if (hash.near(u, v, minSkin)) { DBG.gridNear++; continue; }
      DBG.gridOk++;
      const pa = patchAvg(u + P.ox, v + P.oy, rad);
      const col = gradeColor(pa.r, pa.g, pa.b, false);
      // face clarity: gaps for eyes/brows/nostrils/smile
      if (onFace) {
        const gapTest = faceGap(u, v, pa);
        if (gapTest.gap) {
          maybeEyeDrone(u, v, pa, gapTest);
          continue;
        }
        if (gapTest.blink) {
          const d = addDrone(u, v, 'skin', col);
          d.blink = true;
          continue;
        }
      }
      // brightness factor for skin/face drones
      const vfac = Math.min(1, 0.5 + 0.7 * Math.pow(pa.l, 0.9));
      addDrone(u, v, onFace ? 'face' : 'skin', col.map(c => c * vfac));
    }
  }

  /* pass 2c - facial expression detail: a finer grid inside the face oval
     that only lands where the patch is darker than its 17x17 surroundings
     (eyes, brows, nose shadow) or reddish (lips). These render as darker
     dense dots, so expressions read instead of disappearing into gaps. */
  {
    const fStep = spP * 0.55, fRow = fStep * 0.866;
    const minFeat = 0.48 * spP;
    const fx0 = P.face.cx - P.face.rx * 1.25, fx1 = P.face.cx + P.face.rx * 1.25;
    const fy0 = P.face.top - P.face.h * 0.05, fy1 = P.face.top + P.face.h * 1.05;
    let added = 0, cap = 1000;
    for (let row = 0, ry = fy0; ry <= fy1 && added < cap; row++, ry += fRow) {
      const off = (row % 2) ? fStep / 2 : 0;
      for (let rx = fx0 + off; rx <= fx1 && added < cap; rx += fStep) {
        const u = rx, v = ry;
        if (u < 0 || v < 0 || u >= P.AW || v >= P.AH) continue;
        if (!inFaceOval(u, v, 1.15)) continue;
        const gi = ((v + P.oy) | 0) * P.sw + ((u + P.ox) | 0);
        if (!P.bust[gi]) continue;
        if (hash.near(u, v, minFeat)) continue;
        const pa = patchAvg(u + P.ox, v + P.oy, rad);
        const local = P.localAvg(Math.round(u + P.ox), Math.round(v + P.oy)) / 255;
        const [h, s] = hueSat(pa.r, pa.g, pa.b);
        const isLip = (h < 15 || h > 335) && s > 0.25;
        const isShadow = pa.l < local * 0.82 && pa.l < P.FACE_L * 0.92;
        if (!isLip && !isShadow) continue;
        // keep the natural (usually darker) colour - no bright gradeColor boost,
        // otherwise shadows turn into bright dots and the face looks mottled
        const col = [Math.min(1, pa.r * 1.15 + 0.02), Math.min(1, pa.g * 1.15 + 0.02),
                     Math.min(1, pa.b * 1.15 + 0.02)];
        const d = addDrone(u, v, 'feat', col);
        // eye-band feature dots blink too (they fade toward skin colour)
        if (isShadow && v > P.face.top + P.face.h * 0.12 && v < P.face.top + P.face.h * 0.5 &&
            Math.abs(u - P.face.cx) < P.face.rx * 1.3) d.blink = true;
        added++;
      }
    }
  }

  /* pass 3 - hair & clothes as LINES (never filled) */
  // 3x3-blurred luminance, then gradient magnitude
  const sw = P.sw, sh = P.sh;
  const blur = new Float32Array(sw * sh);
  for (let y = 1; y < sh - 1; y++) for (let x = 1; x < sw - 1; x++) {
    const i = y * sw + x;
    blur[i] = (P.lum[i - 1] + P.lum[i + 1] + P.lum[i - sw] + P.lum[i + sw] +
               P.lum[i - sw - 1] + P.lum[i - sw + 1] + P.lum[i + sw - 1] + P.lum[i + sw + 1] + P.lum[i]) / 9;
  }
  // collect candidate gradient magnitudes on non-skin bust px
  const cands = []; // {u,v,mag}
  const mags = [];
  for (let y = P.oy + 1; y < P.oy + P.AH - 1; y++) for (let x = P.ox + 1; x < P.ox + P.AW - 1; x++) {
    const i = y * sw + x;
    if (!P.bust[i] || P.skin[i]) continue;
    const u = x - P.ox, v = y - P.oy;
    if (inFaceOval(u, v, 1)) continue;
    const gx = blur[i + 1] - blur[i - 1], gy = blur[i + sw] - blur[i - sw];
    const mag = Math.sqrt(gx * gx + gy * gy);
    mags.push(mag);
    cands.push({ u, v, mag });
  }
  mags.sort((a, b) => a - b);
  const cut = mags.length ? mags[Math.floor(mags.length * 0.62)] : 0;
  cands.sort((a, b) => b.mag - a.mag);
  const minLine = 0.9 * spP;
  for (const c of cands) {
    if (c.mag < cut) break;
    if (hash.near(c.u, c.v, minLine)) continue;
    const pa = patchAvg(c.u + P.ox, c.v + P.oy, rad);
    const col = gradeColor(pa.r, pa.g, pa.b, true);
    addDrone(c.u, c.v, 'line', col);
  }

  /* face clarity helpers used above (defined as closures) */
  function faceGap(u, v, pa) {
    // lips are exempt: hue <15 or >335 with saturation >0.3
    const [h, s] = hueSat(pa.r, pa.g, pa.b);
    const isLip = (h < 15 || h > 335) && s > 0.3;
    if (isLip) return { gap: false, blink: false };
    const darkFrac = pa.darkFrac;
    const local = P.localAvg(Math.round(u + P.ox), Math.round(v + P.oy)) / 255;
    const dim = pa.l < local * 0.8;
    const veryDark = pa.l < P.FACE_L * 0.6;
    const gap = darkFrac > 0.3 || dim || veryDark;
    // blink candidate: eye band (upper 12-50% of face box), patch has dark AND bright
    const f = P.face;
    const inBand = v > f.top + f.h * 0.12 && v < f.top + f.h * 0.5 &&
                   Math.abs(u - f.cx) < f.rx * 1.3;
    const blink = !gap && inBand && darkFrac > 0.15 && pa.brightFrac > 0.15;
    return { gap, blink };
  }
  function maybeEyeDrone(u, v, pa, gt) {
    // a dark eye spot becomes a hidden drone that only lights up as an eyelid
    const f = P.face;
    const inBand = v > f.top + f.h * 0.12 && v < f.top + f.h * 0.5 &&
                   Math.abs(u - f.cx) < f.rx * 1.3;
    if (!inBand || pa.brightFrac < 0.1) return;
    const col = [P.avgSkin[0], P.avgSkin[1], P.avgSkin[2]];
    addDrone(u, v, 'lid', col, { hidden: true });
  }

  /* name drones: evenly spaced along single-stroke letters */
  if (state.name) {
    const np = namePoints(state.name);
    // fit: 1 unit = textH/6 px, shrink so the word fits 82% of the width
    const totalUnits = np.unitsWide;
    const unitPx = Math.min(L.textH / 6, (W * 0.82) / Math.max(1, totalUnits));
    const textW = totalUnits * unitPx;
    const x0 = (W - textW) / 2;
    const y0 = L.textTop + (L.textH - 6 * unitPx) / 2;
    const stepPx = 0.78 * unitPx;
    const minD2 = (0.7 * stepPx) * (0.7 * stepPx);
    const kept = [];
    for (const p of np.pts) {
      const sx = x0 + p.x * unitPx, sy = y0 + p.y * unitPx;
      let dup = false;
      for (const q of kept) {
        const dx = q.sx - sx, dy = q.sy - sy;
        if (dx * dx + dy * dy < minD2) { dup = true; break; }
      }
      if (!dup) kept.push({ sx, sy });
    }
    for (const q of kept) {
      drones.push({ u: 0, v: 0, type: 'name', col: [1, 0.77, 0.55],
                    d: Math.random() * 0.22, blink: false, hidden: false, swayW: 0,
                    nameX: q.sx, nameY: q.sy });
    }
  }

  // precompute per-drone static extras
  const f = P.face;
  const headTop = f.top - f.h * 0.45;   // approx top of the head (hair above face)
  const headH = Math.max(1, f.h * 1.45);
  for (const d of drones) {
    if (d.type === 'name' || d.type === 'lid') continue;
    const onFace = inFaceOval(d.u, d.v, 1);
    // hair sway weight: non-face, dark drones only
    if (!onFace && (d.type === 'line' || d.type === 'sil')) {
      const gi = (d.v + P.oy) * P.sw + (d.u + P.ox);
      const dark = P.lum[gi] < P.FACE_L * 0.6;
      if (dark) {
        const down = clamp((d.v - headTop) / headH, 0, 1);
        // smoothstep of distance outside the face oval
        const dx = (d.u - f.cx) / f.rx, dy = (d.v - f.cy) / f.ry;
        const eo = Math.sqrt(dx * dx + dy * dy);
        const out = sstep(clamp((eo - 1) * 2.5, 0, 1));
        d.swayW = down * out;
      }
    }
  }

  assignGlobeAndLaunch();
}

// count skin-area pixels (face oval or skin) inside the bust for spacing
function measureSkinArea() {
  let cnt = 0;
  for (let y = P.oy; y < P.oy + P.AH; y++) for (let x = P.ox; x < P.ox + P.AW; x++) {
    const i = y * P.sw + x;
    if (!P.bust[i]) continue;
    const u = x - P.ox, v = y - P.oy;
    if (P.skin[i] || inFaceOval(u, v, 1)) cnt++;
  }
  skinArea = cnt;
}

/* ---- globe points + launch spots ---- */
function assignGlobeAndLaunch() {
  const N = drones.length;
  // Fibonacci sphere, y from top to bottom
  const sph = [];
  const golden = Math.PI * (3 - Math.sqrt(5));
  for (let i = 0; i < N; i++) {
    const y = 1 - 2 * (i + 0.5) / N;          // +1 top .. -1 bottom
    const rr = Math.sqrt(Math.max(0, 1 - y * y));
    const th = golden * i;
    sph.push({ x: Math.cos(th) * rr, y, z: Math.sin(th) * rr });
  }
  // pair sphere points with drones "where it sits in the picture":
  // split both y-sorted lists into bands, sort each band by x, pair them.
  const dOrd = drones.map((d, i) => i).sort((a, b) => targetY(drones[a]) - targetY(drones[b]));
  const sOrd = sph.map((s, i) => i).sort((a, b) => sph[b].y - sph[a].y); // top first
  const B = Math.max(1, Math.round(Math.sqrt(N) / 1.4));
  const per = Math.ceil(N / B);
  for (let b = 0; b < B; b++) {
    const dBand = dOrd.slice(b * per, (b + 1) * per);
    const sBand = sOrd.slice(b * per, (b + 1) * per);
    dBand.sort((a, c) => targetX(drones[a]) - targetX(drones[c]));
    sBand.sort((a, c) => sph[a].x - sph[c].x);
    for (let j = 0; j < Math.min(dBand.length, sBand.length); j++) {
      drones[dBand[j]].sph = sph[sBand[j]];
    }
  }
  // safety: any drone left without a sphere point gets a deterministic one
  for (let i = 0; i < N; i++) if (!drones[i].sph) drones[i].sph = sph[i % N];
  // launch spots: sorted left-to-right by target x, 10 rows behind the skyline
  const lOrd = drones.map((d, i) => i).sort((a, b) => targetX(drones[a]) - targetX(drones[b]));
  const cols = Math.ceil(N / 10);
  lOrd.forEach((di, rank) => {
    const row = Math.floor(rank / cols), col = rank % cols;
    drones[di].launchCol = col; drones[di].launchRow = row; drones[di].launchCols = cols;
  });
}
function targetX(d) { return d.type === 'name' ? d.nameX : L.mapX(d.u); }
function targetY(d) { return d.type === 'name' ? d.nameY : L.mapY(d.v); }

function launchPos(d) {
  return [W * (0.06 + 0.88 * d.launchCol / d.launchCols),
          H * (0.975 + 0.0016 * d.launchRow)];
}

// rotated globe position + brightness for drone d at loop time t
function globePos(d, t, out) {
  const th = TAU * (sstep3((t - 1.5) / 6.5) + sstep3((t - 19.6) / 6.5));
  const s = d.sph;
  const xr = s.x * Math.cos(th) + s.z * Math.sin(th);
  const zr = -s.x * Math.sin(th) + s.z * Math.cos(th);
  const persp = 1 / (1.6 - zr * 0.5);
  const R = L.gradR * 1.25 * persp;
  out.x = L.gcx + xr * R;
  out.y = L.gcy - s.y * R;   // sphere y is up-positive
  out.bright = 0.35 + 0.65 * (zr + 1) / 2;
  return out;
}

/* ---------------- 7. the 27 s show ---------------- */
const LOOP = 27;
let showStart = performance.now() / 1000;
const urlT = parseFloat(new URLSearchParams(location.search).get('t'));
if (!isNaN(urlT)) showStart -= urlT;

function loopT() {
  return ((performance.now() / 1000 - showStart) % LOOP + LOOP) % LOOP;
}

// portrait anchor for drone d at time t (includes breathing, sway, blink)
const _pv = { x: 0, y: 0 };
function portraitPos(d, t) {
  if (d.type === 'name') { _pv.x = d.nameX; _pv.y = d.nameY; return _pv; }
  let x = L.mapX(d.u), y = L.mapY(d.v);
  // alive only while holding: fade offsets in/out around the hold window
  const holdW = sstep3((t - 8.3) / 0.6) * (1 - sstep3((t - 18.7) / 0.6));
  if (holdW > 0 && d.swayW > 0) {
    // hair sway
    const w = d.swayW;
    const side = d.u >= P.face.cx ? 1 : -1;
    const yy = d.v;
    const dx = w * (3.4 * Math.sin(1.1 * t - yy * 0.011) + Math.sin(2.3 * t + yy * 0.03)) +
               w * side * 1.1 * Math.sin(0.55 * t - yy * 0.0055);
    const dy = w * 0.6 * Math.sin(1.1 * t - yy * 0.011 + 1.3);
    x += dx * holdW; y += dy * holdW;
  }
  // breathing: scale about bottom-centre of the face + slight lift
  const br = 1 + 0.007 * Math.sin(TAU * t / 4.8);
  const pivX = L.faceScrCx, pivY = L.mapY(P.face.top + P.face.h) ; // bottom of face box
  const lx = (x - pivX) * (br - 1), ly = (y - pivY) * (br - 1);
  const lift = -P.AH * 0.003 * L.scale;
  x += lx * holdW; y += ly * holdW + lift * holdW;
  _pv.x = x; _pv.y = y;
  return _pv;
}

// blink schedule: loop times T mod 15.5 in the given set, 0.26 s each
const BLINKS = [1.2, 5.1, 5.45, 9.6, 13.4];
function blinkU(tAbs) {
  const m = ((tAbs % 15.5) + 15.5) % 15.5;
  for (const b of BLINKS) {
    const u = (m - b) / 0.26;
    if (u >= 0 && u <= 1) return u;
  }
  return -1;
}

// phase weight helpers: each drone has stagger d in [0,0.22]
function phaseQ(t, t0, t1, d) {
  return sstep3(clamp(((t - t0) / (t1 - t0) - d) / (1 - d), 0, 1));
}

// compute screen pos + brightness + alpha for drone d at loop time t.
// forceEyesOpen is used by Save (renders t=14 with eyes open).
const _gpos = { x: 0, y: 0, bright: 1 };
function droneState(d, t, forceEyesOpen, out) {
  const lp = launchPos(d);
  let x, y, bright, alpha = 1, portW = 0;
  // globe position is only needed outside the launch-lights and hold phases;
  // computing it lazily saves thousands of trig calls per frame
  const needGlobe = (t >= 1.2 && t < 8.3) || (t >= 19.3 && t < 26.2);
  if (needGlobe) globePos(d, t, _gpos);
  const _g = _gpos;

  if (t < 1.2) {
    // lights on at the launch spots
    x = lp[0]; y = lp[1];
    bright = 0.55;
    alpha = 0.5 * sstep(clamp((t - d.d * 2.5) / 0.5, 0, 1));
  } else if (t < 4) {
    // lift off into the globe
    const q = phaseQ(t, 1.2, 4, d.d);
    x = lerp(lp[0], _g.x, q); y = lerp(lp[1], _g.y, q);
    bright = lerp(0.55, _g.bright, q);
  } else if (t < 4.8) {
    // the globe turns
    x = _g.x; y = _g.y; bright = _g.bright;
  } else if (t < 8.3) {
    // globe -> portrait
    const q = phaseQ(t, 4.8, 8.3, d.d);
    const pp = portraitPos(d, t);
    x = lerp(_g.x, pp.x, q); y = lerp(_g.y, pp.y, q);
    bright = lerp(_g.bright, 1, q);
    portW = q;
  } else if (t < 19.3) {
    // hold the portrait
    const pp = portraitPos(d, t);
    x = pp.x; y = pp.y; bright = 1; portW = 1;
  } else if (t < 22.8) {
    // portrait -> globe
    const q = phaseQ(t, 19.3, 22.8, d.d);
    const pp = portraitPos(d, t);
    x = lerp(pp.x, _g.x, q); y = lerp(pp.y, _g.y, q);
    bright = lerp(1, _g.bright, q);
    portW = 1 - q;
  } else if (t < 26.2) {
    // globe -> launch spots
    const q = phaseQ(t, 22.8, 26.2, d.d);
    x = lerp(_g.x, lp[0], q); y = lerp(_g.y, lp[1], q);
    bright = lerp(_g.bright, 0.55, q);
  } else {
    // landed, lights fade out over 26-27 s
    x = lp[0]; y = lp[1]; bright = 0.55;
    alpha = 1 - sstep(clamp((t - 26) / 1, 0, 1));
  }

  // subtle bottom fade inside the portrait
  if (portW > 0 && d.type !== 'name') {
    const fade = sstep((P.AH * 0.985 - d.v) / (P.AH * 0.2));
    alpha *= lerp(1, fade, portW);
  }

  // blinking (only matters while the portrait is shown)
  let blinkB = 0;
  out.mixSkin = 0;
  if (!forceEyesOpen && portW > 0.5 && (d.blink || d.hidden)) {
    const bu = blinkU(absTime);
    if (bu >= 0) blinkB = Math.pow(Math.sin(Math.PI * bu), 0.7);
  }
  if (d.hidden) {
    alpha *= blinkB * 0.95;      // eyelid drones are invisible otherwise
  } else if (d.blink && blinkB > 0) {
    // fade toward the average skin colour
    out.mixSkin = blinkB;
  }
  out.x = x; out.y = y; out.bright = bright; out.alpha = alpha;
  out.blinkB = blinkB;
  return out;
}
const _dout = { x: 0, y: 0, bright: 1, alpha: 1, blinkB: 0, mixSkin: 0 };

/* ---------------- 8. fireworks ---------------- */
const rockets = [], bursts = [];
let fwTimer = 0;
const rand = Math.random;

function portraitBoxPad() {
  if (!L) return { x0: 1e9, y0: 1e9, x1: -1e9, y1: -1e9 }; // no portrait -> exclude nothing
  const pad = Math.min(W, H) * 0.1;
  return { x0: L.left - pad, y0: L.top - pad, x1: L.left + L.pW + pad, y1: L.top + L.pH + pad };
}

function launchRocket() {
  const horizon = L ? L.horizon : H * 0.965;
  const box = portraitBoxPad();
  let tx = 0, ty = 0, ok = false;
  for (let tries = 0; tries < 30 && !ok; tries++) {
    tx = W * (0.04 + rand() * 0.92);
    ty = L ? L.horizon * (0.08 + rand() * 0.72) : H * 0.965 * (0.08 + rand() * 0.72);
    ok = !(tx > box.x0 && tx < box.x1 && ty > box.y0 && ty < box.y1);
  }
  rockets.push({
    x: W * (0.04 + rand() * 0.92), y: L ? L.horizon : H * 0.965,
    tx, ty, t: 0, dur: 0.9 + rand() * 0.6
  });
  audio.launch(rockets[rockets.length - 1]);
}

const PALETTE = [[0, 30], [45, 55], [120, 160], [190, 210], [280, 320], [330, 350]];

function makeBurst(x, y) {
  const n = 110 + Math.floor(rand() * 81);
  const speed = Math.min(W, H) * (0.2 + rand() * 0.12);
  const kindRoll = rand();
  const isRing = kindRoll < 0.30, isWillow = !isRing && kindRoll < 0.48;
  const hue = PALETTE[Math.floor(rand() * PALETTE.length)];
  const hDeg = hue[0] + rand() * (hue[1] - hue[0]);
  const sparks = [];
  for (let i = 0; i < n; i++) {
    let ang, sp;
    if (isRing) {
      ang = (i / n) * TAU; sp = speed;
    } else {
      ang = rand() * TAU; sp = speed * (0.55 + rand() * 0.45);
    }
    const life = isWillow ? 2.6 + rand() : 1.3 + rand() * 0.9;
    const drag = isWillow ? 1.6 : 1.1;
    let col;
    if (isWillow) col = '255,200,120';
    else col = hslStr(hDeg, 100, 64);
    sparks.push({ x, y, vx: Math.cos(ang) * sp, vy: Math.sin(ang) * sp,
                  life: 0, max: life, drag, col, crackle: isWillow || rand() < 0.35 });
  }
  bursts.push({ x, y, sparks, age: 0, flash: 0.6 });
  audio.burst(x, isWillow);
}

function hslStr(h, s, l) {
  h = ((h % 360) + 360) % 360 / 360;
  const q = l < 0.5 ? l * (1 + s) : l + s - l * s, p = 2 * l - q;
  const f = (t) => {
    t = ((t % 1) + 1) % 1;
    if (t < 1 / 6) return p + (q - p) * 6 * t;
    if (t < 1 / 2) return q;
    if (t < 2 / 3) return p + (q - p) * (2 / 3 - t) * 6;
    return p;
  };
  return `${Math.round(f(h + 1 / 3) * 255)},${Math.round(f(h) * 255)},${Math.round(f(h - 1 / 3) * 255)}`;
}

function updateFireworks(dt, t) {
  // spawn rockets: gentle rate always, fast during the portrait hold (t 6-20)
  fwTimer -= dt;
  if (fwTimer <= 0) {
    const fast = t >= 6 && t <= 20;
    fwTimer = fast ? 0.3 + rand() * 0.5 : 0.9 + rand() * 1.3;
    launchRocket();
    if (fast && rand() < 0.35) launchRocket(); // sometimes two
  }
  const g = H * 0.09;
  for (let i = rockets.length - 1; i >= 0; i--) {
    const r = rockets[i];
    r.t += dt;
    const u = Math.min(1, r.t / r.dur);
    // ease-out flight from the skyline to the target spot
    const e = easeOut(u);
    r.px = lerp(r.x, r.tx, e);
    r.py = lerp(r.y, r.ty, e);
    if (u >= 1) {
      makeBurst(r.tx, r.ty);
      rockets.splice(i, 1);
    }
  }
  for (let i = bursts.length - 1; i >= 0; i--) {
    const b = bursts[i];
    b.age += dt; if (b.flash > 0) b.flash -= dt;
    let alive = false;
    for (const s of b.sparks) {
      s.life += dt;
      if (s.life >= s.max) continue;
      alive = true;
      s.vy += g * dt;
      const damp = Math.exp(-s.drag * dt);
      s.vx *= damp; s.vy *= damp;
      s.x += s.vx * dt; s.y += s.vy * dt;
    }
    if (!alive && b.flash <= 0) bursts.splice(i, 1);
  }
}

function drawFireworks(c) {
  c.save();
  c.globalCompositeOperation = 'lighter';
  // rocket streaks
  for (const r of rockets) {
    if (r.px === undefined) continue;
    c.strokeStyle = 'rgba(255,220,180,0.8)';
    c.lineWidth = 1.8;
    c.beginPath();
    c.moveTo(r.px - (r.tx - r.x) * 0.02, r.py - (r.ty - r.y) * 0.02 - 6);
    c.lineTo(r.px, r.py);
    c.stroke();
  }
  const minWH = Math.min(W, H);
  for (const b of bursts) {
    // soft radial flash
    if (b.flash > 0) {
      const a = 0.22 * (b.flash / 0.6);
      const rad = 0.32 * minWH;
      const gr = c.createRadialGradient(b.x, b.y, 0, b.x, b.y, rad);
      gr.addColorStop(0, `rgba(255,240,210,${a})`);
      gr.addColorStop(1, 'rgba(255,240,210,0)');
      c.fillStyle = gr;
      c.beginPath(); c.arc(b.x, b.y, rad, 0, TAU); c.fill();
    }
    for (const s of b.sparks) {
      if (s.life >= s.max) continue;
      const lf = s.life / s.max;
      let alpha = Math.pow(1 - lf, 1.5);
      if (lf > 0.6) alpha *= 0.6 + 0.4 * Math.sin(40 * s.life); // crackle
      c.strokeStyle = `rgba(${s.col},${alpha.toFixed(3)})`;
      c.lineWidth = 1.8;
      c.beginPath();
      c.moveTo(s.x - s.vx * 0.07, s.y - s.vy * 0.07);
      c.lineTo(s.x, s.y);
      c.stroke();
    }
  }
  c.restore();
}

/* ---------------- 9. skyline (pre-rendered once per resize) ---------------- */
function buildSkyline() {
  skylineCV = makeCanvas(W * DPR, H * DPR);
  const c = skylineCV.getContext('2d');
  c.scale(DPR, DPR);
  const base = H * 0.965;
  const cityH = H - base;
  // faint city glow behind the buildings
  const glow = c.createLinearGradient(0, H * 0.8, 0, base);
  glow.addColorStop(0, 'rgba(70,35,90,0)');
  glow.addColorStop(1, 'rgba(90,45,80,0.45)');
  c.fillStyle = glow;
  c.fillRect(0, H * 0.8, W, cityH + 2);
  const clampF = clamp(W / 1100, 0.45, 1);
  const rnd = mulberry(12345);
  let x = 0;
  while (x < W) {
    const bw = (18 + rnd() * 55) * clampF;
    const bh = H * (0.03 + rnd() * rnd() * (W > H ? 0.10 : 0.07));
    const by = base - bh;
    c.fillStyle = '#030306';
    c.fillRect(x, by, bw, bh + cityH + 2);
    // antenna on 12% of buildings
    if (rnd() < 0.12) {
      c.fillRect(x + bw / 2 - 1, by - H * 0.025, 2, H * 0.025);
    }
    // windows on a 6x7 px grid, 6% lit
    for (let wy = by + 4; wy < base - 3; wy += 7) {
      for (let wx = x + 3; wx < x + bw - 3; wx += 6) {
        if (rnd() < 0.06) {
          const warm = 120 + rnd() * 120;
          c.fillStyle = `rgba(255,${warm | 0},${(warm * 0.7) | 0},${0.25 + rnd() * 0.35})`;
          c.fillRect(wx, wy, 2, 2);
        }
      }
    }
    x += bw;
  }
  // solid black below the base line
  c.fillStyle = '#000';
  c.fillRect(0, base, W, cityH + 2);
}

/* ---------------- 10. sound (all synthesized, no files) ---------------- */
const audio = {
  ctx: null, master: null, noiseBuf: null, enabled: false,

  ensure() {
    if (this.ctx) return true;
    try {
      const AC = window.AudioContext || window.webkitAudioContext;
      this.ctx = new AC();
      this.master = this.ctx.createGain();
      this.master.gain.value = 0.7;
      const comp = this.ctx.createDynamicsCompressor();
      comp.threshold.value = -16; comp.ratio.value = 6;
      this.master.connect(comp); comp.connect(this.ctx.destination);
      // 2 s of white noise, reused by every noise sound
      const len = this.ctx.sampleRate * 2;
      this.noiseBuf = this.ctx.createBuffer(1, len, this.ctx.sampleRate);
      const d = this.noiseBuf.getChannelData(0);
      for (let i = 0; i < len; i++) d[i] = Math.random() * 2 - 1;
      return true;
    } catch (e) { return false; }
  },
  setEnabled(on) {
    this.enabled = on;
    try { localStorage.setItem('droneSound', on ? '1' : '0'); } catch (e) {}
    if (on && this.ensure() && this.ctx.state === 'suspended') this.ctx.resume();
    updateSoundIcon();
  },
  pan(x) { // -1 .. 1 from screen x
    if (this.ctx.createStereoPanner) {
      const p = this.ctx.createStereoPanner();
      p.pan.value = clamp((x / W) * 2 - 1, -1, 1);
      return p;
    }
    return null;
  },
  noiseSrc() {
    const s = this.ctx.createBufferSource();
    s.buffer = this.noiseBuf; s.loop = true;
    return s;
  },
  env(g, t0, a, peak, dec) {
    g.gain.setValueAtTime(0.0001, t0);
    g.gain.linearRampToValueAtTime(peak, t0 + a);
    g.gain.exponentialRampToValueAtTime(0.0001, t0 + a + dec);
  },
  launch(r) {
    if (!this.enabled || !this.ctx) return;
    const t0 = this.ctx.currentTime + 0.02;
    const pan = this.pan(r.tx);
    const out = pan || this.master;
    if (pan) pan.connect(this.master);
    // sine whistle sliding up over the flight
    const o = this.ctx.createOscillator(), g = this.ctx.createGain();
    const f0 = 700 + rand() * 300, f1 = 1800 + rand() * 900;
    o.type = 'sine';
    o.frequency.setValueAtTime(f0, t0);
    o.frequency.exponentialRampToValueAtTime(f1, t0 + r.dur);
    this.env(g, t0, 0.08, 0.035, r.dur);
    o.connect(g); g.connect(out); o.start(t0); o.stop(t0 + r.dur + 0.1);
    // band-passed noise hiss
    const ns = this.noiseSrc(), bp = this.ctx.createBiquadFilter(), ng = this.ctx.createGain();
    bp.type = 'bandpass'; bp.Q.value = 1.2;
    bp.frequency.setValueAtTime(2500, t0);
    bp.frequency.exponentialRampToValueAtTime(5000, t0 + r.dur);
    this.env(ng, t0, 0.05, 0.05, r.dur);
    ns.connect(bp); bp.connect(ng); ng.connect(out);
    ns.start(t0); ns.stop(t0 + r.dur + 0.1);
    if (pan) setTimeout(() => pan.disconnect(), (r.dur + 0.3) * 1000);
  },
  burst(x, willow) {
    if (!this.enabled || !this.ctx) return;
    const dist = clamp(Math.abs(x - W / 2) / (W / 2), 0, 1);
    const delay = 0.04 + dist * 0.18;      // farther = later
    const quiet = 1 - dist * 0.5;
    const t0 = this.ctx.currentTime + delay;
    const pan = this.pan(x);
    const out = pan || this.master;
    if (pan) pan.connect(this.master);
    // sine thump 95 -> 38 Hz
    const o = this.ctx.createOscillator(), og = this.ctx.createGain();
    o.type = 'sine';
    o.frequency.setValueAtTime(95, t0);
    o.frequency.exponentialRampToValueAtTime(38, t0 + 0.45);
    this.env(og, t0, 0.005, 0.5 * quiet, 0.45);
    o.connect(og); og.connect(out); o.start(t0); o.stop(t0 + 0.6);
    // low-passed noise rumble
    const ns = this.noiseSrc(), lp = this.ctx.createBiquadFilter(), ng = this.ctx.createGain();
    lp.type = 'lowpass';
    lp.frequency.setValueAtTime(1200, t0);
    lp.frequency.exponentialRampToValueAtTime(160, t0 + 1.4);
    this.env(ng, t0, 0.01, 0.4 * quiet, 1.4);
    ns.connect(lp); lp.connect(ng); ng.connect(out);
    ns.start(t0); ns.stop(t0 + 1.6);
    // short bright crack
    const ns2 = this.noiseSrc(), hp = this.ctx.createBiquadFilter(), hg = this.ctx.createGain();
    hp.type = 'highpass'; hp.frequency.value = 2500;
    this.env(hg, t0, 0.002, 0.35 * quiet, 0.12);
    ns2.connect(hp); hp.connect(hg); hg.connect(out);
    ns2.start(t0); ns2.stop(t0 + 0.2);
    // crackle pops for willows (and some others)
    if (willow || rand() < 0.35) {
      const pops = 26 + Math.floor(rand() * 31);
      const spread = 1.1, startAt = willow ? 1.4 : 0.8;
      for (let i = 0; i < pops; i++) {
        const pt = t0 + startAt + rand() * spread;
        const ps = this.noiseSrc(), php = this.ctx.createBiquadFilter(), pg = this.ctx.createGain();
        php.type = 'highpass'; php.frequency.value = 3500 + rand() * 3000;
        const dur = 0.012 + rand() * 0.02;
        this.env(pg, pt, 0.001, (0.05 + rand() * 0.08) * quiet, dur);
        ps.connect(php); php.connect(pg); pg.connect(out);
        ps.start(pt); ps.stop(pt + dur + 0.02);
      }
    }
    if (pan) setTimeout(() => pan.disconnect(), 4 * 1000);
  }
};
function updateSoundIcon() {
  document.getElementById('ico-snd-on').hidden = !audio.enabled;
  document.getElementById('ico-snd-off').hidden = audio.enabled;
}

/* ---------------- 11. UI ---------------- */
const state = {
  name: new URLSearchParams(location.search).get('name')
        || (function () { try { return localStorage.getItem('droneName') || ''; } catch (e) { return ''; } })()
        || 'MAHEEN'
};
const welcome = document.getElementById('welcome');
const controls = document.getElementById('controls');
let hideTimer = null;

function pokeControls() {
  controls.classList.remove('hidden');
  clearTimeout(hideTimer);
  hideTimer = setTimeout(() => controls.classList.add('hidden'), 2800);
}
window.addEventListener('mousemove', pokeControls);
window.addEventListener('mousedown', pokeControls);
window.addEventListener('touchstart', pokeControls, { passive: true });
pokeControls();

function setName(n) {
  state.name = (n || '').slice(0, 24);
  try { localStorage.setItem('droneName', state.name); } catch (e) {}
  rebuild();
}

function choosePhotoFile(file) {
  if (!file || !file.type.startsWith('image/')) return;
  const rd = new FileReader();
  rd.onload = () => {
    const img = new Image();
    img.onload = () => { photoImg = img; rebuild(); };
    img.onerror = () => { welcome.hidden = false; };
    img.src = rd.result;
  };
  rd.readAsDataURL(file);
}

const fileInput = document.createElement('input');
fileInput.type = 'file'; fileInput.accept = 'image/*'; fileInput.hidden = true;
document.body.appendChild(fileInput);
fileInput.addEventListener('change', () => { choosePhotoFile(fileInput.files[0]); fileInput.value = ''; });

window.addEventListener('dragover', (e) => e.preventDefault());
window.addEventListener('drop', (e) => {
  e.preventDefault();
  if (e.dataTransfer.files.length) choosePhotoFile(e.dataTransfer.files[0]);
});

// control bar buttons
const $ = (id) => document.getElementById(id);
$('btn-photo').addEventListener('click', () => fileInput.click());
$('btn-name').addEventListener('click', () => {
  const n = prompt('Name to write in drones (empty = none):', state.name || '');
  if (n !== null) setName(n);
});
$('btn-replay').addEventListener('click', () => { showStart = performance.now() / 1000; rockets.length = 0; bursts.length = 0; });
$('btn-save').addEventListener('click', saveFrame);
$('btn-sound').addEventListener('click', () => {
  audio.ensure();
  audio.setEnabled(!audio.enabled);
});
// any click also unlocks/resumes audio if sound was remembered as on
window.addEventListener('pointerdown', () => {
  if (audio.enabled && audio.ctx && audio.ctx.state === 'suspended') audio.ctx.resume();
}, { passive: true });

// keyboard shortcuts
window.addEventListener('keydown', (e) => {
  if (e.target && (e.target.tagName === 'INPUT' || e.target.tagName === 'TEXTAREA')) return;
  const k = e.key.toLowerCase();
  if (k === 'u') fileInput.click();
  else if (k === 'n') $('btn-name').click();
  else if (k === 'r') $('btn-replay').click();
  else if (k === 's') saveFrame();
  else if (k === 'm') $('btn-sound').click();
});

// click the sky -> jump straight to the reveal
canvas.addEventListener('click', () => { showStart = performance.now() / 1000 - 4.8; });

// welcome screen wiring
$('welcome-photo').addEventListener('click', () => fileInput.click());
$('welcome-name').addEventListener('change', (e) => setName(e.target.value));
$('welcome-name').addEventListener('keydown', (e) => { if (e.key === 'Enter') setName(e.target.value); });

// surface any failure on the welcome screen so problems are visible, not silent
const diagEl = $('diag');
function diag(msg) { if (diagEl) diagEl.textContent = msg; }
window.addEventListener('error', (e) => diag('error: ' + (e.message || e.type)));
setTimeout(() => {
  if (!photoImg) diag(typeof PHOTO_SRC === 'undefined' ? 'photo.js missing or PHOTO_SRC empty' : 'photo still loading...');
}, 4000);

/* ---- photo loading ---- */
function loadInitialPhoto() {
  const qp = new URLSearchParams(location.search).get('photo');
  const src = qp || (typeof PHOTO_SRC !== 'undefined' ? PHOTO_SRC : null);
  if (!src) { diag('no photo found - photo.js empty?'); welcome.hidden = false; return; }
  const img = new Image();
  img.onload = () => { photoImg = img; rebuild(); };
  img.onerror = () => { diag('embedded photo failed to load'); welcome.hidden = false; };
  img.src = src;
}

/* ---- rebuild everything photo-dependent ---- */
function rebuild() {
  if (!photoImg) { P = null; drones = []; welcome.hidden = false; return; }
  welcome.hidden = true;
  try {
    P = analyzePhoto(photoImg, 0);
  } catch (e) {
    console.error('photo analysis failed', e);
    P = null;
    diag('analysis failed: ' + e.message);
  }
  if (!P) { drones = []; welcome.hidden = false; return; }
  measureSkinArea();
  computeLayout();
  buildDrones();
  layoutDirty = false;
}

/* ---- save: render one clean held-portrait frame offscreen ---- */
function saveFrame() {
  if (!P || !drones.length) return;
  const off = makeCanvas(W, H);
  const c = off.getContext('2d');
  c.scale(DPR, DPR);
  // sky
  c.fillStyle = skyGrad; c.fillRect(0, 0, W, H);
  // a ring of 6 fresh silent bursts around the portrait, advanced ~0.55 s
  const box = portraitBoxPad();
  const cx = L.left + L.pW / 2, cy = L.top + L.pH / 2;
  const rad = Math.max(L.pW, L.pH) * 0.75 + Math.min(W, H) * 0.1;
  const saveBursts = [];
  for (let i = 0; i < 6; i++) {
    const a = (i / 6) * TAU + 0.4;
    let bx = cx + Math.cos(a) * rad, by = cy + Math.sin(a) * rad * 0.7;
    // keep them out of the portrait box
    bx = clamp(bx, box.x0 + 20, box.x1 - 20);
    by = clamp(by, L.horizon * 0.1, L.horizon * 0.75);
    const b = makeBurstData(bx, by);
    // advance ~0.55 s so the bursts are open
    for (let s = 0; s < 11; s++) updateBurstOnly(b, 0.05);
    saveBursts.push(b);
  }
  drawFireworksList(c, saveBursts);
  // portrait at t = 14 s, eyes open
  drawDrones(c, 14, true);
  // skyline on top
  c.drawImage(skylineCV, 0, 0, W, H);
  // download
  off.toBlob((blob) => {
    if (!blob) return;
    const a = document.createElement('a');
    const nm = (state.name || 'drone-show').replace(/[^\w\- ]+/g, '');
    a.href = URL.createObjectURL(blob);
    a.download = `${nm}-drone-show.png`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 5000);
  }, 'image/png');
}

// burst creation without sound (for the save frame)
function makeBurstData(x, y) {
  const n = 140, speed = Math.min(W, H) * 0.26;
  const sparks = [];
  for (let i = 0; i < n; i++) {
    const ang = rand() * TAU, sp = speed * (0.6 + rand() * 0.4);
    const willow = rand() < 0.4;
    const hue = PALETTE[Math.floor(rand() * PALETTE.length)];
    const hDeg = hue[0] + rand() * (hue[1] - hue[0]);
    sparks.push({ x, y, vx: Math.cos(ang) * sp, vy: Math.sin(ang) * sp,
                  life: 0, max: willow ? 3 : 1.7, drag: willow ? 1.6 : 1.1,
                  col: willow ? '255,200,120' : hslStr(hDeg, 100, 64), crackle: true });
  }
  return { x, y, sparks, age: 0, flash: 0 };
}
function updateBurstOnly(b, dt) {
  const g = H * 0.09;
  for (const s of b.sparks) {
    s.life += dt;
    if (s.life >= s.max) continue;
    s.vy += g * dt;
    const damp = Math.exp(-s.drag * dt);
    s.vx *= damp; s.vy *= damp;
    s.x += s.vx * dt; s.y += s.vy * dt;
  }
}
function drawFireworksList(c, list) {
  c.save();
  c.globalCompositeOperation = 'lighter';
  for (const b of list) {
    for (const s of b.sparks) {
      if (s.life >= s.max) continue;
      const lf = s.life / s.max;
      let alpha = Math.pow(1 - lf, 1.5);
      if (lf > 0.6) alpha *= 0.6 + 0.4 * Math.sin(40 * s.life);
      c.strokeStyle = `rgba(${s.col},${alpha.toFixed(3)})`;
      c.lineWidth = 1.8;
      c.beginPath();
      c.moveTo(s.x - s.vx * 0.07, s.y - s.vy * 0.07);
      c.lineTo(s.x, s.y);
      c.stroke();
    }
  }
  c.restore();
}

/* ---- drawing ---- */
function drawDrones(c, t, forceEyesOpen) {
  for (const d of drones) {
    droneState(d, t, forceEyesOpen, _dout);
    if (_dout.alpha <= 0.01) continue;
    // dot radius scales with spacing (recomputed cheaply from layout)
    const sp = droneSpacingCache;
    const rad = Math.max(1.5, sp * 0.35) * (d.type === 'feat' ? 0.85 : 1);
    let col = d.col;
    if (_dout.mixSkin > 0) {
      // blink: fade toward average skin colour
      const b = _dout.mixSkin;
      const sk = P.avgSkin;
      col = [lerp(col[0], sk[0], b), lerp(col[1], sk[1], b), lerp(col[2], sk[2], b)];
    }
    const br = _dout.bright;
    const cr = clamp(col[0] * br, 0, 1) * 255;
    const cg = clamp(col[1] * br, 0, 1) * 255;
    const cb = clamp(col[2] * br, 0, 1) * 255;
    c.globalAlpha = _dout.alpha;
    c.fillStyle = `rgb(${cr | 0},${cg | 0},${cb | 0})`;
    c.beginPath(); c.arc(_dout.x, _dout.y, rad, 0, TAU); c.fill();
    if (d.type !== 'feat') {
      // centre circle: colour mixed 70% toward white (skipped for feature
      // dots - a white core inside a dark dot reads as a light spot)
      const wr = cr + (255 - cr) * 0.7, wg = cg + (255 - cg) * 0.7, wb = cb + (255 - cb) * 0.7;
      c.fillStyle = `rgb(${wr | 0},${wg | 0},${wb | 0})`;
      c.beginPath(); c.arc(_dout.x, _dout.y, rad * 0.55, 0, TAU); c.fill();
    }
  }
  c.globalAlpha = 1;
}

let droneSpacingCache = 8;
let absTime = 0;

/* ---- main loop ---- */
let lastNow = performance.now() / 1000;
function frame() {
  const now = performance.now() / 1000;
  const dt = Math.min(0.1, now - lastNow);
  lastNow = now;
  absTime += dt;
  const t = loopT();

  if (layoutDirty && P) {
    computeLayout();
    buildDrones();   // drone spacing/name positions depend on W,H
    layoutDirty = false;
  }

  // sky (repainted every frame, no trails)
  ctx.fillStyle = skyGrad;
  ctx.fillRect(0, 0, W, H);

  updateFireworks(dt, t);
  drawFireworks(ctx);

  if (P && drones.length) {
    // refresh spacing cache (cheap: recompute the same formula)
    droneSpacingCache = Math.max(5, Math.sqrt(skinArea * L.scale * L.scale /
      (3800 * 0.62 * clamp(L.pW / 900, 0.6, 1))));
    drawDrones(ctx, t, false);
  }

  // skyline on top of everything
  ctx.drawImage(skylineCV, 0, 0, W, H);

  requestAnimationFrame(frame);
}

/* ---- boot ---- */
resize();
loadInitialPhoto();
requestAnimationFrame(frame);

// tiny debug handle (used for verification; harmless in production)
window.DroneShow = {
  setTime(t) { showStart = performance.now() / 1000 - t; },
  get time() { return loopT(); },
  rebuild,
  getP: () => P,
  getL: () => L,
  stats() {
    if (!P) return { photo: false };
    const types = {};
    for (const d of drones) types[d.type] = (types[d.type] || 0) + 1;
    return { photo: true, sw: P.sw, sh: P.sh, AW: P.AW, AH: P.AH,
             face: P.face, FACE_L: P.FACE_L, drones: drones.length,
             skinN: P.skinN, bustN: P.bustN, skinArea,
             types, W, H, name: state.name };
  },
  // average brightness of a screen rect, for verifying the portrait visually
  probe(x0, y0, x1, y1) { // CSS-pixel rect -> mean brightness 0..255
    const dpr = canvas.width / W;
    const c = document.createElement('canvas');
    c.width = canvas.width; c.height = canvas.height;
    const g = c.getContext('2d');
    g.drawImage(canvas, 0, 0);
    const d = g.getImageData(0, 0, c.width, c.height).data;
    let s = 0, n = 0;
    for (let y = Math.max(0, (y0 * dpr) | 0); y < Math.min(c.height, (y1 * dpr) | 0); y++)
      for (let x = Math.max(0, (x0 * dpr) | 0); x < Math.min(c.width, (x1 * dpr) | 0); x++) {
        const i = (y * c.width + x) * 4;
        s += d[i] + d[i + 1] + d[i + 2]; n++;
      }
    return n ? s / n / 3 : 0;
  }
};

})();
