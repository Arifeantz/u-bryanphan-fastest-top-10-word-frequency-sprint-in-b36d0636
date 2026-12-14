// Fastest Top-10 Word Frequency Sprint in Node.
//
// Reads the only file in MAKEFUN_INPUT_DIR (fallback /input), counts the
// lowercase a-z words separated by whitespace, and writes the ten most
// frequent words to MAKEFUN_OUTPUT_DIR (fallback /output) under the same
// basename with a .out extension: "<word> <count>" per line, count
// descending, ties in ascending lexicographic (byte) order.
//
// Design (chosen by benchmarking against split+Map, slice+Map, packed-key
// Map and hash-only table variants on the practice example plus synthetic
// corpora shaped like the hidden tests; this was fastest overall):
//
// One scan over the raw bytes. Words of up to 4 letters go to a direct
// counting array indexed by their base-26 value (475,254 slots). Longer
// words go to a custom open-addressing hash table (linear probing, strong
// avalanche finalizer on a rolling polynomial hash). A word of 5..11
// letters is stored as one exact packed number: its letters as base-27
// digits (a=1..z=26) in the most significant places, so numeric order of
// the packed value is exactly lexicographic order, prefix first, and
// equality of the packed value is equality of the word. Words over 11
// letters store their offset and length and are compared byte for byte
// against the input buffer, so hash collisions can never merge two words.
// No word string is allocated while counting. The best ten are then picked
// by partial selection over the distinct words only, never a full sort.
const { readFileSync, readdirSync, writeFileSync } = require('node:fs');

const inDir = process.env.MAKEFUN_INPUT_DIR || '/input';
const outDir = process.env.MAKEFUN_OUTPUT_DIR || '/output';
const name = readdirSync(inDir)[0];
const buf = readFileSync(inDir + '/' + name);
const n = buf.length;

// POW27[i] = 27^i; exact in a double up to 27^11 < 2^53.
const POW27 = [1, 27, 729, 19683, 531441, 14348907, 387420489, 10460353203,
  282429536481, 7625597484987, 205891132094649, 5559060566555523];

// Direct counts for words of 1..4 letters (skipped on tiny inputs, where
// zeroing the array would cost more than it saves).
const direct = n >= 65536 ? new Int32Array(475254) : null;
const directTouched = [];

// Open-addressing table for words of 5+ letters (or every word when the
// direct array is skipped). keys[slot] is the packed value (> 0) for a
// word of at most 11 letters, -1 for a longer word, 0 for an empty slot.
let cap = 4096;
while (cap < n / 10 && cap < 131072) cap <<= 1;
let mask = cap - 1;
let keys = new Float64Array(cap);
let cnts = new Int32Array(cap);
let offs = new Int32Array(cap);
let lens = new Int32Array(cap);
let hashes = new Int32Array(cap);
let touched = [];

function growTable() {
  const oldKeys = keys, oldCnts = cnts, oldOffs = offs, oldLens = lens, oldHashes = hashes;
  cap <<= 1;
  mask = cap - 1;
  keys = new Float64Array(cap);
  cnts = new Int32Array(cap);
  offs = new Int32Array(cap);
  lens = new Int32Array(cap);
  hashes = new Int32Array(cap);
  const moved = [];
  for (const t of touched) {
    let x = oldHashes[t];
    x ^= x >>> 16;
    x = Math.imul(x, 0x21f0aaad);
    x ^= x >>> 15;
    let slot = x & mask;
    while (keys[slot] !== 0) slot = (slot + 1) & mask;
    keys[slot] = oldKeys[t];
    cnts[slot] = oldCnts[t];
    offs[slot] = oldOffs[t];
    lens[slot] = oldLens[t];
    hashes[slot] = oldHashes[t];
    moved.push(slot);
  }
  touched = moved;
}

let start = -1; // offset of the current word, -1 between words
let len = 0;    // letters in the current word
let packed = 1; // base-27 prefix value of the first 11 letters
let hash = 0;   // rolling polynomial hash of the whole word
for (let i = 0; i <= n; i++) {
  const c = i < n ? buf[i] : 32;
  if (c >= 97 && c <= 122) {
    if (start < 0) { start = i; len = 0; packed = 1; hash = 0; }
    if (len < 11) packed = packed * 27 + (c - 96);
    hash = (Math.imul(hash, 131) + c) | 0;
    len++;
    continue;
  }
  if (start < 0) continue;
  if (direct !== null && len <= 4) {
    let v = buf[start] - 97;
    let idx = v;
    if (len >= 2) { v = v * 26 + (buf[start + 1] - 97); idx = 26 + v; }
    if (len >= 3) { v = v * 26 + (buf[start + 2] - 97); idx = 702 + v; }
    if (len === 4) { v = v * 26 + (buf[start + 3] - 97); idx = 18278 + v; }
    if (direct[idx] === 0) directTouched.push(idx);
    direct[idx]++;
  } else {
    if (touched.length * 4 >= cap * 3) growTable();
    // Packed value with the letters in the most significant base-27
    // places: (packed - 27^len) is the letters as a base-27 number, and
    // shifting it up to 11 places makes numeric order lexicographic.
    const key = len <= 11 ? (packed - POW27[len]) * POW27[11 - len] : -1;
    let x = hash;
    x ^= x >>> 16;
    x = Math.imul(x, 0x21f0aaad);
    x ^= x >>> 15;
    let slot = x & mask;
    for (;;) {
      const k = keys[slot];
      if (k === 0) {
        keys[slot] = key;
        cnts[slot] = 1;
        offs[slot] = start;
        lens[slot] = len;
        hashes[slot] = hash;
        touched.push(slot);
        break;
      }
      if (k === key) {
        if (key > 0) { cnts[slot]++; break; }
        if (lens[slot] === len) {
          let same = true;
          const o = offs[slot];
          for (let j = 0; j < len; j++) {
            if (buf[o + j] !== buf[start + j]) { same = false; break; }
          }
          if (same) { cnts[slot]++; break; }
        }
      }
      slot = (slot + 1) & mask;
    }
  }
  start = -1;
}

// Collect the distinct words into parallel candidate arrays.
const total = touched.length + directTouched.length;
const candKey = new Float64Array(total);
const candCnt = new Int32Array(total);
const candOff = new Int32Array(total);
const candLen = new Int32Array(total);
let p = 0;
for (const t of touched) {
  candKey[p] = keys[t];
  candCnt[p] = cnts[t];
  candOff[p] = offs[t];
  candLen[p] = lens[t];
  p++;
}
for (const idx of directTouched) {
  // Rebuild the word's letters and its packed value from the direct index.
  let letters;
  if (idx < 26) letters = [97 + idx];
  else if (idx < 702) { const v = idx - 26; letters = [97 + ((v / 26) | 0), 97 + (v % 26)]; }
  else if (idx < 18278) { const v = idx - 702; letters = [97 + ((v / 676) | 0), 97 + (((v / 26) | 0) % 26), 97 + (v % 26)]; }
  else { const v = idx - 18278; letters = [97 + ((v / 17576) | 0), 97 + (((v / 676) | 0) % 26), 97 + (((v / 26) | 0) % 26), 97 + (v % 26)]; }
  let key = 0;
  for (let i = 0; i < letters.length; i++) key += (letters[i] - 96) * POW27[10 - i];
  candKey[p] = key;
  candCnt[p] = direct[idx];
  candOff[p] = -1; // word is recoverable from the packed value alone
  candLen[p] = letters.length;
  p++;
}

function wordOf(i) {
  if (candKey[i] > 0) {
    let rest = candKey[i];
    let word = '';
    for (let place = 10; place >= 0; place--) {
      const d = Math.floor(rest / POW27[place]);
      if (d === 0) break;
      word += String.fromCharCode(96 + d);
      rest -= d * POW27[place];
    }
    return word;
  }
  return buf.toString('latin1', candOff[i], candOff[i] + candLen[i]);
}

// Lexicographic comparison of two candidates: negative when a comes first.
function compareWords(a, b) {
  const ka = candKey[a];
  const kb = candKey[b];
  if (ka > 0 && kb > 0) return ka < kb ? -1 : 1;
  if (candOff[a] < 0 || candOff[b] < 0) {
    const wa = wordOf(a);
    const wb = wordOf(b);
    return wa < wb ? -1 : 1;
  }
  let i = candOff[a];
  let j = candOff[b];
  const endA = i + candLen[a];
  const endB = j + candLen[b];
  while (i < endA && j < endB) {
    if (buf[i] !== buf[j]) return buf[i] < buf[j] ? -1 : 1;
    i++;
    j++;
  }
  return candLen[a] < candLen[b] ? -1 : 1;
}

// Partial selection: keep the best ten seen so far, worst of them last.
const best = [];
for (let i = 0; i < total; i++) {
  const count = candCnt[i];
  if (best.length === 10) {
    const worst = best[9];
    if (count < candCnt[worst]) continue;
    if (count === candCnt[worst] && compareWords(i, worst) > 0) continue;
    best.pop();
  }
  let j = best.length;
  while (j > 0) {
    const prev = best[j - 1];
    if (candCnt[prev] > count) break;
    if (candCnt[prev] === count && compareWords(prev, i) < 0) break;
    j--;
  }
  best.splice(j, 0, i);
}

let out = '';
for (const i of best) out += wordOf(i) + ' ' + candCnt[i] + '\n';
writeFileSync(outDir + '/' + name.replace(/\.[^.]*$/, '') + '.out', out);
