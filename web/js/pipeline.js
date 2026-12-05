// Browser port of the Python pipeline (src/cardiac_mri/data.py, inference.py, function.py,
// diagnosis.py). Each function names its Python counterpart; numerical behaviour matches it
// (percentile interpolation, PyTorch bilinear resampling with align_corners=False, banker's rounding).

export const CROP = 192;
export const TARGET_SPACING = 1.25;
const NUM_CLASSES = 4;
export const LABELS = { RV: 1, MYO: 2, LV: 3 };
const MYOCARDIAL_DENSITY = 1.05;

// Python's round(): halves go to the even neighbour.
function pyRound(x) {
  const f = Math.floor(x);
  const d = x - f;
  if (d > 0.5) return f + 1;
  if (d < 0.5) return f;
  return f % 2 === 0 ? f : f + 1;
}

function percentile(sorted, q) {
  // numpy's default "linear" method
  const pos = ((sorted.length - 1) * q) / 100;
  const lo = Math.floor(pos);
  const hi = Math.min(lo + 1, sorted.length - 1);
  return sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo);
}

// data.normalize_volume: clip to the 1st-99th percentiles, then z-score.
export function normalizeVolume(data) {
  const sorted = Float32Array.from(data).sort();
  const lo = percentile(sorted, 1);
  const hi = percentile(sorted, 99);
  const out = new Float32Array(data.length);
  let sum = 0;
  for (let i = 0; i < data.length; i++) {
    const v = Math.min(Math.max(data[i], lo), hi);
    out[i] = v;
    sum += v;
  }
  const mean = sum / data.length;
  let sq = 0;
  for (let i = 0; i < out.length; i++) sq += (out[i] - mean) ** 2;
  const std = Math.sqrt(sq / out.length);
  for (let i = 0; i < out.length; i++) out[i] = (out[i] - mean) / (std + 1e-6);
  return out;
}

// torch.nn.functional.interpolate(mode="bilinear", align_corners=False) weights for one axis.
function linearWeights(inSize, outSize) {
  const scale = inSize / outSize;
  const i0 = new Int32Array(outSize);
  const i1 = new Int32Array(outSize);
  const w1 = new Float32Array(outSize);
  for (let d = 0; d < outSize; d++) {
    const src = Math.max(scale * (d + 0.5) - 0.5, 0);
    const a = Math.floor(src);
    i0[d] = a;
    i1[d] = a < inSize - 1 ? a + 1 : a;
    w1[d] = src - a;
  }
  return { i0, i1, w1 };
}

function resize2d(src, inH, inW, outH, outW) {
  const ry = linearWeights(inH, outH);
  const rx = linearWeights(inW, outW);
  const out = new Float32Array(outH * outW);
  for (let y = 0; y < outH; y++) {
    const a = ry.i0[y] * inW;
    const b = ry.i1[y] * inW;
    const wy = ry.w1[y];
    for (let x = 0; x < outW; x++) {
      const c = rx.i0[x];
      const d = rx.i1[x];
      const wx = rx.w1[x];
      const top = src[a + c] * (1 - wx) + src[a + d] * wx;
      const bottom = src[b + c] * (1 - wx) + src[b + d] * wx;
      out[y * outW + x] = top * (1 - wy) + bottom * wy;
    }
  }
  return out;
}

function geometry(shape, spacing) {
  const [H, W] = shape;
  const nh = Math.max(1, pyRound((H * spacing[0]) / TARGET_SPACING));
  const nw = Math.max(1, pyRound((W * spacing[1]) / TARGET_SPACING));
  // _center_crop_or_pad: pad (half before), then centre-crop
  const padTop = Math.floor(Math.max(CROP - nh, 0) / 2);
  const padLeft = Math.floor(Math.max(CROP - nw, 0) / 2);
  const cropTop = Math.floor((Math.max(nh, CROP) - CROP) / 2);
  const cropLeft = Math.floor((Math.max(nw, CROP) - CROP) / 2);
  return { H, W, nh, nw, offY: cropTop - padTop, offX: cropLeft - padLeft };
}

// Slice z of a [H, W, Z] Fortran-ordered volume as a row-major [H, W] image.
function sliceOf(vol, H, W, z) {
  const out = new Float32Array(H * W);
  const base = z * H * W;
  for (let h = 0; h < H; h++) for (let w = 0; w < W; w++) out[h * W + w] = vol[base + h + w * H];
  return out;
}

// data.to_network_space for one slice: resample to 1.25 mm, then centre crop / pad to 192.
function toNetworkSlice(norm, g, z) {
  const res = resize2d(sliceOf(norm, g.H, g.W, z), g.H, g.W, g.nh, g.nw);
  const out = new Float32Array(CROP * CROP);
  for (let r = 0; r < CROP; r++) {
    const y = r + g.offY;
    if (y < 0 || y >= g.nh) continue;
    for (let c = 0; c < CROP; c++) {
      const x = c + g.offX;
      if (x >= 0 && x < g.nw) out[r * CROP + c] = res[y * g.nw + x];
    }
  }
  return out;
}

// data.from_network_space for one slice: probabilities [4, 192, 192] -> [4, H, W] at native resolution.
function fromNetworkSlice(probs, g) {
  const out = [];
  for (let k = 0; k < NUM_CLASSES; k++) {
    const canvas = new Float32Array(g.nh * g.nw);
    for (let y = 0; y < g.nh; y++) {
      const r = y - g.offY;
      for (let x = 0; x < g.nw; x++) {
        const c = x - g.offX;
        const inside = r >= 0 && r < CROP && c >= 0 && c < CROP;
        canvas[y * g.nw + x] = inside ? probs[k * CROP * CROP + r * CROP + c] : k === 0 ? 1 : 0;
      }
    }
    out.push(resize2d(canvas, g.nh, g.nw, g.H, g.W));
  }
  return out;
}

function flip(img, axis) {
  // img: [CROP, CROP] row-major; axis "w" flips columns, "h" flips rows
  const out = new Float32Array(img.length);
  for (let r = 0; r < CROP; r++)
    for (let c = 0; c < CROP; c++) {
      const src = axis === "w" ? r * CROP + (CROP - 1 - c) : (CROP - 1 - r) * CROP + c;
      out[r * CROP + c] = img[src];
    }
  return out;
}

function softmaxInto(logits, offset, acc, variant) {
  // logits [4, CROP, CROP] at offset; adds softmax (un-flipped by `variant`) into acc [4, CROP, CROP]
  const P = CROP * CROP;
  for (let r = 0; r < CROP; r++)
    for (let c = 0; c < CROP; c++) {
      const p = r * CROP + c;
      let m = -Infinity;
      for (let k = 0; k < NUM_CLASSES; k++) m = Math.max(m, logits[offset + k * P + p]);
      let s = 0;
      const e = [];
      for (let k = 0; k < NUM_CLASSES; k++) {
        e.push(Math.exp(logits[offset + k * P + p] - m));
        s += e[k];
      }
      const dst = variant === "w" ? r * CROP + (CROP - 1 - c) : variant === "h" ? (CROP - 1 - r) * CROP + c : p;
      for (let k = 0; k < NUM_CLASSES; k++) acc[k * P + dst] += e[k] / s;
    }
}

// inference.segment_volume: slice-wise segmentation with optional flip test-time augmentation.
export async function segmentVolume(ort, session, volume, { tta = true, batch = 4, onProgress } = {}) {
  const [H, W, Z] = volume.shape;
  const g = geometry(volume.shape, volume.spacing);
  const norm = normalizeVolume(volume.data);
  const labels = new Uint8Array(Z * H * W); // [Z, H, W]
  const uncertainty = new Float32Array(Z * H * W);
  const variants = tta ? ["none", "w", "h"] : ["none"];
  const P = CROP * CROP;

  for (let z0 = 0; z0 < Z; z0 += batch) {
    const zs = [];
    for (let z = z0; z < Math.min(z0 + batch, Z); z++) zs.push(z);
    const input = new Float32Array(zs.length * variants.length * P);
    zs.forEach((z, i) => {
      const img = toNetworkSlice(norm, g, z);
      variants.forEach((v, j) => input.set(v === "none" ? img : flip(img, v), (i * variants.length + j) * P));
    });
    const feeds = { image: new ort.Tensor("float32", input, [zs.length * variants.length, 1, CROP, CROP]) };
    const logits = (await session.run(feeds)).logits.data;

    zs.forEach((z, i) => {
      const acc = new Float32Array(NUM_CLASSES * P);
      variants.forEach((v, j) => softmaxInto(logits, (i * variants.length + j) * NUM_CLASSES * P, acc, v));
      for (let q = 0; q < acc.length; q++) acc[q] /= variants.length;
      const native = fromNetworkSlice(acc, g);
      const base = z * H * W;
      for (let p = 0; p < H * W; p++) {
        let best = 0;
        let ent = 0;
        for (let k = 0; k < NUM_CLASSES; k++) {
          const pk = Math.min(Math.max(native[k][p], 1e-8), 1);
          ent -= pk * Math.log(pk);
          if (native[k][p] > native[best][p]) best = k;
        }
        labels[base + p] = best;
        uncertainty[base + p] = ent / Math.log(NUM_CLASSES);
      }
    });
    onProgress?.(Math.min(z0 + batch, Z) / Z);
  }
  return { labels, uncertainty, shape: [H, W, Z], spacing: volume.spacing };
}

function volumeMl(seg, label) {
  let n = 0;
  for (let i = 0; i < seg.labels.length; i++) if (seg.labels[i] === label) n++;
  const [a, b, c] = seg.spacing;
  return (n * a * b * c) / 1000;
}

// function.cardiac_indices
export function cardiacIndices(ed, es, bsa) {
  const out = {};
  for (const name of ["LV", "RV"]) {
    const edv = volumeMl(ed, LABELS[name]);
    const esv = volumeMl(es, LABELS[name]);
    out[`${name}_EDV`] = edv;
    out[`${name}_ESV`] = esv;
    out[`${name}_SV`] = edv - esv;
    out[`${name}_EF`] = edv > 0 ? (100 * (edv - esv)) / edv : NaN;
  }
  out.MYO_mass = volumeMl(ed, LABELS.MYO) * MYOCARDIAL_DENSITY;
  out.MYO_ES_volume = volumeMl(es, LABELS.MYO);
  if (bsa) for (const k of ["LV_EDV", "LV_ESV", "RV_EDV", "RV_ESV", "MYO_mass"]) out[`${k}_i`] = out[k] / bsa;
  return out;
}

// diagnosis.features_from_masks
export function diagnosisFeatures(ed, es, bsa) {
  const idx = cardiacIndices(ed, es, bsa || 1.0);
  idx.RV_LV_EDV_ratio = idx.RV_EDV / Math.max(idx.LV_EDV, 1e-6);
  idx.MYO_LV_ratio = idx.MYO_mass / Math.max(idx.LV_EDV, 1e-6);
  idx.MYO_ES_ED_ratio = idx.MYO_ES_volume / Math.max(idx.MYO_mass / 1.05, 1e-6);
  return idx;
}

// function.interpret_lvef
export function interpretLvef(ef) {
  if (Number.isNaN(ef)) return "unknown";
  if (ef < 40) return "reduced (<40%)";
  if (ef < 50) return "mildly reduced (40-49%)";
  if (ef <= 75) return "normal (50-75%)";
  return "hyperdynamic (>75%)";
}

export function bodySurfaceArea(heightCm, weightKg) {
  return heightCm > 0 && weightKg > 0 ? Math.sqrt((heightCm * weightKg) / 3600) : null; // Mosteller
}
