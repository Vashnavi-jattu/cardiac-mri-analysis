import * as ort from "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort.webgpu.min.mjs";
import { readNifti } from "./nifti.js";
import { predictProba } from "./forest.js";
import {
  bodySurfaceArea, cardiacIndices, diagnosisFeatures, interpretLvef, segmentVolume,
} from "./pipeline.js";

const $ = (id) => document.getElementById(id);
const COLORS = [null, [230, 75, 53], [77, 187, 213], [0, 160, 135]];
const GROUPS = {
  NOR: "Normal", DCM: "Dilated cardiomyopathy", HCM: "Hypertrophic cardiomyopathy",
  MINF: "Previous myocardial infarction", RV: "Abnormal right ventricle",
};
const MAGMA = [[0, 0, 4], [81, 18, 124], [183, 55, 121], [252, 137, 97], [252, 253, 191]];

let session = null;
let backend = "";
let forest = null;
let state = null; // { ED: {volume, seg}, ES: {...} }
let phase = "ED";

function status(text, error = false) {
  $("status").textContent = text;
  $("status").classList.toggle("error", error);
}
function progress(f) { $("progress").firstElementChild.style.width = `${Math.round(f * 100)}%`; }

async function fetchWithProgress(url, onProgress) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`Could not load ${url} (${res.status})`);
  const total = Number(res.headers.get("content-length")) || 0;
  if (!res.body || !total) return new Uint8Array(await res.arrayBuffer());
  const reader = res.body.getReader();
  const out = new Uint8Array(total);
  let got = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    out.set(value, got);
    got += value.length;
    onProgress(got / total);
  }
  return out;
}

async function loadModel() {
  status("Downloading the network (32 MB, once)…");
  const bytes = await fetchWithProgress("model/model.onnx", progress);
  const forced = new URLSearchParams(location.search).get("ep"); // ?ep=wasm forces the fallback (testing)
  for (const ep of forced ? [forced] : ["webgpu", "wasm"]) {
    try {
      session = await ort.InferenceSession.create(bytes, { executionProviders: [ep] });
      backend = ep === "webgpu" ? "WebGPU" : "WebAssembly";
      break;
    } catch (e) {
      console.warn(`${ep} unavailable`, e);
    }
  }
  if (!session) throw new Error("This browser cannot run the model.");
  forest = await (await fetch("model/forest.json")).json();
  progress(0);
  status(`Model ready (${backend}). Load an end-diastole and end-systole frame.`);
  $("run").disabled = false;
  $("run").textContent = "Analyse";
}

// ------------------------------------------------------------------ rendering

function sliceImage(volume, z) {
  const [H, W] = volume.shape;
  const out = new Float32Array(H * W);
  for (let h = 0; h < H; h++) for (let w = 0; w < W; w++) out[h * W + w] = volume.data[z * H * W + h + w * H];
  return out;
}

function draw() {
  if (!state) return;
  const { volume, seg } = state[phase];
  const [H, W, Z] = seg.shape;
  const z = Math.min(Number($("slice").value), Z - 1);
  $("slice-label").textContent = `${z + 1} / ${Z}`;
  const img = sliceImage(volume, z);
  const sorted = Float32Array.from(img).sort();
  const lo = sorted[Math.floor(0.01 * (sorted.length - 1))];
  const hi = sorted[Math.floor(0.99 * (sorted.length - 1))];
  for (const id of ["seg", "unc"]) { $(id).width = W; $(id).height = H; }
  const segCtx = $("seg").getContext("2d");
  const uncCtx = $("unc").getContext("2d");
  const segPx = segCtx.createImageData(W, H);
  const uncPx = uncCtx.createImageData(W, H);
  const base = z * H * W;
  for (let p = 0; p < H * W; p++) {
    const g = Math.min(Math.max((img[p] - lo) / (hi - lo + 1e-6), 0), 1) * 255;
    const lab = seg.labels[base + p];
    const c = COLORS[lab];
    const a = 0.45;
    segPx.data.set(c ? [(1 - a) * g + a * c[0], (1 - a) * g + a * c[1], (1 - a) * g + a * c[2], 255] : [g, g, g, 255], p * 4);
    const u = Math.min(seg.uncertainty[base + p] / 0.6, 1) * (MAGMA.length - 1);
    const i = Math.min(Math.floor(u), MAGMA.length - 2);
    const t = u - i;
    uncPx.data.set([0, 1, 2].map((k) => MAGMA[i][k] * (1 - t) + MAGMA[i + 1][k] * t).concat(255), p * 4);
  }
  segCtx.putImageData(segPx, 0, 0);
  uncCtx.putImageData(uncPx, 0, 0);
}

function showMetrics(idx) {
  const rows = [
    ["LV ejection fraction", `${idx.LV_EF.toFixed(1)} %`, interpretLvef(idx.LV_EF)],
    ["LV end-diastolic volume", `${idx.LV_EDV.toFixed(0)} ml`, idx.LV_EDV_i ? `${idx.LV_EDV_i.toFixed(0)} ml/m²` : ""],
    ["LV end-systolic volume", `${idx.LV_ESV.toFixed(0)} ml`, idx.LV_ESV_i ? `${idx.LV_ESV_i.toFixed(0)} ml/m²` : ""],
    ["LV stroke volume", `${idx.LV_SV.toFixed(0)} ml`, ""],
    ["RV ejection fraction", `${idx.RV_EF.toFixed(1)} %`, ""],
    ["RV end-diastolic volume", `${idx.RV_EDV.toFixed(0)} ml`, idx.RV_EDV_i ? `${idx.RV_EDV_i.toFixed(0)} ml/m²` : ""],
    ["Myocardial mass", `${idx.MYO_mass.toFixed(0)} g`, idx.MYO_mass_i ? `${idx.MYO_mass_i.toFixed(0)} g/m²` : ""],
  ];
  $("metrics").innerHTML = "<tbody>" + rows.map(([a, b, c]) =>
    `<tr><td>${a}</td><td class="value">${b}</td><td class="note">${c}</td></tr>`).join("") + "</tbody>";
}

function showDiagnosis(proba, hasBsa) {
  const items = Object.entries(proba).sort((a, b) => b[1] - a[1]);
  $("diagnosis").innerHTML = items.map(([k, p], i) => `
    <div class="bar${i === 0 ? " top" : ""}">
      <div class="label"><span>${GROUPS[k] || k}</span><span>${(100 * p).toFixed(0)} %</span></div>
      <div class="track"><div class="fill" style="width:${100 * p}%"></div></div>
    </div>`).join("") +
    (hasBsa ? "" : '<p class="hint">Add height and weight for a more reliable diagnosis.</p>');
}

async function showModelResults() {
  try {
    const r = await (await fetch("model/results.json")).json();
    const d = r.deployed;
    const fmt = (x, n = 3) => (x == null ? "–" : x.toFixed(n));
    const rows = (r.compared.length ? r.compared : [d]).map((m) => `
      <tr class="${m.model === d.model ? "deployed" : ""}">
        <td>${m.model}${m.model === d.model ? " (this demo)" : ""}</td>
        <td>${fmt(m.dice.LV)}</td><td>${fmt(m.dice.MYO)}</td><td>${fmt(m.dice.RV)}</td>
        <td>${fmt(m.clinical.LV_EF.mae, 2)}</td><td>${fmt(m.clinical.MYO_mass.mae, 1)}</td>
        <td>${Math.round(100 * m.diagnosis_accuracy)} %</td>
      </tr>`).join("");
    $("model-results").innerHTML = `
      <p>Measured on ${d.patients} patients held out from training. Dice measures overlap with the expert outline
      (1 = perfect). Errors are mean absolute differences from the expert-derived value.</p>
      <div class="compare"><table>
        <thead><tr><th>Model</th><th>Dice LV</th><th>Dice MYO</th><th>Dice RV</th>
          <th>LV EF error (pts)</th><th>Myocardial mass error (g)</th><th>Diagnosis correct</th></tr></thead>
        <tbody>${rows}</tbody></table></div>`;
  } catch (e) {
    console.warn(e);
  }
}

// ------------------------------------------------------------------ analysis

async function analyse(edBuffer, esBuffer) {
  const t0 = performance.now();
  $("run").disabled = true;
  try {
    status("Reading scans…");
    const volumes = { ED: await readNifti(edBuffer), ES: await readNifti(esBuffer) };
    const tta = $("tta").checked;
    const segs = {};
    for (const [i, ph] of ["ED", "ES"].entries()) {
      status(`Segmenting ${ph === "ED" ? "end-diastole" : "end-systole"} (${volumes[ph].shape[2]} slices)…`);
      segs[ph] = await segmentVolume(ort, session, volumes[ph], {
        tta, onProgress: (f) => progress((i + f) / 2),
      });
    }
    const bsa = bodySurfaceArea(Number($("height").value), Number($("weight").value));
    const indices = cardiacIndices(segs.ED, segs.ES, bsa);
    const features = diagnosisFeatures(segs.ED, segs.ES, bsa);
    const proba = predictProba(forest, features);

    state = { ED: { volume: volumes.ED, seg: segs.ED }, ES: { volume: volumes.ES, seg: segs.ES } };
    const Z = segs[phase].shape[2];
    $("slice").max = Z - 1;
    $("slice").value = Math.floor(Z / 2);
    $("slice").disabled = false;
    draw();
    showMetrics(indices);
    showDiagnosis(proba, Boolean(bsa));
    const seconds = (performance.now() - t0) / 1000;
    status(`Done in ${seconds.toFixed(1)} s on ${backend}.`);
    window.__cardiac = { indices, features, proba, backend, seconds, tta };
  } catch (e) {
    console.error(e);
    status(e.message || String(e), true);
  } finally {
    progress(0);
    $("run").disabled = false;
  }
}

$("run").addEventListener("click", async () => {
  const ed = $("ed-file").files[0];
  const es = $("es-file").files[0];
  if (!ed || !es) return status("Choose both an end-diastole and an end-systole file.", true);
  await analyse(await ed.arrayBuffer(), await es.arrayBuffer());
});
$("slice").addEventListener("input", draw);
document.querySelectorAll(".phase").forEach((b) => b.addEventListener("click", () => {
  phase = b.dataset.phase;
  document.querySelectorAll(".phase").forEach((x) => x.classList.toggle("active", x === b));
  draw();
}));

// ?ed=<url>&es=<url>[&height=&weight=&tta=0] analyses files by URL (used for testing).
async function fromQuery() {
  const q = new URLSearchParams(location.search);
  if (!q.get("ed") || !q.get("es")) return;
  if (q.get("height")) $("height").value = q.get("height");
  if (q.get("weight")) $("weight").value = q.get("weight");
  if (q.get("tta") === "0") $("tta").checked = false;
  const [ed, es] = await Promise.all([q.get("ed"), q.get("es")].map(async (u) => (await fetch(u)).arrayBuffer()));
  await analyse(ed, es);
}

showModelResults();
loadModel().then(fromQuery).catch((e) => { console.error(e); status(e.message, true); });
