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
  document.querySelectorAll(".screen").forEach((el) => el.classList.add("has-image"));
  segCtx.putImageData(segPx, 0, 0);
  uncCtx.putImageData(uncPx, 0, 0);
}

function efClass(ef) {
  if (Number.isNaN(ef)) return "";
  if (ef < 40) return "bad";
  if (ef < 50 || ef > 75) return "warn";
  return "good";
}

function showMetrics(idx) {
  const ef = idx.LV_EF;
  $("ef-card").classList.remove("empty-state");
  $("ef-value").textContent = Number.isNaN(ef) ? "–" : `${ef.toFixed(1)} %`;
  $("ef-pill").textContent = interpretLvef(ef);
  $("ef-pill").className = `pill ${efClass(ef)}`;
  $("ef-marker").style.left = `${Math.min(Math.max(ef, 0), 100)}%`;
  const per = (k, unit) => (idx[`${k}_i`] ? `${idx[`${k}_i`].toFixed(0)} ${unit}/m² indexed` : "");
  const cards = [
    ["LV end-diastolic volume", idx.LV_EDV.toFixed(0), "ml", per("LV_EDV", "ml")],
    ["LV end-systolic volume", idx.LV_ESV.toFixed(0), "ml", per("LV_ESV", "ml")],
    ["LV stroke volume", idx.LV_SV.toFixed(0), "ml", "blood ejected per beat"],
    ["Myocardial mass", idx.MYO_mass.toFixed(0), "g", per("MYO_mass", "g")],
    ["RV ejection fraction", idx.RV_EF.toFixed(1), "%", ""],
    ["RV end-diastolic volume", idx.RV_EDV.toFixed(0), "ml", per("RV_EDV", "ml")],
  ];
  $("metrics").innerHTML = cards.map(([k, v, u, sub]) =>
    `<div class="metric"><div class="k">${k}</div><div class="v">${v} <small>${u}</small></div><div class="s">${sub}</div></div>`,
  ).join("");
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
    const stats = document.querySelectorAll("#stats .num");
    stats[0].textContent = fmt(d.dice.LV);
    stats[1].textContent = `${fmt(d.clinical.LV_EF.mae, 1)} pts`;
    stats[2].textContent = `${Math.round(d.diagnosis_accuracy * d.patients)}/${d.patients}`;
    const rows = (r.compared.length ? r.compared : [d]).map((m) => `
      <tr class="${m.model === d.model ? "deployed" : ""}">
        <td>${m.model}${m.model === d.model ? '<span class="badge">THIS DEMO</span>' : ""}</td>
        <td>${(m.parameters / 1e6).toFixed(1)} M</td>
        <td>${fmt(m.dice.LV)}</td><td>${fmt(m.dice.MYO)}</td><td>${fmt(m.dice.RV)}</td>
        <td>${fmt(m.clinical.LV_EF.mae, 2)}</td><td>${fmt(m.clinical.MYO_mass.mae, 1)}</td>
        <td>${Math.round(m.diagnosis_accuracy * m.patients)}/${m.patients}</td>
      </tr>`).join("");
    $("model-results").innerHTML = `
      <p class="muted">Evaluated on ${d.patients} patients held out from training (2 per diagnosis). Dice is overlap with
      the expert outline (1 = perfect); errors are mean absolute differences from values measured on the expert outlines.</p>
      <div class="table-wrap"><table>
        <thead><tr><th>Model</th><th>Params</th><th>Dice LV</th><th>Dice MYO</th><th>Dice RV</th>
          <th>LV EF error (pts)</th><th>Mass error (g)</th><th>Diagnosis</th></tr></thead>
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
for (const id of ["ed", "es"]) {
  const zone = $(`${id}-drop`);
  const input = $(`${id}-file`);
  const sub = zone.querySelector(".drop-sub");
  const update = () => {
    const f = input.files[0];
    zone.classList.toggle("filled", Boolean(f));
    sub.textContent = f ? `✓ ${f.name}` : sub.dataset.empty;
  };
  input.addEventListener("change", update);
  zone.addEventListener("dragover", (e) => { e.preventDefault(); zone.classList.add("over"); });
  zone.addEventListener("dragleave", () => zone.classList.remove("over"));
  zone.addEventListener("drop", (e) => {
    e.preventDefault();
    zone.classList.remove("over");
    if (e.dataTransfer.files.length) { input.files = e.dataTransfer.files; update(); }
  });
}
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

const LABEL = {
  LV_EF: ["LV ejection fraction", "pts"], LV_EDV: ["LV end-diastolic volume", "ml"], LV_ESV: ["LV end-systolic volume", "ml"],
  RV_EF: ["RV ejection fraction", "pts"], MYO_mass: ["Myocardial mass", "g"],
};
const MISS_NOTES = {
  patient121: "Why it failed: the network's right ventricle is 13 % smaller than the expert's at end-diastole (107 vs 123 ml/m²), so the RV/LV size ratio falls from 1.43 to 1.27 and the heart looks normal. Given the expert's outline, the same classifier answers \"abnormal RV\" (87 %): the error comes from segmentation, not the classifier.",
};

async function showExamples() {
  let examples;
  try {
    examples = await (await fetch("examples/examples.json")).json();
  } catch {
    $("examples").hidden = true;
    return;
  }
  const show = (i) => {
    const e = examples[i];
    const ok = e.predicted_group === e.group;
    document.querySelectorAll("#example-tabs button").forEach((b, j) => b.classList.toggle("active", j === i));
    const rows = Object.entries(e.measurements).map(([k, m]) => {
      const d = m.predicted - m.expert;
      return `<tr><td>${LABEL[k][0]}</td><td>${m.predicted.toFixed(1)}</td><td>${m.expert.toFixed(1)}</td>
        <td class="diff">${d >= 0 ? "+" : ""}${d.toFixed(1)} ${LABEL[k][1]}</td></tr>`;
    }).join("");
    $("example-view").innerHTML = `
      <div class="strip">
        <img src="${e.image}" alt="${GROUPS[e.group]} patient: MRI slice, network segmentation and expert segmentation" loading="lazy">
        <div class="strip-labels"><span>MRI</span><span>Network</span><span>Expert</span></div>
      </div>
      <div>
        <div class="verdict ${ok ? "ok" : "miss"}">
          <div class="k">True diagnosis</div><div class="v">${GROUPS[e.group]}</div>
          <div class="k" style="margin-top:6px">Predicted</div>
          <div class="v">${ok ? "✓" : "✗"} ${GROUPS[e.predicted_group]} <small>${Math.round(100 * e.confidence)} %</small></div>
          ${!ok && MISS_NOTES[e.id] ? `<div class="note">${MISS_NOTES[e.id]}</div>` : ""}
        </div>
        <table class="compare-table">
          <thead><tr><th></th><th>Network</th><th>Expert</th><th>Diff</th></tr></thead>
          <tbody>${rows}</tbody>
        </table>
        <p class="hint">Dice: LV ${e.dice.LV.toFixed(3)} · MYO ${e.dice.MYO.toFixed(3)} · RV ${e.dice.RV.toFixed(3)}</p>
      </div>`;
  };
  $("example-tabs").innerHTML = examples.map((e) =>
    `<button role="tab"><span class="dot ${e.predicted_group === e.group ? "" : "miss"}"></span>${GROUPS[e.group]}</button>`,
  ).join("");
  document.querySelectorAll("#example-tabs button").forEach((b, i) => b.addEventListener("click", () => show(i)));
  show(0);
}

showModelResults();
showExamples();
loadModel().then(fromQuery).catch((e) => { console.error(e); status(e.message, true); });
