// Minimal NIfTI-1 reader (.nii and .nii.gz) for 3-D volumes. Mirrors nibabel's behaviour:
// voxel (i, j, k) is stored at i + j*nx + k*nx*ny, spacing comes from pixdim[1..3], and the
// scl_slope / scl_inter scaling is applied unless it is the identity.

const DTYPES = {
  2: [Uint8Array, 1], 4: [Int16Array, 2], 8: [Int32Array, 4], 16: [Float32Array, 4],
  64: [Float64Array, 8], 256: [Int8Array, 1], 512: [Uint16Array, 2], 768: [Uint32Array, 4],
};

async function gunzipIfNeeded(buffer) {
  const head = new Uint8Array(buffer, 0, 2);
  if (head[0] !== 0x1f || head[1] !== 0x8b) return buffer;
  const stream = new Blob([buffer]).stream().pipeThrough(new DecompressionStream("gzip"));
  return await new Response(stream).arrayBuffer();
}

export async function readNifti(input) {
  const buffer = await gunzipIfNeeded(input);
  const view = new DataView(buffer);
  let little = true;
  if (view.getInt32(0, true) !== 348) {
    if (view.getInt32(0, false) === 348) little = false;
    else if (view.getInt32(0, true) === 540) throw new Error("NIfTI-2 files are not supported; please save as NIfTI-1.");
    else throw new Error("Not a NIfTI file.");
  }
  const dim = Array.from({ length: 8 }, (_, i) => view.getInt16(40 + 2 * i, little));
  const datatype = view.getInt16(70, little);
  const pixdim = Array.from({ length: 8 }, (_, i) => view.getFloat32(76 + 4 * i, little));
  const voxOffset = Math.round(view.getFloat32(108, little)) || 352;
  const slope = view.getFloat32(112, little);
  const inter = view.getFloat32(116, little);

  const [nx, ny, nz] = [dim[1], dim[2], dim[0] >= 3 ? dim[3] : 1];
  const extra = dim.slice(4, Math.max(4, dim[0] + 1)).reduce((a, b) => a * Math.max(b, 1), 1);
  if (extra > 1) throw new Error("Expected a single 3-D frame (end-diastole or end-systole), got a 4-D series.");
  if (!DTYPES[datatype]) throw new Error(`Unsupported NIfTI data type ${datatype}.`);

  const [Ctor, bytes] = DTYPES[datatype];
  const n = nx * ny * nz;
  const raw = new Uint8Array(buffer, voxOffset, n * bytes).slice(); // copy -> aligned
  let values;
  if (little || bytes === 1) values = new Ctor(raw.buffer);
  else {
    values = new Ctor(n); // byte-swap big-endian data
    const dv = new DataView(raw.buffer);
    const get = { 2: "getInt16", 4: "getInt32", 8: "getFloat64" }[bytes];
    const getter = datatype === 16 ? "getFloat32" : datatype === 512 ? "getUint16" : datatype === 768 ? "getUint32" : get;
    for (let i = 0; i < n; i++) values[i] = dv[getter](i * bytes, false);
  }
  const data = new Float32Array(n);
  const scale = slope !== 0 && !Number.isNaN(slope) && !(slope === 1 && inter === 0);
  for (let i = 0; i < n; i++) data[i] = scale ? values[i] * slope + inter : values[i];

  return { data, shape: [nx, ny, nz], spacing: [pixdim[1], pixdim[2], pixdim[3] || 1] };
}
