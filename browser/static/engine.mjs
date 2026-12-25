import * as ort from "./ort.wasm.min.mjs";

ort.env.wasm.numThreads = 1;
ort.env.wasm.proxy = false;
ort.env.wasm.wasmPaths = new URL("./", import.meta.url).href;

const size = 512;
const reverse = Uint16Array.from({ length: size }, (_, i) => {
  let bits = 0;
  for (let b = 0; b < 9; b++) bits = (bits << 1) | ((i >>> b) & 1);
  return bits;
});
const cos = Float64Array.from({ length: 256 }, (_, k) => Math.cos((-2 * Math.PI * k) / size));
const sin = Float64Array.from({ length: 256 }, (_, k) => Math.sin((-2 * Math.PI * k) / size));

// 98 complete periodic Hann windows, zero-padded from 480 to 512 before the FFT.
function powerSpectrum(samples, hann) {
  const re = new Float64Array(size);
  const im = new Float64Array(size);
  const power = new Float32Array(98 * 257);
  for (let frame = 0; frame < 98; frame++) {
    re.fill(0);
    im.fill(0);
    for (let i = 0; i < 480; i++) {
      re[reverse[i]] = Math.fround((samples[frame * 160 + i] ?? 0) * hann[i]);
    }
    for (let half = 1; half < size; half *= 2) {
      const stride = 256 / half;
      for (let base = 0; base < size; base += 2 * half) {
        for (let k = 0; k < half; k++) {
          const a = base + k,
            b = a + half,
            j = k * stride;
          const real = re[b] * cos[j] - im[b] * sin[j];
          const imag = re[b] * sin[j] + im[b] * cos[j];
          re[b] = re[a] - real;
          im[b] = im[a] - imag;
          re[a] += real;
          im[a] += imag;
        }
      }
    }
    for (let k = 0; k <= 256; k++) power[frame * 257 + k] = re[k] ** 2 + im[k] ** 2;
  }
  return power;
}

// Each phase is one 1,025-tap response of the same HQ resampler as the CLI.
// Rates outside this tested set are intentionally rejected in the prototype.
const rates = new Map([
  [8000, [0, 2]],
  [44100, [2, 160]],
  [48000, [162, 1]],
]);
const filters = fetch("./filters.bin")
  .then((r) => r.arrayBuffer())
  .then((b) => {
    if (b.byteLength !== 163 * 1025 * 4) throw Error("Invalid filter bank");
    return new Float32Array(b);
  });

export async function prepare(input, rate) {
  if (rate === 16000) return input;
  if (!rates.has(rate)) throw Error("Unsupported sample rate");
  const [offset, period] = rates.get(rate);
  const taps = await filters;
  const output = new Float32Array(16000);
  const count = Math.min(16000, Math.round((input.length * 16000) / rate));
  for (let n = 0; n < count; n++) {
    const first = Math.floor((n * rate) / 16000) - 512;
    const base = (offset + (n % period)) * 1025;
    let sum = 0;
    for (let k = Math.max(0, -first), end = Math.min(1025, input.length - first); k < end; k++) {
      sum += input[first + k] * taps[base + k];
    }
    output[n] = sum;
  }
  return output;
}

// Decode signed 16-bit PCM explicitly. Match the reference scale for both signs.
export async function openWav(bytes) {
  if (!bytes.byteLength || bytes.byteLength > 20 * 1024 * 1024) throw Error("Invalid file size");
  const view = new DataView(bytes);
  if (
    bytes.byteLength < 44 ||
    view.getUint32(0) !== 0x52494646 ||
    view.getUint32(8) !== 0x57415645
  ) {
    throw Error("Expected RIFF/WAVE");
  }
  const end = view.getUint32(4, true) + 8;
  if (end > bytes.byteLength) throw Error("Truncated WAV");
  let rate, channels, start, size;
  for (let i = 12; i + 8 <= end;) {
    const length = view.getUint32(i + 4, true);
    if (i + 8 + length > end) throw Error("Truncated WAV chunk");
    if (view.getUint32(i) === 0x666d7420 && length >= 16) {
      channels = view.getUint16(i + 10, true);
      rate = view.getUint32(i + 12, true);
      if (
        view.getUint16(i + 8, true) !== 1 ||
        view.getUint16(i + 22, true) !== 16 ||
        ![1, 2].includes(channels) ||
        view.getUint16(i + 20, true) !== channels * 2
      ) {
        throw Error("Expected mono or stereo 16-bit PCM");
      }
    } else if (view.getUint32(i) === 0x64617461) {
      start = i + 8;
      size = length;
    }
    i += 8 + length + (length % 2);
  }
  if (!size || !rate || size % (2 * channels)) throw Error("Missing samples");
  if (rate !== 16000 && !rates.has(rate)) throw Error("Unsupported WAV sample rate");
  const raw = new DataView(bytes, start, size);
  const mono = new Float32Array(size / (channels * 2));
  for (let i = 0; i < mono.length; i++) {
    const index = i * channels * 2;
    const left = raw.getInt16(index, true);
    mono[i] = channels === 1 ? left / 32768 : (left + raw.getInt16(index + 2, true)) / 65536;
  }
  return { mono, rate };
}

export async function decode(bytes) {
  const { mono, rate } = await openWav(bytes);
  return prepare(mono, rate);
}

export async function createEngine() {
  const [session, hann, labels] = await Promise.all([
    ort.InferenceSession.create("./command.onnx", { executionProviders: ["wasm"] }),
    fetch("./hann.bin")
      .then((r) => r.arrayBuffer())
      .then((b) => new Float32Array(b)),
    fetch("./labels.json").then((r) => r.json()),
    filters,
  ]);
  if (hann.length !== 480 || labels.length !== 12) throw Error("Invalid model assets");
  async function analyze(mono) {
    if (!(mono instanceof Float32Array) || !mono.length || !mono.every(Number.isFinite)) {
      throw Error("Expected finite 16 kHz audio samples");
    }
    const start = performance.now();
    const power = new ort.Tensor("float32", powerSpectrum(mono, hann), [98, 257]);
    const prediction = await session.run({ power });
    const output = Array.from(prediction.probabilities.data);
    if (output.length !== labels.length || !output.every(Number.isFinite))
      throw Error("Invalid output");
    return { probabilities: output, mel: prediction.log_mel.data, ms: performance.now() - start };
  }
  return { analyze, predict: async (mono) => (await analyze(mono)).probabilities, labels };
}
