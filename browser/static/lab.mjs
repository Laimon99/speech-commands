import { createEngine, openWav } from "./engine.mjs";
import { mix, windowAt, bestStart, play, stopPlayback, record } from "./audio.mjs";
import { el, icon, label, ranked, pct, decorate, wave, spectrogram, bars } from "./render.mjs";

decorate();
const modes = [...document.querySelectorAll("[data-mode]")];
const examples = [...document.querySelectorAll("[data-key]")];
const levels = [...document.querySelectorAll("[data-snr]")];
const benchmark = { clean: "93.12%", 20: "92.47%", 10: "91.11%", 0: "82.02%" };
const tips = {
  clean: "Compare the same clip at four noise levels.",
  20: "20 dB · Speech is much stronger than the noise.",
  10: "10 dB · Speech has ten times the noise power.",
  0: "0 dB · Noise and speech have equal target power.",
};
for (const b of levels) {
  const level = b.dataset.snr;
  const cell = document.createElement("div");
  cell.innerHTML =
    "<strong>" +
    benchmark[level] +
    "</strong><span>" +
    (level === "clean" ? "Clean" : level + " dB") +
    "</span>";
  el("stats").append(cell);
}
let engine,
  mode = "examples",
  clip,
  clean,
  baseline,
  mixed,
  result,
  player,
  capture;
let level = "clean",
  version = 0,
  playID = 0,
  pending;
const loading = setTimeout(() => {
  if (!engine)
    el("empty").textContent =
      "Loading the on-device model and audio tools (about 16 MiB). This can take a moment.";
}, 1000);
const noise = new Map();

const show = (id, yes) => {
  el(id).hidden = !yes;
};
function setButton(button, name, text) {
  icon(name, button.querySelector("i"));
  button.querySelector("span").textContent = text;
}
function stop() {
  playID++;
  stopPlayback();
  player = null;
  el("cursor")?.setAttribute("visibility", "hidden");
  setButton(el("play"), "play", level === "clean" ? "Play recording" : "Play mix");
  setButton(el("original"), "play", "Play original");
}
function notice(text = "") {
  el("error").textContent = text;
  show("error", !!text);
}
function displayLevel() {
  levels.forEach((b, i) => {
    const selected = b.dataset.snr === level;
    b.setAttribute("aria-pressed", String(selected));
    el("stats").children[i].classList.toggle("current", selected);
  });
  el("noisetip").textContent = tips[level];
}
function empty(text) {
  result = null;
  show("out", false);
  el("empty").textContent = text;
  show("empty", true);
  el("verdict").replaceChildren();
  show("waiting", true);
  show("data", false);
  el("announce").textContent = "";
  el("play").disabled = true;
  show("original", false);
  levels.forEach((b) => (b.disabled = !baseline));
}
function idleMessage() {
  if (mode === "record") return "You have up to 3 seconds. We’ll analyze one second of speech.";
  return mode === "examples"
    ? "Select an example to try the model."
    : "Try saying yes, no, up, down, left, right, on, off, stop or go.";
}
function clear() {
  version++;
  clearTimeout(pending);
  capture?.(false);
  capture = null;
  setButton(el("mic"), "mic", "Start recording");
  el("mic").classList.remove("live");
  el("clock").textContent = "";
  show("play", true);
  show("duration", true);
  stop();
  level = "clean";
  displayLevel();
  clip = clean = mixed = baseline = null;
  el("file").value = "";
  el("filename").textContent = "";
  el("guidance").textContent = "";
  el("wave").replaceChildren();
  el("spec").getContext("2d").clearRect(0, 0, 490, 200);
  for (const key of ["bars", "all", "prediction", "confidence", "note", "time"])
    el(key).replaceChildren();
  for (const id of ["clip", "window", "player"]) show(id, false);
  notice();
  empty(idleMessage());
}
function fail(error) {
  if (error?.name === "EncodingError")
    return "The browser could not decode this file. Select a 16-bit PCM WAV.";
  return error?.message?.startsWith("Unsupported")
    ? "Unsupported format. Use a WAV at 8, 16, 44.1 or 48 kHz."
    : "Unable to analyze this audio. Try a valid mono or stereo 16-bit PCM WAV.";
}
async function getBytes(path) {
  const response = await fetch("./" + path);
  if (!response.ok) throw Error("Missing audio resource");
  return response.arrayBuffer();
}
async function setLevel(value) {
  if (!clean || !clip || !baseline) return;
  const token = ++version;
  level = value;
  displayLevel();
  stop();
  notice();
  empty("Analyzing…");
  try {
    if (value !== "clean") {
      const key = clip.word || "stop";
      if (!noise.has(key)) {
        noise.set(key, new Float32Array(await getBytes(key + "-noise.bin")));
      }
      if (token !== version) return;
      mixed = mix(clean, noise.get(key), level);
    } else mixed = clean;
    const analysis = value === "clean" ? baseline : await engine.analyze(mixed);
    if (token !== version) return;
    result = analysis;
    showOutput();
  } catch {
    if (token !== version) return;
    level = "clean";
    displayLevel();
    mixed = clean;
    result = baseline;
    stop();
    showOutput();
    notice("Noise could not be applied. Showing the original audio instead.");
  }
}
function showOutput() {
  const scores = ranked(engine.labels, result.probabilities);
  const first = scores[0];
  const title = label(first.key);
  const correct = clip.word === first.key;
  const original = ranked(engine.labels, baseline.probabilities)[0];
  const verdict = el("verdict");
  verdict.replaceChildren();
  if (clip.word)
    verdict.append(icon(correct ? "check" : "close"), correct ? "Correct" : "Incorrect");
  verdict.classList.toggle("miss", !!clip.word && !correct);
  el("prediction").textContent = title;
  el("confidence").textContent = pct(first.p);
  bars("bars", scores.slice(0, 3));
  bars("all", scores);
  const notes = {
    stop: "The model is confident and correct. Try adding noise below.",
    up: "A correct prediction, but the model is less certain. Compare the alternatives.",
    down: "The speaker says “down”. The model confidently gets it wrong.",
  };
  el("note").textContent =
    level !== "clean"
      ? "Clean: " +
        label(original.key) +
        " (" +
        pct(original.p) +
        ")  ·  With noise: " +
        title +
        " (" +
        pct(first.p) +
        ")"
      : notes[clip.word] ||
        "Confidence is the score for this recording. It can be high even when the prediction is wrong.";
  if (!clean.some((value) => value !== 0))
    el("note").textContent =
      "No signal in the original window. This score does not indicate a spoken command. Try another recording.";
  el("announce").textContent =
    title +
    ", " +
    pct(first.p) +
    " confidence. " +
    verdict.textContent +
    " " +
    el("note").textContent;
  spectrogram(result.mel);
  el("time").textContent = "Inference time: " + result.ms.toFixed(1) + " ms";
  wave(mixed);
  el("play").disabled = false;
  levels.forEach((b) => (b.disabled = false));
  for (const id of ["out", "data", "player"]) show(id, true);
  show("original", level !== "clean");
  for (const id of ["empty", "waiting"]) show(id, false);
}
function bounds() {
  const s = Number(el("start").value) / clip.rate;
  const text = s.toFixed(2) + " – " + (s + 1).toFixed(2) + " s";
  el("bounds").textContent = text;
  el("start").setAttribute("aria-valuetext", text);
}
async function analyze() {
  const token = ++version;
  const current = clip;
  stop();
  empty("Analyzing…");
  try {
    const audio = await windowAt(current, Number(el("start").value));
    if (token !== version) return;
    const base = await engine.analyze(audio);
    if (token !== version) return;
    clean = audio;
    baseline = base;
    await setLevel(level);
  } catch (error) {
    if (token === version) {
      clear();
      notice(fail(error));
    }
  }
}
function accept(input) {
  clip = input;
  const { mono, rate, word } = input;
  const duration = mono.length / rate;
  const length = Math.max(0, mono.length - rate);
  el("start").max = length;
  el("start").value = length ? bestStart(mono, rate) : 0;
  bounds();
  show("window", length > 0);
  show("clip", !word);
  el("filename").textContent = word
    ? ""
    : (input.name || "Voice recording") + " · " + duration.toFixed(2) + " s";
  el("guidance").textContent = word
    ? ""
    : length
      ? "The loudest one-second window is selected. Move the slider to change it."
      : duration < 1
        ? "Short recording. The remaining time is padded with silence."
        : "";
  return analyze();
}
el("start").oninput = () => {
  if (!clip) return;
  ++version;
  stop();
  empty("Selecting audio…");
  bounds();
  clean = baseline = null;
  levels.forEach((b) => (b.disabled = true));
  clearTimeout(pending);
  pending = setTimeout(analyze, 75);
};
el("clear").onclick = () => {
  clear();
  el(mode === "record" ? "mic" : "pick").focus();
};
async function select(word) {
  clear();
  examples.forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.key === word)));
  const token = version;
  empty("Analyzing…");
  try {
    const audio = await openWav(await getBytes(word + ".wav"));
    if (version === token) await accept({ ...audio, word });
  } catch (error) {
    if (version === token) {
      clear();
      notice("The example could not be loaded. Try another recording.");
    }
  }
}
function switchMode(next) {
  clear();
  mode = next;
  for (const b of modes) {
    const active = b.dataset.mode === next;
    b.setAttribute("aria-pressed", String(active));
    show(b.dataset.mode, active);
  }
  if (mode === "examples") select("stop");
  else empty(idleMessage());
}
modes.forEach((b) => (b.onclick = () => switchMode(b.dataset.mode)));
examples.forEach((b) => (b.onclick = () => select(b.dataset.key)));
el("pick").onclick = () => el("file").click();
async function upload(file) {
  if (!file || !engine || mode !== "upload") return;
  clear();
  const token = version;
  if (!/\.wav$/i.test(file.name))
    return notice("Choose a WAV file. Other formats are not supported.");
  if (!file.size || file.size > 20 * 1024 * 1024)
    return notice("Choose a non-empty WAV file up to 20 MiB.");
  empty("Reading audio…");
  try {
    const audio = await openWav(await file.arrayBuffer());
    if (token === version) await accept({ ...audio, name: file.name });
  } catch (error) {
    if (token === version) {
      clear();
      notice(fail(error));
    }
  }
}
el("file").onchange = (event) => upload(event.target.files[0]);
for (const name of ["dragover", "dragleave", "drop"])
  document.addEventListener(name, (event) => {
    event.preventDefault();
    const over = el("drop").contains(event.target);
    el("drop").classList.toggle("active", name === "dragover" && over);
    if (name === "drop" && over) upload(event.dataTransfer.files[0]);
  });

el("mic").onclick = () => {
  if (capture) {
    if (el("mic").textContent === "Cancel") clear();
    else capture(true);
    return;
  }
  clear();
  const token = version;
  const mic = el("mic");
  setButton(mic, "stop", "Cancel");
  mic.classList.add("live");
  empty("Waiting for microphone access…");
  let started = false,
    last = 0;
  const recent = new Float32Array(4096);
  function reset() {
    capture = null;
    setButton(mic, "mic", "Record again");
    mic.classList.remove("live");
    el("clock").textContent = "";
  }
  capture = record(
    (chunk, seconds) => {
      if (!started) {
        empty("Listening… Say one command.");
        show("player", true);
        show("play", false);
        show("duration", false);
        setButton(mic, "stop", "Stop recording");
        started = true;
      }
      recent.copyWithin(0, chunk.length);
      recent.set(chunk, recent.length - chunk.length);
      if (seconds - last > 0.05) {
        last = seconds;
        el("clock").textContent = seconds.toFixed(1) + " / 3 s";
        if (!matchMedia("(prefers-reduced-motion: reduce)").matches) wave(recent);
      }
    },
    (audio) => {
      if (token !== version) return;
      reset();
      show("play", true);
      show("duration", true);
      accept(audio);
    },
    (text) => {
      if (token !== version) return;
      reset();
      clear();
      notice(text);
    },
  );
};
window.addEventListener("pagehide", clear);
window.addEventListener("pageshow", (event) => {
  if (event.persisted && engine) switchMode("examples");
});
document.addEventListener("visibilitychange", () => {
  if (document.hidden && capture) clear();
});
levels.forEach((b) => (b.onclick = () => setLevel(b.dataset.snr)));
for (const id of ["play", "original"]) {
  const b = el(id);
  b.onclick = async () => {
    const same = player === b;
    stop();
    if (same || !result) return;
    player = b;
    const token = playID;
    setButton(b, "stop", "Stop audio");
    try {
      await play(
        id === "play" ? mixed : clean,
        (value) => {
          el("cursor")?.setAttribute("visibility", "visible");
          el("cursor")?.setAttribute("transform", "translate(" + 440 * value + " 0)");
        },
        stop,
        () => playID === token,
        clip.word
          ? "./" + clip.word + (id === "play" && level !== "clean" ? "-" + level : "") + ".wav"
          : null,
      );
    } catch {
      if (playID === token) {
        stop();
        notice("Playback unavailable. Check your browser audio settings.");
      }
    }
  };
}
el("save").onclick = () => {
  if (!result) return;
  const data = {
    model: "e05_logmel_crnn_aug",
    source: mode,
    word: clip.word ?? null,
    sampleRate: 16000,
    windowStartSeconds: Number(el("start").value) / clip.rate,
    snrDb: level === "clean" ? null : Number(level),
    inferenceMs: result.ms,
    prediction: ranked(engine.labels, result.probabilities)[0].key,
    labels: engine.labels,
    probabilities: result.probabilities,
    cleanProbabilities: baseline.probabilities,
  };
  const link = document.createElement("a");
  link.href = URL.createObjectURL(
    new Blob([JSON.stringify(data, null, 2)], { type: "application/json" }),
  );
  link.download = "speech-commands-result.json";
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
};
for (const b of [...modes, ...examples, ...levels]) b.disabled = true;
show("player", false);
displayLevel();
try {
  engine = await createEngine();
  clearTimeout(loading);
  for (const b of [...modes, ...examples, el("mic"), el("pick")]) b.disabled = false;
  el("status").classList.add("ready");
  el("status").textContent = "Running locally";
  await select("stop");
} catch {
  clearTimeout(loading);
  show("failure", true);
  el("status").textContent = "Model unavailable";
  empty("Reload to retry. The demo needs WebAssembly support.");
}
