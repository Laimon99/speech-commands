import { prepare } from "./engine.mjs";

export function mix(input, noise, snr) {
  if (snr === "clean") return input;
  if (input.length !== 16000 || noise.length !== 16000) throw Error("Incomplete audio window");
  const rms = (x) => Math.sqrt(x.reduce((a, b) => a + b * b, 0) / 16000 + 1e-7);
  const scale = Math.max(0.025, rms(input)) / (rms(noise) * 10 ** (Number(snr) / 20));
  return input.map((s, i) => Math.min(1, Math.max(-1, s + noise[i] * scale)));
}

export function bestStart(mono, rate) {
  // Score one-second windows, choosing the one with most energy.
  let score = 0,
    best = 0,
    peak = 0;
  for (let i = 0; i < mono.length; i++) {
    score += mono[i] ** 2;
    if (i >= rate) score -= mono[i - rate] ** 2;
    if (score > peak) {
      peak = score;
      best = Math.max(0, i - rate + 1);
    }
  }
  return best;
}
export async function windowAt({ mono, rate }, start) {
  const samples = await prepare(mono.subarray(start, start + rate + 512), rate);
  const frame = new Float32Array(16000);
  frame.set(samples.subarray(0, 16000));
  return frame;
}

let media;
function wavUrl(samples) {
  const view = new DataView(new ArrayBuffer(44 + samples.length * 2));
  function tag(offset, text) {
    for (const c of text) view.setUint8(offset++, c.charCodeAt(0));
  }
  tag(0, "RIFF");
  view.setUint32(4, view.byteLength - 8, true);
  tag(8, "WAVEfmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, 16000, true);
  view.setUint32(28, 32000, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  tag(36, "data");
  view.setUint32(40, samples.length * 2, true);
  samples.forEach((value, i) =>
    view.setInt16(44 + 2 * i, Math.min(32767, Math.max(-32768, Math.round(value * 32768))), true),
  );
  return URL.createObjectURL(new Blob([view.buffer], { type: "audio/wav" }));
}

function playWav(samples, progress, finished, example) {
  const audio = new Audio(example || wavUrl(samples));
  media = audio;
  audio.onended = finished;
  audio.ontimeupdate = () => progress(audio.currentTime);
  return audio.play();
}

let context, playing, animation;
export async function soundContext() {
  if (!context || context.state === "closed") context = new AudioContext();
  if (context.state !== "running") await context.resume();
  return context;
}
export function stopPlayback() {
  if (media) {
    media.onended = null;
    media.ontimeupdate = null;
    media.pause();
    if (media.src.startsWith("blob:")) URL.revokeObjectURL(media.src);
    media.removeAttribute("src");
    media = null;
  }
  if (playing) {
    playing.stop();
    playing.onended = null;
    playing.disconnect();
    playing = null;
  }
  cancelAnimationFrame(animation);
}
export async function play(samples, progress, finished, valid, example) {
  if (!window.AudioContext) return playWav(samples, progress, finished, example);
  const ctx = await soundContext();
  if (!valid()) return;
  const buffer = ctx.createBuffer(1, 16000, 16000);
  buffer.copyToChannel(samples, 0);
  playing = ctx.createBufferSource();
  playing.buffer = buffer;
  playing.connect(ctx.destination);
  playing.onended = () => {
    playing.disconnect();
    playing = null;
    cancelAnimationFrame(animation);
    finished();
  };
  const start = ctx.currentTime;
  playing.start();
  function draw() {
    progress(Math.min(1, ctx.currentTime - start));
    animation = requestAnimationFrame(draw);
  }
  draw();
}

// Collect mono PCM only for the active take. Never route the microphone to speakers.
export function record(onChunk, onDone, onError) {
  let stream,
    source,
    worklet,
    dead = false,
    total = 0,
    timer;
  const chunks = [];
  function finish(keep) {
    if (dead) return;
    dead = true;
    clearTimeout(timer);
    stream?.getTracks().forEach((track) => track.stop());
    source?.disconnect();
    worklet?.disconnect();
    if (worklet) worklet.port.onmessage = null;
    if (!keep) return;
    if (!total) {
      onError("No audio received. Try again or choose an example.");
      return;
    }
    const mono = new Float32Array(total);
    let at = 0;
    for (const block of chunks) {
      mono.set(block, at);
      at += block.length;
    }
    onDone({ mono, rate: context.sampleRate });
  }
  async function start() {
    if (!navigator.mediaDevices?.getUserMedia || !window.AudioWorkletNode) {
      throw Error("Microphone unavailable. Use HTTPS or localhost, or try an example.");
    }
    const ctx = await soundContext();
    if (dead) return;
    if (![8000, 16000, 44100, 48000].includes(ctx.sampleRate))
      throw Error("Unsupported microphone sample rate. Try a WAV file.");
    const granted = await navigator.mediaDevices.getUserMedia({
      audio: { channelCount: 1 },
      video: false,
    });
    if (dead) {
      granted.getTracks().forEach((t) => t.stop());
      return;
    }
    stream = granted;
    await ctx.audioWorklet.addModule("./capture.mjs");
    if (dead) return;
    source = ctx.createMediaStreamSource(stream);
    worklet = new AudioWorkletNode(ctx, "speech-capture", {
      channelCount: 1,
      channelCountMode: "explicit",
    });
    worklet.port.onmessage = ({ data }) => {
      if (dead) return;
      const chunk = data.subarray(0, 3 * ctx.sampleRate - total);
      chunks.push(chunk);
      total += chunk.length;
      onChunk(chunk, total / ctx.sampleRate);
      if (total >= ctx.sampleRate * 3) finish(true);
    };
    source.connect(worklet);
    worklet.connect(ctx.destination);
    timer = setTimeout(() => finish(true), 3500);
    stream.getAudioTracks()[0].onended = () => finish(true);
  }
  start().catch((error) => {
    if (dead) return;
    finish(false);
    onError(
      error.name === "NotAllowedError"
        ? "Microphone permission denied. Choose an example or upload a WAV file."
        : error.name === "Error"
          ? error.message
          : "Microphone unavailable. Check your device or try a WAV file.",
    );
  });
  return finish;
}
