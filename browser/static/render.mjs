const icons = {
  sound: "M3 10v4m4-8v12m5-15v18m5-14v10m4-7v4",
  mic: "M9 5a3 3 0 016 0v7a3 3 0 01-6 0zM5 10v2a7 7 0 0014 0v-2m-7 9v3m-3 0h6",
  upload: "M12 16V3m-5 5 5-5 5 5M4 15v4a2 2 0 002 2h12a2 2 0 002-2v-4",
  play: "M6 4v16l14-8z",
  stop: "M5 5h14v14H5z",
  check: "m5 12 4 4L19 6",
  close: "M6 6l12 12M18 6 6 18",
  sliders: "M3 6h4m4 0h10M3 18h10m4 0h4M7 6a2 2 0 104 0 2 2 0 10-4 0m6 12a2 2 0 104 0 2 2 0 10-4 0",
  chart: "M4 20V10m5 10V4m6 16v-7m5 7V7",
  shield: "M12 2 4 5v6c0 5 4 9 8 11 4-2 8-6 8-11V5zM9 12l2 2 4-5",
  down: "m6 9 6 6 6-6",
  download: "M12 3v12m-5-5 5 5 5-5M4 16v4h16v-4",
};
const svgNS = "http://www.w3.org/2000/svg";
export const el = (id) => document.getElementById(id);
export function icon(name, target = document.createElement("i")) {
  const svg = document.createElementNS(svgNS, "svg");
  svg.setAttribute("viewBox", "0 0 24 24");
  svg.setAttribute("aria-hidden", "true");
  svg.innerHTML =
    '<path fill="' +
    (["play", "stop"].includes(name) ? "currentColor" : "none") +
    '" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" d="' +
    icons[name] +
    '"/>';
  target.replaceChildren(svg);
  return target;
}
const repository = "https://github.com/Laimon99/speech-commands";
const publications = {
  "GitHub repository": repository,
  "Final report": `${repository}/blob/main/docs/final_report.md`,
  "Model card": `${repository}/blob/main/docs/model_card.md`,
};
export function decorate() {
  document.querySelectorAll("i[data-icon]").forEach((node) => icon(node.dataset.icon, node));
  const svg = el("ribbon");
  for (let j = 0; j < 42; j++) {
    const t = j / 41;
    const path = document.createElementNS(svgNS, "path");
    let d = "";
    for (let x = 0; x <= 530; x += 2) {
      const k = x / 530;
      const amp = 66 * Math.sin(Math.PI * k) ** 2;
      const y =
        90 +
        amp * (Math.sin(k * 17 + 2.9 * t) * 0.78 + Math.cos(k * 10 - 3.1 * t) * 0.44) +
        (t - 0.5) * 16;
      d += (x ? "L" : "M") + x + "," + y.toFixed(2);
    }
    path.setAttribute("d", d);
    path.setAttribute("fill", "none");
    path.setAttribute("stroke", "url(#tint)");
    path.setAttribute("stroke-width", "1.45");
    path.setAttribute("opacity", ".68");
    svg.append(path);
  }
  for (const [id, title, source] of [
    ["aboutOpen", "How it works", "how"],
    ["infoOpen", "About this project", "about"],
    ["infoFoot", "About this project", "about"],
  ]) {
    el(id).onclick = () => {
      el("dialogTitle").textContent = title;
      el("help").replaceChildren(el(source).content.cloneNode(true));
      if (source === "about") {
        for (const [text, href] of Object.entries(publications)) {
          const link = document.createElement("a");
          link.href = href;
          link.target = "_blank";
          link.rel = "noopener noreferrer";
          link.setAttribute("aria-label", `${text} (opens in a new tab)`);
          link.textContent = text;
          el("resources").append(link);
        }
      }
      el("dialog").showModal();
    };
  }
  el("close").onclick = () => el("dialog").close();
  el("reload").onclick = () => location.reload();
}
export function wave(samples) {
  const svg = el("wave");
  const heights = [];
  for (let j = 0; j < 110; j++) {
    let max = 0;
    for (let i = Math.floor((j * samples.length) / 110); i < ((j + 1) * samples.length) / 110; i++)
      max = Math.max(max, Math.abs(samples[i]));
    heights.push(max);
  }
  const scale = 42 / Math.max(0.02, ...heights);
  let d = "";
  heights.forEach((value, i) => {
    const h = Math.max(0.55, Math.sqrt((value * scale) / 42) * 42);
    d += "M" + (i * 4 + 2) + "," + (46 - h).toFixed(2) + "V" + (46 + h).toFixed(2);
  });
  svg.innerHTML =
    '<defs><linearGradient id="w"><stop stop-color="#9180fb"/><stop offset=".65" stop-color="#5141db"/><stop offset="1" stop-color="#8872fa"/></linearGradient></defs><path d="M110 3v86M220 3v86M330 3v86" stroke="#dedcf2" stroke-dasharray="3 4"/><path d="' +
    d +
    '" stroke="url(#w)" stroke-width="2.75" stroke-linecap="round"/><path id="cursor" d="M0 0V92" stroke="#00856d" stroke-width="2" visibility="hidden"/>';
}
export function spectrogram(values) {
  const canvas = el("spec"),
    ctx = canvas.getContext("2d");
  const low = Math.min(...values),
    span = Math.max(0.01, Math.max(...values) - low);
  const palette = [
    [18, 24, 57],
    [68, 49, 139],
    [120, 90, 225],
    [66, 196, 196],
    [182, 254, 209],
  ];
  for (let x = 0; x < 98; x++)
    for (let y = 0; y < 40; y++) {
      const n = ((values[x * 40 + y] - low) / span) * 4,
        i = Math.min(3, Math.floor(n));
      const color = palette[i].map((c, k) => Math.round(c + (n - i) * (palette[i + 1][k] - c)));
      ctx.fillStyle = "rgb(" + color.join(",") + ")";
      ctx.fillRect(x * 5, (39 - y) * 5, 5, 5);
    }
}
export const label = (s) => s.replaceAll("_", "").replace(/^./, (c) => c.toUpperCase());
export const pct = (p) => (p * 100).toFixed(2) + "%";
export function ranked(labels, probs) {
  return labels.map((key, i) => ({ key, p: probs[i] })).sort((a, b) => b.p - a.p);
}
export function bars(id, rows) {
  const root = el(id);
  root.replaceChildren();
  for (const { key, p } of rows) {
    const line = document.createElement("div"),
      track = document.createElement("div");
    const fill = document.createElement("div"),
      score = document.createElement("span");
    line.className = "line";
    line.textContent = label(key);
    score.textContent = p > 0 && p < 0.00005 ? "<0.01%" : pct(p);
    line.append(score);
    track.className = "track";
    fill.className = "fill";
    fill.style.width = p * 100 + "%";
    track.append(fill);
    root.append(line, track);
  }
}
