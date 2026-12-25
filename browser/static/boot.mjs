// Keep a working retry even if a runtime module cannot be fetched.
import("./lab.mjs").catch(() => {
  document.getElementById("failure").hidden = false;
  document.getElementById("status").textContent = "Model unavailable";
  document.getElementById("empty").textContent = "Try reloading the audio tools.";
  document.getElementById("reload").onclick = () => location.reload();
});
