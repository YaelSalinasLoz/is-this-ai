const get = id => document.getElementById(id);
let frame, selected, previewURL;
let generation = 0;

function clearPhoto() {
  generation++;
  frame?.remove();
  frame = undefined;
  selected = undefined;
  get("photo").removeAttribute("src");
  if (previewURL) URL.revokeObjectURL(previewURL);
  previewURL = undefined;
  get("file").value = "";
  get("active").hidden = true;
  get("picker").hidden = false;
  get("choose").focus();
}

async function analyze(file) {
  const run = ++generation;
  frame?.remove();
  selected = file;
  if (previewURL) URL.revokeObjectURL(previewURL);
  previewURL = undefined;
  get("photo").removeAttribute("src");
  get("photo").hidden = true;
  get("picker").hidden = true;
  get("active").hidden = false;
  get("retry").hidden = true;
  get("score-row").hidden = true;
  const bar = get("progress");
  bar.value = 0;
  bar.hidden = false;
  get("phase").textContent = "Analyzing the image";
  get("verdict").textContent = "Starting the detector";
  get("message").textContent = "The first analysis downloads about 250 MiB of model and engine files.";
  const engine = document.createElement("iframe");
  engine.hidden = true;
  frame = engine;
  try {
    if (file.size > 32 * 1024 * 1024) throw Error("Choose a photo of up to 32 MiB.");
    if (!file.size) throw Error("This file is empty. Choose another photo.");
    if (["image/jpeg","image/png","image/webp"].includes(file.type)) {
      previewURL = URL.createObjectURL(file);
      get("photo").src = previewURL;
      get("photo").hidden = false;
    }
    await new Promise((ok, fail) => {
      engine.onload = ok;
      engine.onerror = () => fail(Error("Could not start the analysis engine. Please retry."));
      engine.src = "./motor.html";
      document.body.append(engine);
    });
    if (run !== generation) return;
    const output = await engine.contentWindow.detectar(file, (step, label, ratio = 0) => {
      if (run !== generation) return;
      const value = Math.floor(step === 1 ? 5 : (step === 2 ? 10 : 55) + ratio * 40);
      if (value !== bar.value) bar.value = value;
      if (get("verdict").textContent !== label) get("verdict").textContent = label;
    });
    if (run !== generation) return;
    if (output.error) throw Error(output.error);
    const result = output.resultado;
    get("phase").textContent = "Our verdict";
    get("verdict").textContent = result.veredicto;
    get("message").textContent = result.lowConfidence ? "Low confidence" : "";
    get("score").textContent = result.puntaje.toLocaleString("en-US",{maximumFractionDigits:1})+"%";
    get("score-row").hidden = false;
  } catch (err) {
    if (run !== generation) return;
    get("phase").textContent = "Photo analysis";
    get("verdict").textContent = "Couldn’t analyze the photo";
    get("message").textContent = err.message;
    get("retry").hidden = false;
  } finally {
    engine.remove();
    if (run === generation) bar.hidden = true;
  }
}
get("choose").onclick = () => get("file").click();
get("file").onchange = e => { if (e.target.files[0]) analyze(e.target.files[0]); };
get("remove").onclick = clearPhoto;
get("retry").onclick = () => { if (selected) analyze(selected); };
const zone = get("picker");
zone.ondragover = e => { e.preventDefault(); zone.classList.add("over"); };
zone.ondragleave = () => zone.classList.remove("over");
zone.ondrop = e => {
  e.preventDefault(); zone.classList.remove("over");
  if (e.dataTransfer.files[0]) analyze(e.dataTransfer.files[0]);
};
const authors = get("authors").parentElement;
function showProfiles(show) {
  get("profiles").hidden = !show;
  get("authors").setAttribute("aria-expanded", String(show));
}
authors.onmouseenter = () => showProfiles(true);
authors.onmouseleave = () => { if (!authors.contains(document.activeElement)) showProfiles(false); };
get("authors").onclick = () => showProfiles(true);
authors.onfocusout = e => { if (!authors.contains(e.relatedTarget)) showProfiles(false); };
document.addEventListener("click", e => { if (!authors.contains(e.target)) showProfiles(false); });
document.addEventListener("keydown", e => {
  if (e.key === "Escape" && !get("profiles").hidden) {
    if (authors.contains(document.activeElement)) get("authors").focus();
    showProfiles(false);
  }
});

const helpButton = get("help-button");
const helpGroup = helpButton.parentElement;
let helpPinned = false;
function showHelp(open) {
  get("help-card").hidden = !open;
  helpButton.setAttribute("aria-expanded", String(open));
  if (!open) helpPinned = false;
}
helpGroup.addEventListener("pointerenter", event => {
  if (event.pointerType === "mouse") showHelp(true);
});
helpGroup.addEventListener("pointerleave", () => {
  if (!helpPinned && !helpButton.matches(":focus-visible")) showHelp(false);
});
helpButton.addEventListener("focus", () => showHelp(true));
helpButton.addEventListener("click", () => {
  helpPinned = !helpPinned;
  showHelp(helpPinned);
});
helpGroup.addEventListener("focusout", event => {
  if (!helpGroup.contains(event.relatedTarget)) showHelp(false);
});
document.addEventListener("pointerdown", event => {
  if (!helpGroup.contains(event.target)) showHelp(false);
});
document.addEventListener("keydown", event => {
  if (event.key === "Escape") showHelp(false);
});

const demoDialog = get("demo-dialog");
const demoVideo = get("demo-video");
const demoStatus = get("demo-status");
get("watch-demo").addEventListener("click", event => {
  if (!demoDialog.showModal || event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
  demoDialog.showModal();
  event.preventDefault();
  demoStatus.textContent = "Loading video…";
  if (demoVideo.error) demoVideo.load();
  demoVideo.play().catch(error => {
    if (!demoDialog.open || error.name === "AbortError") return;
    demoStatus.textContent = error.name === "NotAllowedError"
      ? "Press play to start."
      : "Video unavailable. Try the direct link.";
  });
});
demoVideo.addEventListener("playing", () => { demoStatus.textContent = ""; });
demoVideo.addEventListener("waiting", () => {
  if (demoDialog.open && !demoVideo.paused) demoStatus.textContent = "Loading video…";
});
demoVideo.addEventListener("error", () => {
  if (demoDialog.open) demoStatus.textContent = "Video unavailable. Try the direct link.";
});
get("close-demo").addEventListener("click", () => demoDialog.close());
demoDialog.addEventListener("click", event => {
  if (event.target !== demoDialog) return;
  const bounds = demoDialog.getBoundingClientRect();
  if (event.clientX < bounds.left || event.clientX > bounds.right ||
      event.clientY < bounds.top || event.clientY > bounds.bottom) demoDialog.close();
});
demoDialog.addEventListener("close", () => {
  demoVideo.pause();
  demoVideo.currentTime = 0;
});
