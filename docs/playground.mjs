import { PROGRAM_SCHEMA } from "./motion-preview.mjs";
import { EXAMPLES } from "./playground-examples.mjs";
import { applyPreset, compilePreview, instructionsFor, ROBOTS } from "./robot-program.mjs";

const $ = (id) => document.getElementById(id);
const editor = $("program");
const status = $("program-status");
const aiStatus = $("ai-status");
const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)");
const endpoint = document.querySelector('meta[name="motion-api"]')?.content;
const robotSelect = $("robot-type");
const gestureSelect = $("gesture-example");
const preview = $("motion-preview");
const renderAvailability = $("render-availability");
const robotMediaName = { humanoid: "g1", tiago: "tiago", single_arm: "iiwa", stretch: "stretch", roomba: "roomba" };
let aiMode = null;
let busy = false;
let editVersion = 0;
let renderReady = false;
let rendering = false;
let renderedUrl;

function report(message, error = false) {
  status.textContent = message;
  status.classList.toggle("is-error", error);
}

async function render(source) {
  if (rendering || !renderReady) return;
  const robot = robotSelect.value;
  const requestedVersion = editVersion;
  let timeout;
  try {
    compilePreview(source, robot);
    rendering = true;
    $("render-program").disabled = true;
    report(`Rendering ${ROBOTS[robot].name} in MuJoCo…`);
    timeout = AbortSignal.timeout(68000);
    const response = await fetch("/api/render", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ robot, program: source }), signal: timeout,
    });
    if (!response.ok) {
      const { error } = await response.json();
      throw new Error(error);
    }
    const gif = await response.blob();
    if (requestedVersion !== editVersion) return;
    if (renderedUrl) URL.revokeObjectURL(renderedUrl);
    renderedUrl = URL.createObjectURL(gif);
    preview.src = renderedUrl;
    preview.hidden = false;
    preview.alt = `MuJoCo render of your program on ${ROBOTS[robot].name}`;
    $("preview-caption").textContent = `${ROBOTS[robot].name} · Your MuJoCo render`;
    report("Your MuJoCo render is ready.");
  } catch (error) {
    if (requestedVersion === editVersion) report(timeout?.aborted ? "Render timed out." : error.message, true);
  } finally {
    rendering = false;
    $("render-program").disabled = !renderReady;
  }
}

function setProgram(source, message) {
  compilePreview(source, robotSelect.value);
  editor.value = source;
  editVersion++;
  report(message);
}

function applyStyle(style) {
  try {
    const updated = applyPreset(editor.value, robotSelect.value, style);
    setProgram(updated, style === "angrier" ? "Applied a sharper motion preset." : "Increased speed and shortened pauses.");
    if (renderReady) render(updated);
  } catch (error) {
    report(error.message, true);
  }
}

async function author(request, previous = "") {
  if (busy) return;
  if (!aiMode) {
    report("AI is unavailable here. Try a released example or edit the Motion Program directly.", true);
    return;
  }
  const versionBeforeRequest = editVersion;
  const robot = robotSelect.value;
  busy = true;
  $("generate").disabled = true;
  $("revise").disabled = true;
  report(previous ? "Revising the Motion Program…" : "Generating a Motion Program…");
  try {
    let result;
    if (aiMode === "service") {
      const response = await fetch(endpoint, {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ request, previous, robot }),
        signal: AbortSignal.timeout(18000),
      });
      result = await response.json();
      if (!response.ok) throw new Error(result.error || "The generation service is unavailable.");
    } else {
      const session = await globalThis.LanguageModel.create({
        initialPrompts: [{ role: "system", content: instructionsFor(robot) }],
        signal: AbortSignal.timeout(30000),
        monitor(monitor) {
          monitor.addEventListener("downloadprogress", (event) => {
            report(`Preparing the browser’s model… ${Math.round(event.loaded * 100)}%`);
          });
        },
      });
      try {
        const output = await session.prompt(JSON.stringify({ request, previous }), {
          responseConstraint: PROGRAM_SCHEMA, signal: AbortSignal.timeout(30000),
        });
        result = JSON.parse(output);
      } finally {
        session.destroy();
      }
    }
    if (editVersion !== versionBeforeRequest) {
      report("The program changed during the request. Your current edit was kept.");
      return;
    }
    setProgram(result.program, previous ? "Revised the Motion Program." : "Generated a Motion Program.");
    if (renderReady) render(result.program);
  } catch (error) {
    report(error.name === "TimeoutError" ? "Generation timed out. The current program is still available." : error.message, true);
  } finally {
    busy = false;
    $("generate").disabled = !aiMode;
    $("revise").disabled = false;
  }
}

$("generate-form").addEventListener("submit", (event) => {
  event.preventDefault();
  const request = $("gesture-request").value.trim();
  if (request) author(request);
});
$("revise-form").addEventListener("submit", (event) => {
  event.preventDefault();
  const request = $("revision-request").value.trim();
  if (!request || busy) return;
  if (/^(?:make it )?(?:a little )?(?:faster|quicker)[.!]?$/i.test(request) || /^(?:좀\s*)?빨리(?:\s*해봐)?[.!]?$/.test(request)) {
    return applyStyle("faster");
  }
  if (/^(?:make it (?:look )?)?(?:angrier|sharper)[.!]?$/i.test(request) || /^(?:좀\s*)?화난\s*것처럼(?:\s*해봐)?[.!]?$/.test(request)) {
    return applyStyle("angrier");
  }
  try {
    compilePreview(editor.value, robotSelect.value);
    author(request, editor.value);
  } catch (error) {
    report(error.message, true);
  }
});
$("revise").disabled = false;
$("render-program").addEventListener("click", () => render(editor.value));
gestureSelect.replaceChildren();
for (const cue of EXAMPLES) {
  const option = document.createElement("option");
  option.value = cue.id;
  option.textContent = cue.label;
  gestureSelect.append(option);
}

function loadExample() {
  const cue = EXAMPLES.find((row) => row.id === gestureSelect.value);
  const robot = robotSelect.value;
  $("gesture-request").value = cue.meaning;
  setProgram(cue.programs[robot], "Example loaded.");
  if (renderedUrl) {
    URL.revokeObjectURL(renderedUrl);
    renderedUrl = undefined;
  }
  if (cue.id === "beckon_come_here") {
    preview.src = `assets/demos/${robotMediaName[robot]}-beckon_come_here.gif`;
    preview.alt = `Recorded ${ROBOTS[robot].name} Beckon in MuJoCo`;
    preview.hidden = false;
    $("preview-caption").textContent = `${ROBOTS[robot].name} · Recorded MuJoCo example`;
  } else {
    preview.hidden = true;
    $("preview-caption").textContent = `${ROBOTS[robot].name} · ${cue.label}`;
  }
}
robotSelect.addEventListener("change", loadExample);
gestureSelect.addEventListener("change", loadExample);
editor.addEventListener("input", () => { editVersion++; });
document.querySelectorAll("[data-style]").forEach((button) => {
  button.addEventListener("click", () => applyStyle(button.dataset.style));
});
loadExample();

async function checkRenderer() {
  if (!["localhost", "127.0.0.1"].includes(location.hostname)) {
    $("render-program").disabled = true;
    return;
  }
  try {
    const response = await fetch("/api/render/status", { signal: AbortSignal.timeout(2500) });
    if (response.ok && (await response.json()).renderer === "MuJoCo") {
      renderReady = true;
      $("render-program").disabled = false;
      renderAvailability.textContent = "Local MuJoCo renderer connected.";
    }
  } catch {
    // The static page can still load and edit examples.
  }
}
$("render-program").disabled = true;
checkRenderer();

async function configureAI() {
  try {
    if (endpoint) {
      aiMode = "service";
      aiStatus.textContent = "AI requests are sent to the configured Gemini service. Manual edits and presets stay in your browser.";
    } else if (globalThis.LanguageModel?.availability) {
      const available = await globalThis.LanguageModel.availability();
      if (["available", "downloadable", "downloading"].includes(available)) {
        aiMode = "local";
        aiStatus.textContent = available === "available"
          ? "Chrome’s on-device model is ready. AI requests stay on this device."
          : "Chrome’s on-device model may need a one-time download when you first generate.";
      }
    }
  } catch {
    // The editor and presets remain usable when browser AI is unavailable.
  }
  $("generate").disabled = !aiMode;
  if (!aiMode) aiStatus.textContent = "AI generation is unavailable in this browser. Try an example, edit the program, or request “faster” or “angrier.”";
}
configureAI();

const walkthrough = $("playground-walkthrough");
const walkthroughSteps = [...$("walkthrough-steps").children];
const walkthroughProgress = $("walkthrough-progress");
const walkthroughSpeed = $("walkthrough-speed");
const walkthroughRobot = $("walkthrough-robot");
const replayWalkthrough = $("replay-walkthrough");
const originalBeckon = EXAMPLES.find((cue) => cue.id === "beckon_come_here").programs.humanoid;
const fasterBeckon = applyPreset(originalBeckon, "humanoid", "faster");
const fasterSpeed = fasterBeckon.match(/spd=([\d.]+)/)?.[1];
let walkthroughFrame = 0;

function showWalkthrough(step, progress) {
  walkthroughProgress.value = progress;
  walkthroughSpeed.textContent = step === 0 ? "spd=3.5" : `spd=${fasterSpeed}`;
  walkthroughSteps.forEach((item, index) => {
    if (index === step) item.setAttribute("aria-current", "step");
    else item.removeAttribute("aria-current");
  });
  const clip = step === 2 ? "g1-beckon-faster.gif" : "g1-beckon_come_here.gif";
  if (!walkthroughRobot.getAttribute("src").endsWith(clip)) {
    walkthroughRobot.src = `assets/demos/${clip}`;
    walkthroughRobot.alt = step === 2 ? "Unitree G1 beckoning faster in MuJoCo" : "Original Unitree G1 Beckon in MuJoCo";
  }
}

function runWalkthrough() {
  cancelAnimationFrame(walkthroughFrame);
  if (reducedMotion.matches) {
    showWalkthrough(2, 1);
    return;
  }
  const complete = 7400;
  const start = performance.now();
  let previousStep = -1;
  function tick(now) {
    const elapsed = now - start;
    const step = elapsed < 2650 ? 0 : elapsed < 3900 ? 1 : 2;
    const progress = Math.min(1, elapsed / complete);
    if (step !== previousStep) {
      showWalkthrough(step, progress);
      previousStep = step;
    } else {
      walkthroughProgress.value = progress;
    }
    if (elapsed < complete) walkthroughFrame = requestAnimationFrame(tick);
  }
  walkthroughFrame = requestAnimationFrame(tick);
}

showWalkthrough(0, 0);
replayWalkthrough.hidden = false;
replayWalkthrough.addEventListener("click", runWalkthrough);
if (!reducedMotion.matches && "IntersectionObserver" in window) {
  const observer = new IntersectionObserver(([entry]) => {
    if (!entry.isIntersecting) return;
    observer.disconnect();
    runWalkthrough();
  }, { threshold: 0.45 });
  observer.observe(walkthrough);
}
reducedMotion.addEventListener("change", () => {
  if (reducedMotion.matches) cancelAnimationFrame(walkthroughFrame);
});
