import { adjustProgram, EXAMPLES, INSTRUCTIONS, parseProgram, PROGRAM_SCHEMA, trajectory } from "./motion-preview.mjs";

const $ = (id) => document.getElementById(id);
const editor = $("program");
const status = $("program-status");
const aiStatus = $("ai-status");
const scrubber = $("motion-scrubber");
const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)");
const endpoint = document.querySelector('meta[name="motion-api"]')?.content;
let aiMode = null;
let busy = false;
let frames = [];
let frameRequest = 0;
let project;

function report(message, error = false) {
  status.textContent = message;
  status.classList.toggle("is-error", error);
}

function seek(fraction) {
  const t = frames.at(-1).time * fraction;
  const next = frames.findIndex((frame) => frame.time >= t);
  const b = frames[next < 0 ? frames.length - 1 : next];
  const a = frames[Math.max(0, next - 1)];
  const ratio = b.time === a.time ? 1 : (t - a.time) / (b.time - a.time);
  const [x, y] = project(a.x + (b.x - a.x) * ratio, a.y + (b.y - a.y) * ratio);
  const yaw = a.yaw + (b.yaw - a.yaw) * ratio;
  $("motion-robot").setAttribute("transform", `translate(${x} ${y}) rotate(${-yaw})`);
}

function render(source, { play = true, updateEditor = false, message = "" } = {}) {
  try {
    const next = trajectory(parseProgram(source));
    cancelAnimationFrame(frameRequest);
    frames = next;
    const xs = frames.map((frame) => frame.x);
    const ys = frames.map((frame) => frame.y);
    const centerX = (Math.min(...xs) + Math.max(...xs)) / 2;
    const centerY = (Math.min(...ys) + Math.max(...ys)) / 2;
    const scale = Math.min(340 / Math.max(1, Math.max(...xs) - Math.min(...xs)), 220 / Math.max(0.7, Math.max(...ys) - Math.min(...ys)));
    project = (x, y) => [210 + (x - centerX) * scale, 150 - (y - centerY) * scale];
    const line = frames.map((point) => project(point.x, point.y).map((v) => v.toFixed(1)).join(","));
    $("motion-trail").setAttribute("d", "M" + line.join("L"));
    const [cx, cy] = project(0, 0);
    $("motion-start").setAttribute("cx", cx);
    $("motion-start").setAttribute("cy", cy);
    if (updateEditor) editor.value = source;
    scrubber.value = 0;
    seek(0);
    report(message || `Rendered ${frames.at(-1).time.toFixed(1)} seconds.`);
    if (!play || reducedMotion.matches) return true;
    const start = performance.now();
    const duration = frames.at(-1).time * 1000;
    function tick(now) {
      const fraction = Math.min(1, (now - start) / duration);
      scrubber.value = fraction * 1000;
      seek(fraction);
      if (fraction < 1) frameRequest = requestAnimationFrame(tick);
    }
    frameRequest = requestAnimationFrame(tick);
    return true;
  } catch (error) {
    report(error.message, true);
    return false;
  }
}

function applyStyle(style) {
  try {
    const updated = adjustProgram(parseProgram(editor.value), style);
    render(updated, { updateEditor: true, message: style === "angrier" ? "Applied a sharper motion preset." : "Increased speed and shortened pauses." });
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
  const sourceBeforeRequest = editor.value;
  busy = true;
  $("generate").disabled = true;
  $("revise").disabled = true;
  report(previous ? "Revising the Motion Program…" : "Generating a Motion Program…");
  try {
    let result;
    if (aiMode === "service") {
      const response = await fetch(endpoint, {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ request, previous }),
        signal: AbortSignal.timeout(18000),
      });
      result = await response.json();
      if (!response.ok) throw new Error(result.error || "The generation service is unavailable.");
    } else {
      const session = await globalThis.LanguageModel.create({
        initialPrompts: [{ role: "system", content: INSTRUCTIONS }],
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
    if (editor.value !== sourceBeforeRequest) {
      report("The program changed during the request. Your current edit was kept.");
      return;
    }
    render(result.program, {
      updateEditor: true, message: previous ? "Revised and rendered." : "Generated and rendered.",
    });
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
    parseProgram(editor.value);
    author(request, editor.value);
  } catch (error) {
    report(error.message, true);
  }
});
$("revise").disabled = false;
$("render-program").addEventListener("click", () => render(editor.value));
document.querySelectorAll("[data-example]").forEach((button) => {
  button.addEventListener("click", () => render(EXAMPLES[button.dataset.example], { updateEditor: true }));
});
document.querySelectorAll("[data-style]").forEach((button) => {
  button.addEventListener("click", () => applyStyle(button.dataset.style));
});
scrubber.addEventListener("input", () => {
  cancelAnimationFrame(frameRequest);
  seek(Number(scrubber.value) / 1000);
});
reducedMotion.addEventListener("change", () => { if (reducedMotion.matches) cancelAnimationFrame(frameRequest); });
render(editor.value, { play: false });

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
