const motion = matchMedia("(prefers-reduced-motion: reduce)");
const attributeStory = document.getElementById("attribute-story");
const venn = attributeStory.querySelector(".venn-board");
const video = document.getElementById("attribute-video");
const stageButtons = [...attributeStory.querySelectorAll("[data-attribute-step]")];
const examples = {
  point_you: ["Point at you", "Orientation", "An outward-facing pointing direction is the main cue."],
  facepalm: ["Facepalm", "Location", "The hand needs to meet the face."],
  stop_palm_out: ["Stop", "Orientation · Location", "An outward palm at chest height helps distinguish the signal."],
  air_quotes: ["Air quotes", "Orientation · Location · Movement", "Hand orientation, upper-body placement and repeated motion all contribute to this cue."],
  fist_pump: ["Fist pump", "Orientation · Movement", "A fist and a brief upward thrust work together."],
  rub_eye_tired: ["Rub an eye", "Location · Movement", "The hand moves repeatedly near the eye."],
  nod_yes: ["Nod yes", "Movement", "A vertical head rock carries the cue."],
};
const stageExample = [null, "point_you", "stop_palm_out", "air_quotes"];
let timers = [];
let attributeObserver;
let active = "air_quotes";

function selectExample(id, play) {
  const [name, attributes, description] = examples[id];
  if (active !== id) {
    video.pause();
    video.poster = `assets/attributes/${id}.webp`;
    video.src = `assets/attributes/${id}.mp4`;
    active = id;
  }
  document.getElementById("attribute-name").textContent = name;
  document.getElementById("attribute-label").textContent = attributes;
  document.getElementById("attribute-caption").textContent = description;
  video.setAttribute("aria-label", `${name} on Unitree G1 in MuJoCo`);
  venn.querySelectorAll("button").forEach((item) => item.setAttribute("aria-pressed", String(item.dataset.gesture === id)));
  if (play && !motion.matches) {
    video.currentTime = 0;
    video.play().catch(() => {});
  }
}

function showStep(step) {
  venn.dataset.step = step;
  for (const element of venn.querySelectorAll("[data-layer]")) {
    const visible = Number(element.dataset.layer) <= step;
    element.classList.toggle("layer-hidden", !visible);
    if (element instanceof HTMLButtonElement) {
      element.tabIndex = visible ? 0 : -1;
      element.setAttribute("aria-hidden", String(!visible));
    }
  }
  stageButtons.forEach((button) => button.setAttribute("aria-pressed", String(Number(button.dataset.attributeStep) === step)));
  selectExample(stageExample[step], false);
}

function interrupt() {
  timers.forEach(clearTimeout);
  timers = [];
  attributeObserver?.disconnect();
}
function replay() {
  interrupt();
  showStep(motion.matches ? 3 : 1);
  if (motion.matches) return;
  timers = [setTimeout(() => showStep(2), 1300), setTimeout(() => showStep(3), 2800)];
}
stageButtons.forEach((button) => button.addEventListener("click", () => {
  interrupt();
  showStep(Number(button.dataset.attributeStep));
}));
venn.querySelectorAll("[data-gesture]").forEach((button) => button.addEventListener("click", () => {
  interrupt();
  selectExample(button.dataset.gesture, !motion.matches);
}));
document.getElementById("replay-attributes").addEventListener("click", replay);
selectExample(active, false);
if ("IntersectionObserver" in window && !motion.matches) {
  showStep(1);
  attributeObserver = new IntersectionObserver(([entry]) => {
    if (entry.isIntersecting) replay();
  }, { threshold: 0.28 });
  attributeObserver.observe(venn);
}
motion.addEventListener("change", () => {
  if (motion.matches) { interrupt(); showStep(3); video.pause(); }
});

const bars = document.getElementById("recognition-bars");
for (const row of document.querySelectorAll("#recognition-values tbody tr")) {
  const [name, human, llm] = [...row.cells].map((cell) => cell.textContent);
  const item = document.createElement("li");
  const label = document.createElement("strong");
  label.textContent = name;
  const pairs = document.createElement("div");
  pairs.className = "recognition-pair";
  for (const [value, author] of [[human, "human"], [llm, "llm"]]) {
    const track = document.createElement("div");
    track.className = "recognition-track";
    const bar = document.createElement("span");
    bar.className = `recognition-bar ${author}`;
    bar.style.setProperty("--value", value);
    bar.textContent = value;
    bar.setAttribute("aria-label", `${author === "human" ? "Human" : "LLM"} ${value}`);
    track.append(bar);
    pairs.append(track);
  }
  item.append(label, pairs);
  bars.append(item);
}
const recognition = document.getElementById("recognition-story");
recognition.hidden = false;
if ("IntersectionObserver" in window && !motion.matches) {
  recognition.classList.add("bars-pending");
  const observer = new IntersectionObserver(([entry]) => {
    if (entry.isIntersecting) {
      recognition.classList.add("bars-visible");
      observer.disconnect();
    }
  }, { threshold: 0.17 });
  observer.observe(recognition);
}

for (const compare of document.querySelectorAll("[data-play-videos]")) {
  const group = compare.closest(".demo-panel, .failure-case");
  const clips = [...group.querySelectorAll("video")];
  const playing = () => clips.some((clip) => !clip.paused && !clip.ended);
  function updateCompare() {
    compare.textContent = playing() ? "Pause all" : compare.dataset.playVideos;
  }
  compare.hidden = false;
  compare.addEventListener("click", async () => {
    if (playing()) {
      clips.forEach((clip) => clip.pause());
    } else {
      await Promise.allSettled(clips.map((clip) => {
        clip.currentTime = 0;
        return clip.play();
      }));
    }
    updateCompare();
  });
  clips.forEach((clip) => ["play", "pause", "ended"].forEach((event) => clip.addEventListener(event, updateCompare)));
}
