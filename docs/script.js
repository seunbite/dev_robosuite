const motionPreference = window.matchMedia("(prefers-reduced-motion: reduce)");
const stage = document.getElementById("hero-stage");
const sequenceButton = document.getElementById("play-sequence");
const heroVideos = [...stage.querySelectorAll("video")];
let sequence = null;

function stopSequence(run) {
  if (sequence !== run) return;
  sequence = null;
  run.timers.forEach(window.clearTimeout);
  stage.classList.remove("is-playing");
  heroVideos.forEach((video) => {
    video.pause();
    video.removeEventListener("ended", run.onEnded);
  });
  sequenceButton.textContent = "Replay sequence";
}

function startSequence() {
  const run = { timers: [], remaining: heroVideos.length };
  run.onEnded = () => {
    if (--run.remaining === 0) stopSequence(run);
  };
  sequence = run;
  const animate = !motionPreference.matches;
  stage.classList.toggle("is-playing", animate);
  sequenceButton.textContent = "Pause sequence";

  heroVideos.forEach((video, index) => {
    video.currentTime = 0;
    video.addEventListener("ended", run.onEnded, { once: true });
    run.timers.push(window.setTimeout(() => {
      if (sequence !== run) return;
      video.play().catch(() => {
        if (sequence !== run) return;
        video.removeEventListener("ended", run.onEnded);
        run.onEnded();
      });
    }, animate ? 1050 + index * 160 : 0));
  });
}

sequenceButton.hidden = false;
sequenceButton.addEventListener("click", () => {
  if (sequence) stopSequence(sequence);
  else startSequence();
});
document.addEventListener("visibilitychange", () => {
  if (document.hidden && sequence) stopSequence(sequence);
});
motionPreference.addEventListener("change", () => {
  if (motionPreference.matches && sequence) stopSequence(sequence);
});

const demoSwitch = document.querySelector(".demo-switch");
const demoButtons = [...demoSwitch.querySelectorAll("[data-demo]")];

function selectDemo(id) {
  for (const button of demoButtons) {
    const panel = document.getElementById(button.dataset.demo);
    const selected = panel.id === id;
    button.setAttribute("aria-pressed", String(selected));
    panel.hidden = !selected;
    if (!selected) panel.querySelectorAll("video").forEach((video) => video.pause());
  }
}

demoButtons.forEach((button) => button.addEventListener("click", () => selectDemo(button.dataset.demo)));
selectDemo("beckon");
demoSwitch.hidden = false;

if (!motionPreference.matches && "IntersectionObserver" in window) {
  const reveal = (element) => {
    element.classList.add("reveal-visible");
    observer.unobserve(element);
  };
  const observer = new IntersectionObserver((entries) => {
    for (const entry of entries) {
      if (entry.isIntersecting) reveal(entry.target);
    }
  }, { threshold: 0, rootMargin: "0px 0px -6% 0px" });

  for (const element of document.querySelectorAll("[data-reveal]")) {
    if (element.getBoundingClientRect().top < window.innerHeight && !element.hidden) continue;
    element.classList.add("reveal-pending");
    element.addEventListener("focusin", () => reveal(element), { once: true });
    observer.observe(element);
  }
  motionPreference.addEventListener("change", () => {
    if (motionPreference.matches) {
      observer.disconnect();
      document.querySelectorAll(".reveal-pending").forEach((element) => element.classList.remove("reveal-pending"));
    }
  }, { once: true });

  const introObserver = new IntersectionObserver(([entry]) => {
    if (!entry.isIntersecting) return;
    introObserver.disconnect();
    if (!sequence && !motionPreference.matches && !document.hidden && sequenceButton.textContent === "Play sequence") {
      startSequence();
    }
  }, { threshold: 0.25 });
  introObserver.observe(stage);
}
