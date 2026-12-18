(() => {
  const motion = matchMedia("(prefers-reduced-motion: reduce)");
  const stage = document.getElementById("hero-stage");
  const venn = document.querySelector(".venn-board");
  const replay = document.getElementById("replay-attributes");
  const original = document.getElementById("attribute-original");
  const variant = document.getElementById("attribute-variant");
  const examples = {
    point_you: ["Point at you", "Orientation", "The hand points toward the addressee in both clips. The variant lifts and extends the hand before holding.", "Mid-height point and hold", "Lift and extend, then hold"],
    stop_palm_out: ["Stop", "Orientation · Location", "Both clips show the palm forward at chest height. The variant adds a short forward press before holding.", "Present and hold", "Press forward, then hold"],
    facepalm: ["Facepalm", "Location", "Both bring the hand to the face. The variant changes the approach angle and removes the head drop.", "Hand at face with head drop", "Hand at face with a steadier head"],
    air_quotes: ["Air quotes", "Orientation · Location · Movement", "Both hands stay high and forward, palms down, with two repeated strokes. Only the tempo changes.", "Original tempo", "Same cues, slower tempo"],
    fist_pump: ["Fist pump", "Orientation · Movement", "The upward orientation and sharp lift stay the same. The variant starts lower.", "Higher starting position", "Lower starting position"],
    rub_eye_tired: ["Rub an eye", "Location · Movement", "The circular motion stays near the eye. The variant changes the gripper angle.", "Vertical gripper", "Angled gripper"],
    nod_yes: ["Nod yes", "Movement", "Both use three vertical head rocks. The variant starts from a turned head and lower torso.", "Centered head and upright torso", "Turned head and lower torso"],
  };
  const cueButtons = [...venn.querySelectorAll("[data-gesture]")];
  const elements = [...venn.querySelectorAll("[data-layer]")];
  const stagedExamples = ["point_you", "stop_palm_out", "air_quotes"];
  let timers = [];
  let observer;
  let activeCue = "air_quotes";

  function selectExample(id) {
    const [name, attributes, description, originalText, variantText] = examples[id];
    document.getElementById("attribute-name").textContent = name;
    document.getElementById("attribute-label").textContent = attributes;
    document.getElementById("attribute-caption").textContent = description;
    document.getElementById("attribute-original-caption").textContent = originalText;
    document.getElementById("attribute-variant-caption").textContent = variantText;
    original.alt = `${name} on G1, original`;
    variant.alt = `${name} on G1, variation`;
    if (activeCue !== id) {
      original.src = `assets/attributes/${id}.gif`;
      variant.src = `assets/attributes/${id}-variant.gif`;
      activeCue = id;
    }
    for (const button of cueButtons) button.setAttribute("aria-pressed", String(button.dataset.gesture === id));
  }

  function showStep(step) {
    venn.dataset.step = step;
    for (const element of elements) {
      const visible = Number(element.dataset.layer) <= step;
      element.classList.toggle("layer-hidden", !visible);
      if (element instanceof HTMLButtonElement) {
        element.tabIndex = visible ? 0 : -1;
        element.setAttribute("aria-hidden", String(!visible));
      }
    }
  }

  function interrupt() {
    timers.forEach(clearTimeout);
    timers = [];
    observer?.disconnect();
  }

  function appear() {
    interrupt();
    if (motion.matches) {
      showStep(3);
      selectExample("air_quotes");
      return;
    }
    showStep(0);
    timers = stagedExamples.map((id, index) => setTimeout(() => {
      showStep(index + 1);
      selectExample(id);
    }, 140 + 1500 * index));
  }

  for (const button of cueButtons) {
    button.addEventListener("click", () => {
      interrupt();
      showStep(3);
      selectExample(button.dataset.gesture);
    });
  }

  replay.hidden = false;
  replay.addEventListener("click", appear);
  selectExample(activeCue);
  if (!motion.matches && "IntersectionObserver" in window) {
    showStep(0);
    observer = new IntersectionObserver(([entry]) => {
      if (entry.isIntersecting) appear();
    }, { threshold: 0.35 });
    observer.observe(venn);
    const chart = document.getElementById("recognition-plot");
    const chartObserver = new IntersectionObserver(([entry]) => {
      if (!entry.isIntersecting) return;
      chart.classList.add("plot-playing");
      chartObserver.disconnect();
    }, { threshold: 0.28 });
    chartObserver.observe(chart);
    const heroObserver = new IntersectionObserver(([entry]) => {
      if (!entry.isIntersecting) return;
      stage.classList.add("is-playing");
      heroObserver.disconnect();
    }, { threshold: 0.2 });
    heroObserver.observe(stage);
  }
  motion.addEventListener("change", () => {
    if (motion.matches) {
      interrupt();
      showStep(3);
    }
  });
})();
