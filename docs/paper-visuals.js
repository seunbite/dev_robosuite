(() => {
  const motion = matchMedia("(prefers-reduced-motion: reduce)");
  const stage = document.getElementById("hero-stage");
  const venn = document.querySelector(".venn-board");
  const replay = document.getElementById("replay-attributes");
  const elements = [...document.querySelectorAll("#attribute-story [data-layer]")];
  let timers = [];
  let observer;

  function showStep(step) {
    venn.dataset.step = step;
    for (const element of elements) {
      const visible = Number(element.dataset.layer) <= step;
      element.classList.toggle("layer-hidden", !visible);
      if (element instanceof HTMLAnchorElement) {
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
      return;
    }
    showStep(0);
    timers = [1, 2, 3].map((step) => setTimeout(() => showStep(step), 160 + (step - 1) * 660));
  }

  replay.hidden = false;
  replay.addEventListener("click", appear);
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
