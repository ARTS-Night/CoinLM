(() => {
  "use strict";
  const preference = window.matchMedia("(prefers-reduced-motion: reduce)");
  const button = document.querySelector(".motion-toggle");
  let paused = preference.matches;
  const setPaused = value => {
    paused = value;
    document.documentElement.classList.toggle("motion-paused", value);
    if (button) {
      button.setAttribute("aria-pressed", String(value));
      button.textContent = value ? "Resume motion" : "Pause motion";
    }
  };
  if (button && !preference.matches) {
    button.hidden = false;
    button.addEventListener("click", () => setPaused(!paused));
  }
  if (preference.matches || !("IntersectionObserver" in window)) return;
  const count = el => {
    const target = Number(el.dataset.count);
    if (!Number.isFinite(target)) return;
    const decimals = Number(el.dataset.decimals || 0);
    const suffix = el.dataset.suffix || "";
    const finalText = el.textContent;
    const start = performance.now();
    const frame = now => {
      if (paused || preference.matches) { el.textContent = finalText; return; }
      const progress = Math.min((now-start)/650,1);
      el.textContent = (target*(1-(1-progress)**3)).toLocaleString("en-US", {minimumFractionDigits:decimals,maximumFractionDigits:decimals}) + suffix;
      if (progress < 1) requestAnimationFrame(frame); else el.textContent = finalText;
    };
    requestAnimationFrame(frame);
  };
  const observer = new IntersectionObserver(entries => {
    for (const entry of entries) {
      if (!entry.isIntersecting) continue;
      observer.unobserve(entry.target);
      if (paused || preference.matches) continue;
      if (entry.target.hasAttribute("data-count")) count(entry.target);
      else entry.target.classList.add("animate");
    }
  }, { threshold:0.08 });
  document.querySelectorAll("[data-count],[data-reveal]").forEach(el=>observer.observe(el));
})();
