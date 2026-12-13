// videoto3d.krisgarg.in: small progressive enhancements. Every page works without this file.
(() => {
  // Copy buttons on code blocks.
  for (const pre of document.querySelectorAll("pre")) {
    const btn = document.createElement("button");
    btn.className = "copy";
    btn.type = "button";
    btn.textContent = "Copy";
    btn.addEventListener("click", async () => {
      const text = pre.querySelector("code")?.innerText ?? pre.innerText;
      try { await navigator.clipboard.writeText(text.trim()); btn.textContent = "Copied"; }
      catch { btn.textContent = "Select and copy"; }
      setTimeout(() => (btn.textContent = "Copy"), 1600);
    });
    pre.appendChild(btn);
  }

  // Demo page: chapter buttons, ?t= deep links (the URLs in the Clip markup), active chapter.
  const video = document.querySelector("video[data-chapters]");
  if (video) {
    const buttons = [...document.querySelectorAll("[data-seek]")];
    const seek = (t, play) => {
      video.currentTime = t;
      if (play) video.play().catch(() => {});
      video.scrollIntoView({ block: "center" });
    };
    for (const b of buttons) b.addEventListener("click", () => {
      const t = Number(b.dataset.seek);
      seek(t, true);
      history.replaceState(null, "", t ? `?t=${t}` : location.pathname);
    });
    const t = Number(new URLSearchParams(location.search).get("t"));
    if (t > 0) {
      const go = () => seek(t, false);
      video.readyState >= 1 ? go() : video.addEventListener("loadedmetadata", go, { once: true });
      video.preload = "auto";
    }
    video.addEventListener("timeupdate", () => {
      let on = null;
      for (const b of buttons) if (b.tagName === "BUTTON" && Number(b.dataset.seek) <= video.currentTime + 0.25) on = b;
      for (const b of buttons) b.classList.toggle("on", b === on);
    });
  }

  // Real-or-rendered rounds.
  const rounds = [...document.querySelectorAll(".round[data-real]")];
  const scoreEl = document.querySelector("[data-score]");
  let answered = 0, right = 0;
  for (const r of rounds) {
    const verdict = r.querySelector(".verdict");
    for (const b of r.querySelectorAll("button[data-pick]")) {
      b.addEventListener("click", () => {
        const ok = b.dataset.pick === r.dataset.real;
        answered += 1; right += ok ? 1 : 0;
        for (const x of r.querySelectorAll("button[data-pick]")) x.disabled = true;
        verdict.hidden = false;
        verdict.innerHTML = (ok ? '<b class="right">Right.</b> ' : '<b class="wrong">Not this time.</b> ') + verdict.dataset.answer;
        if (scoreEl) scoreEl.textContent = `${right} / ${answered}` + (answered === rounds.length ? ` · ${rounds.length} done` : "");
      });
    }
  }
})();
