// Frontend: send text to /api/check, render highlighted errors with ranked
// candidates, and let the user accept/reject/select corrections. The corrected
// text updates live from the user's choices.

const els = {
  input: document.getElementById("input"),
  check: document.getElementById("check"),
  enableKg: document.getElementById("enableKg"),
  status: document.getElementById("status"),
  output: document.getElementById("output"),
  annotated: document.getElementById("annotated"),
  corrected: document.getElementById("corrected"),
  copy: document.getElementById("copy"),
  popover: document.getElementById("popover"),
};

let state = null; // { original_text, tokens, choices: {tokenIdx: chosenText} }

els.check.addEventListener("click", runCheck);
els.copy.addEventListener("click", () => navigator.clipboard.writeText(correctedText()));
document.addEventListener("click", (e) => {
  if (!els.popover.contains(e.target) && !e.target.classList.contains("err")) hidePopover();
});

async function runCheck() {
  const text = els.input.value;
  els.check.disabled = true;
  els.status.textContent = "Checking...";
  try {
    const resp = await fetch("/api/check", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text, enable_kg: els.enableKg.checked }),
    });
    const data = await resp.json();
    // Seed each error's choice with the engine's suggestion.
    const choices = {};
    data.tokens.forEach((t, i) => {
      if (t.is_error) choices[i] = t.suggestion;
    });
    state = { ...data, choices };
    render();
    els.output.hidden = false;
    const n = data.tokens.filter((t) => t.is_error).length;
    els.status.textContent = `${n} potential error${n === 1 ? "" : "s"} found.`;
  } catch (err) {
    els.status.textContent = "Error contacting server.";
    console.error(err);
  } finally {
    els.check.disabled = false;
  }
}

function render() {
  renderAnnotated();
  els.corrected.textContent = correctedText();
}

// Rebuild the annotated view from original_text + token spans.
function renderAnnotated() {
  const text = state.original_text;
  els.annotated.innerHTML = "";
  let last = 0;
  state.tokens.forEach((tok, i) => {
    if (!tok.is_error) return;
    els.annotated.appendChild(document.createTextNode(text.slice(last, tok.start)));
    const span = document.createElement("span");
    const chosen = state.choices[i];
    const resolved = chosen !== tok.original;
    span.className = `err ${tok.error_type}${resolved ? " resolved" : ""}`;
    span.textContent = resolved ? chosen : tok.original;
    span.dataset.idx = i;
    span.addEventListener("click", (e) => showPopover(e, i));
    els.annotated.appendChild(span);
    last = tok.end;
  });
  els.annotated.appendChild(document.createTextNode(text.slice(last)));
}

// Stitch the corrected text from the current choices.
function correctedText() {
  const text = state.original_text;
  let out = "";
  let last = 0;
  state.tokens.forEach((tok, i) => {
    if (!tok.is_error) return;
    out += text.slice(last, tok.start) + (state.choices[i] ?? tok.original);
    last = tok.end;
  });
  return out + text.slice(last);
}

function showPopover(e, idx) {
  e.stopPropagation();
  const tok = state.tokens[idx];
  const pop = els.popover;
  pop.innerHTML = "";

  const title = document.createElement("div");
  title.className = "title";
  title.textContent = `"${tok.original}" — ${tok.error_type.replace("_", "-")} error · ranked candidates`;
  pop.appendChild(title);

  const maxScore = Math.max(...tok.candidates.map((c) => c.final_score), 0.0001);
  tok.candidates
    .filter((c) => c.text.toLowerCase() !== tok.original.toLowerCase())
    .slice(0, 6)
    .forEach((c) => {
      const row = document.createElement("div");
      row.className = "cand";
      row.innerHTML = `
        <span class="word">${c.text}</span>
        <span class="score">${c.final_score.toFixed(3)}
          <span class="bar" style="width:${Math.round((c.final_score / maxScore) * 60)}px"></span>
        </span>`;
      row.title = `lexical ${c.lexical_score.toFixed(3)} · context ${c.context_score.toFixed(2)}` +
        (c.kg_score ? ` · kg ${c.kg_score.toFixed(2)}` : "");
      row.addEventListener("click", () => { choose(idx, c.text); hidePopover(); });
      pop.appendChild(row);
    });

  const actions = document.createElement("div");
  actions.className = "actions";
  const accept = document.createElement("button");
  accept.textContent = "Accept top";
  accept.addEventListener("click", () => { choose(idx, tok.suggestion); hidePopover(); });
  const keep = document.createElement("button");
  keep.className = "keep";
  keep.textContent = "Reject (keep original)";
  keep.addEventListener("click", () => { choose(idx, tok.original); hidePopover(); });
  actions.append(accept, keep);
  pop.appendChild(actions);

  const rect = e.target.getBoundingClientRect();
  pop.style.top = `${rect.bottom + window.scrollY + 6}px`;
  pop.style.left = `${rect.left + window.scrollX}px`;
  pop.hidden = false;
}

function choose(idx, text) {
  state.choices[idx] = text;
  render();
}

function hidePopover() { els.popover.hidden = true; }
