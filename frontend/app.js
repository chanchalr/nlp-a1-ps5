// Frontend logic: POST the text to /api/check and render results.
// TODO: render highlighted errors, candidate chips with ranking scores,
// accept/reject/select controls, and the original-vs-corrected panel.

const checkBtn = document.getElementById("check");
const input = document.getElementById("input");
const results = document.getElementById("results");

checkBtn.addEventListener("click", async () => {
  const resp = await fetch("/api/check", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text: input.value }),
  });
  const data = await resp.json();
  // TODO: render data.tokens and data.corrected_text.
  results.textContent = JSON.stringify(data, null, 2);
});
