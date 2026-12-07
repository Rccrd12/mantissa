// What Mantissa.exe says while Mantissa starts (src/main.rs: show_status): a line, a detail, still (no spinner), the
// end of Mantissa's output, Try again (when it stopped with an error) and Close the other Mantissa (busy: another one
// holds the folder).
window.mantissaStatus = (line, detail, still, tail, failed, busy) => {
  document.getElementById("status").textContent = line || "";
  document.getElementById("detail").textContent = detail || "";
  document.body.classList.toggle("still", !!still);
  document.body.classList.toggle("failed", !!failed);
  const t = document.getElementById("tail");
  t.textContent = tail || "";
  t.hidden = !tail;
  t.scrollTop = t.scrollHeight;
  document.getElementById("actions").hidden = !failed;
  document.getElementById("busy").hidden = !busy;
};
