// What Mantissa.exe says while the server starts (src/main.rs: status()).
window.mantissaStatus = (line, detail, still) => {
  document.getElementById("status").textContent = line || "";
  document.getElementById("detail").textContent = detail || "";
  document.body.classList.toggle("still", !!still);
};
