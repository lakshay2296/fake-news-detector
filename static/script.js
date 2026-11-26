const titleInput = document.getElementById("title");
const textInput = document.getElementById("text");
const counter = document.getElementById("counter");
const checkBtn = document.getElementById("checkBtn");
const clearBtn = document.getElementById("clearBtn");
const sampleBtn = document.getElementById("sampleBtn");
const errorBox = document.getElementById("error");
const resultCard = document.getElementById("result");

function countWords() {
  const all = (titleInput.value + " " + textInput.value).trim();
  const n = all ? all.split(/\s+/).length : 0;
  counter.textContent = n + (n === 1 ? " word" : " words");
}

function showError(msg) {
  errorBox.textContent = msg;
  errorBox.hidden = !msg;
}

async function checkArticle() {
  showError("");
  checkBtn.disabled = true;
  checkBtn.textContent = "Checking...";
  try {
    const res = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ title: titleInput.value, text: textInput.value }),
    });
    const data = await res.json();
    if (!res.ok) {
      resultCard.hidden = true;
      showError(data.error || "Something went wrong.");
      return;
    }
    showResult(data);
  } catch (err) {
    showError("Could not reach the server. Is app.py running?");
  } finally {
    checkBtn.disabled = false;
    checkBtn.textContent = "Check article";
  }
}

function showResult(data) {
  const isReal = data.label === "REAL";
  const verdict = document.getElementById("verdict");
  verdict.className = "verdict " + (isReal ? "real" : "fake");
  document.getElementById("verdictLabel").textContent = isReal ? "LIKELY REAL" : "LIKELY FAKE";
  document.getElementById("verdictNote").textContent =
    "The model is " + data.confidence + "% confident.";
  document.getElementById("marker").style.left = data.prob_real + "%";
  document.getElementById("barText").textContent =
    "Probability of being real: " + data.prob_real + "% (analysed " + data.word_count + " words)";

  const chips = document.getElementById("chips");
  chips.innerHTML = "";
  data.words.forEach((w) => {
    const span = document.createElement("span");
    span.className = "chip " + w.leans;
    span.textContent = w.word;
    span.title = "weight " + w.weight;
    chips.appendChild(span);
  });

  resultCard.hidden = false;
  resultCard.scrollIntoView({ behavior: "smooth", block: "nearest" });
}

async function loadSample() {
  const res = await fetch("/api/sample");
  const data = await res.json();
  titleInput.value = data.title;
  textInput.value = data.text;
  countWords();
  resultCard.hidden = true;
  showError("");
}

function clearAll() {
  titleInput.value = "";
  textInput.value = "";
  countWords();
  resultCard.hidden = true;
  showError("");
}

titleInput.addEventListener("input", countWords);
textInput.addEventListener("input", countWords);
checkBtn.addEventListener("click", checkArticle);
clearBtn.addEventListener("click", clearAll);
sampleBtn.addEventListener("click", loadSample);
