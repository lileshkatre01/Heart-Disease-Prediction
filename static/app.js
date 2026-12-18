const form = document.getElementById("predictForm");
const resetBtn = document.getElementById("resetBtn");
const errorEl = document.getElementById("formError");

// Tab switching
document.querySelectorAll(".tab-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById(`tab-${btn.dataset.tab}`).classList.add("active");
  });
});

function showError(message) {
  errorEl.textContent = message;
  errorEl.style.display = "block";
}

function clearError() {
  errorEl.textContent = "";
  errorEl.style.display = "none";
}

function getFormPayload() {
  return {
    Age: parseInt(document.getElementById("Age").value, 10),
    Sex: document.getElementById("Sex").value,
    ChestPainType: document.getElementById("ChestPainType").value,
    RestingBP: parseFloat(document.getElementById("RestingBP").value),
    Cholesterol: parseFloat(document.getElementById("Cholesterol").value),
    FastingBS: parseInt(document.getElementById("FastingBS").value, 10),
    RestingECG: document.getElementById("RestingECG").value,
    MaxHR: parseInt(document.getElementById("MaxHR").value, 10),
    ExerciseAngina: document.getElementById("ExerciseAngina").value,
    Oldpeak: parseFloat(document.getElementById("Oldpeak").value),
    ST_Slope: document.getElementById("ST_Slope").value,
  };
}

async function runPrediction(e) {
  if (e) e.preventDefault();
  clearError();

  const payload = getFormPayload();
  if ([payload.Age, payload.RestingBP, payload.Cholesterol, payload.MaxHR, payload.Oldpeak].some(Number.isNaN)) {
    showError("Please enter valid numeric values for all clinical measurements.");
    return;
  }

  const btn = document.getElementById("submitBtn");
  btn.textContent = "Predicting...";
  btn.disabled = true;

  try {
    const res = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });

    if (!res.ok) {
      let detail = "Please verify your input values and try again.";
      try {
        const errBody = await res.json();
        if (Array.isArray(errBody.detail) && errBody.detail[0]?.msg) {
          detail = errBody.detail[0].msg;
        }
      } catch (_) {}
      throw new Error(detail);
    }

    const data = await res.json();
    renderResult(data, payload);
  } catch (err) {
    showError(err.message || "Could not get prediction from the server.");
    console.error(err);
  } finally {
    btn.textContent = "Predict Heart Disease";
    btn.disabled = false;
  }
}

function renderResult(data, payload) {
  document.getElementById("resultEmpty").style.display = "none";
  document.getElementById("resultBody").style.display = "block";

  const isRisk = data.prediction === 1;
  const banner = document.getElementById("resultBanner");
  banner.className = "result-banner " + (isRisk ? "risk" : "safe");

  document.getElementById("resultClassTag").textContent = `Prediction: Class ${data.prediction}`;
  document.getElementById("resultTitle").textContent = data.label;

  const pct = data.disease_probability_pct;
  document.getElementById("probValue").textContent = `${pct}%`;

  const fill = document.getElementById("probFill");
  fill.className = "prob-fill " + (isRisk ? "risk" : "safe");
  fill.style.width = `${pct}%`;

  const noteEl = document.getElementById("imputeNote");
  const notes = [];
  if (data.preprocessing.cholesterol_imputed) {
    notes.push(`Cholesterol = 0 was replaced with dataset mean (${data.preprocessing.effective_cholesterol} mg/dl).`);
  }
  if (data.preprocessing.bp_imputed) {
    notes.push(`RestingBP = 0 was replaced with dataset mean (${data.preprocessing.effective_bp} mm Hg).`);
  }
  if (notes.length > 0) {
    noteEl.style.display = "block";
    noteEl.textContent = notes.join(" ");
  } else {
    noteEl.style.display = "none";
  }

  const summaryItems = [
    ["Age", `${payload.Age} yrs`],
    ["Sex", payload.Sex],
    ["RestingBP", `${data.preprocessing.effective_bp} mm Hg`],
    ["Cholesterol", `${data.preprocessing.effective_cholesterol} mg/dl`],
    ["FastingBS", payload.FastingBS === 1 ? "> 120 mg/dl" : "≤ 120 mg/dl"],
    ["MaxHR", `${payload.MaxHR} bpm`],
    ["ChestPain", payload.ChestPainType],
    ["RestingECG", payload.RestingECG],
    ["Ex. Angina", payload.ExerciseAngina],
    ["Oldpeak", payload.Oldpeak],
    ["ST_Slope", payload.ST_Slope],
  ];

  document.getElementById("inputSummary").innerHTML = summaryItems
    .map(([k, v]) => `<div class="summary-item"><span>${k}</span><strong>${v}</strong></div>`)
    .join("");
}

form.addEventListener("submit", runPrediction);

resetBtn.addEventListener("click", () => {
  form.reset();
  clearError();
  document.getElementById("resultEmpty").style.display = "block";
  document.getElementById("resultBody").style.display = "none";
});

async function loadNotebookSummary() {
  try {
    const res = await fetch("/api/metadata");
    if (!res.ok) return;
    const data = await res.json();
    const s = data.dataset_summary;

    document.getElementById("statsRow").innerHTML = [
      ["Dataset Rows", s.rows],
      ["Original Columns", s.original_columns],
      ["Encoded Features", s.encoded_features],
      ["Zero Cholesterol Fixed", s.zero_cholesterol_imputed],
      ["KNN Accuracy", "86.41%"],
    ]
      .map(
        ([label, val]) => `
      <div class="stat-card">
        <span>${label}</span>
        <strong>${val}</strong>
      </div>`
      )
      .join("");

    document.getElementById("benchBody").innerHTML = data.benchmarks
      .map(
        (b) => `
      <tr class="${b.selected ? "selected-row" : ""}">
        <td>
          ${b.model}
          ${b.selected ? '<span class="badge-selected">Used in App</span>' : ""}
        </td>
        <td>${(b.accuracy * 100).toFixed(2)}%</td>
        <td>${(b.f1_score * 100).toFixed(2)}%</td>
      </tr>`
      )
      .join("");
  } catch (err) {
    console.error("Failed to load model insights:", err);
  }
}

loadNotebookSummary();
