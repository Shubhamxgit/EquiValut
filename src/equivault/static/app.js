const form = document.getElementById("audit-form");
const status = document.getElementById("status");
const results = document.getElementById("results");
const winnerName = document.getElementById("winner-name");
const winnerSummary = document.getElementById("winner-summary");
const techniqueCards = document.getElementById("technique-cards");
const rowCount = document.getElementById("row-count");
const columnCount = document.getElementById("column-count");
const minorityGroup = document.getElementById("minority-group");
const distributionBars = document.getElementById("distribution-bars");

function percent(value) {
  return `${Math.round((value || 0) * 100)}%`;
}

function metric(label, value, invert = false) {
  const safe = Number.isFinite(value) ? value : 0;
  const hue = invert ? 8 : 145;
  const width = Math.max(8, Math.round(safe * 100));
  return `
    <div class="metric">
      <div class="metric-row">
        <span>${label}</span>
        <strong>${percent(safe)}</strong>
      </div>
      <div class="meter">
        <span style="width:${width}%; background:hsl(${hue} 70% 46%);"></span>
      </div>
    </div>
  `;
}

function renderTechniqueCard(item) {
  return `
    <article class="technique-card">
      <div class="card-head">
        <h3>${item.technique}</h3>
        <span class="score-pill">${percent(item.recommendation_score)}</span>
      </div>
      ${metric("Privacy", item.privacy_score)}
      ${metric("Utility retention", item.utility_retention)}
      ${metric("Fairness composite", item.fairness_score)}
      ${metric("Equal opportunity gap", item.equal_opportunity_gap, true)}
      <p class="mini-label">Notes</p>
      <ul class="notes">
        ${item.notes.map((note) => `<li>${note}</li>`).join("")}
      </ul>
    </article>
  `;
}

function renderDistribution(distribution) {
  return Object.entries(distribution)
    .map(([label, value]) => `
      <div class="distribution-row">
        <span>${label}</span>
        <div class="meter">
          <span style="width:${Math.round(value * 100)}%;"></span>
        </div>
        <strong>${percent(value)}</strong>
      </div>
    `)
    .join("");
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  status.textContent = "Running baseline training, anonymization, and fairness evaluation...";
  status.className = "status";
  techniqueCards.innerHTML = "";
  distributionBars.innerHTML = "";
  results.classList.add("hidden");

  const data = new FormData(form);
  try {
    const response = await fetch("/api/audit", {
      method: "POST",
      body: data,
    });
    const payload = await response.json();
    if (!response.ok) {
      throw new Error(payload.detail || "Audit failed.");
    }

    winnerName.textContent = payload.recommendation.optimal_technique;
    winnerSummary.textContent = payload.recommendation.summary;
    techniqueCards.innerHTML = payload.techniques.map(renderTechniqueCard).join("");

    rowCount.textContent = payload.profile.row_count;
    columnCount.textContent = payload.profile.column_count;
    minorityGroup.textContent = payload.profile.minority_group;
    distributionBars.innerHTML = renderDistribution(payload.profile.protected_distribution);

    results.classList.remove("hidden");
    status.textContent = "Audit complete. The dashboard now shows the least harmful privacy technique for this dataset.";
  } catch (error) {
    status.textContent = error.message;
    status.className = "status error";
    results.classList.add("hidden");
  }
});
