// Frontend logic: calls the FastAPI endpoints and fills the page with the results.

// ---------- Helpers ----------
async function getJson(url, options) {
    const response = await fetch(url, options);
    const data = await response.json();
    if (!response.ok) {
        throw new Error(data.detail || "Request failed");
    }
    return data;
}

function formatValue(value) {
    if (value === null || value === undefined) return "";
    if (typeof value === "boolean") return value ? "Yes" : "No";
    // Decimals: at most 4 digits, without trailing zeros (93.5500 -> 93.55)
    if (typeof value === "number" && !Number.isInteger(value)) return Number(value.toFixed(4)).toString();
    // Dates: 2026-12-01T20:46:38.47+03:00 -> 2026-12-01 20:46
    if (typeof value === "string" && /^\d{4}-\d{2}-\d{2}T/.test(value)) return value.slice(0, 16).replace("T", " ");
    return value;
}

// Build an HTML table from a list of objects
function fillTable(tableId, rows) {
    const table = document.getElementById(tableId);
    if (rows.length === 0) {
        table.innerHTML = "<tr><td>No data</td></tr>";
        return;
    }
    const columns = Object.keys(rows[0]);
    const header = "<tr>" + columns.map(c => `<th>${c}</th>`).join("") + "</tr>";
    const body = rows.map(row =>
        "<tr>" + columns.map(c => `<td>${formatValue(row[c])}</td>`).join("") + "</tr>"
    ).join("");
    table.innerHTML = header + body;
}

// ---------- Tabs ----------
document.querySelectorAll(".tab").forEach(button => {
    button.addEventListener("click", () => {
        document.querySelectorAll(".tab").forEach(b => b.classList.remove("active"));
        document.querySelectorAll(".panel").forEach(p => p.classList.remove("active"));
        button.classList.add("active");
        document.getElementById(button.dataset.tab).classList.add("active");
    });
});

// ---------- Tab 1: model performance ----------
async function loadModelRuns() {
    const runs = await getJson("/api/model-runs");
    const best = runs.find(r => r.is_best);
    document.getElementById("best-model-title").textContent =
        `Best model: ${best.model_name} (run #${best.run_id})`;

    const metrics = ["accuracy", "precision", "recall", "f1_score", "roc_auc"];
    document.getElementById("metric-cards").innerHTML = metrics.map(m => `
    <div class="card">
      <div class="label">${m.replace("_", " ")}</div>
      <div class="value">${Number(best[m]).toFixed(3)}</div>
    </div>`).join("");

    fillTable("runs-table", runs);
}

// ---------- Tab 2: predictions ----------
async function loadRiskChart() {
    const summary = await getJson("/api/risk-summary");
    const order = ["LOW", "MEDIUM", "HIGH"];
    summary.sort((a, b) => order.indexOf(a.risk_level) - order.indexOf(b.risk_level));
    const max = Math.max(...summary.map(s => s.customers));

    document.getElementById("risk-chart").innerHTML = summary.map(s => `
    <div class="row">
      <span class="name">${s.risk_level}</span>
      <div class="bar" style="width: ${(s.customers / max) * 70}%"></div>
      <span>${s.customers}</span>
    </div>`).join("");
}

async function loadPredictions() {
    const risk = document.getElementById("risk-select").value;
    const rows = await getJson(`/api/predictions?risk=${risk}&limit=100`);
    fillTable("predictions-table", rows);
}

document.getElementById("risk-select").addEventListener("change", loadPredictions);

// ---------- Tab 3: customer lookup ----------
document.getElementById("lookup-form").addEventListener("submit", async event => {
    event.preventDefault();
    const id = document.getElementById("customer-id").value.trim();
    const error = document.getElementById("lookup-error");
    error.textContent = "";
    try {
        const data = await getJson(`/api/customers/${encodeURIComponent(id)}`);
        const rows = Object.entries(data.customer).map(([field, value]) => ({ field, value }));
        fillTable("customer-table", rows);
        fillTable("history-table", data.history);
    } catch (e) {
        error.textContent = e.message;
        fillTable("customer-table", []);
        fillTable("history-table", []);
    }
});

// ---------- Tab 4: new customer ----------
async function loadOptions() {
    const options = await getJson("/api/options");
    document.getElementById("contract-select").innerHTML =
        options.contract_types.map(o => `<option>${o}</option>`).join("");
    document.getElementById("payment-select").innerHTML =
        options.payment_methods.map(o => `<option>${o}</option>`).join("");
}

document.getElementById("new-customer-form").addEventListener("submit", async event => {
    event.preventDefault();
    const form = new FormData(event.target);
    const customer = Object.fromEntries(form.entries());

    // Convert form text values to the types the API expects
    ["senior_citizen", "partner", "dependents", "paperless_billing", "phone_service"]
        .forEach(f => customer[f] = customer[f] === "true");
    customer.tenure_months = parseInt(customer.tenure_months);
    customer.monthly_charges = parseFloat(customer.monthly_charges);

    const box = document.getElementById("new-result");
    try {
        const result = await getJson("/api/customers", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(customer),
        });
        box.className = `result show ${result.risk_level}`;
        box.innerHTML = `Saved customer <b>${result.customer_id}</b>: churn probability
      <b>${(result.churn_probability * 100).toFixed(1)}%</b>, risk level
      <b>${result.risk_level}</b> (stored in <code>predictions</code>).`;
        loadRiskChart();
    } catch (e) {
        box.className = "result show HIGH";
        box.textContent = "Error: " + e.message;
    }
});

// ---------- Load everything when the page opens ----------
loadModelRuns();
loadRiskChart();
loadPredictions();
loadOptions();