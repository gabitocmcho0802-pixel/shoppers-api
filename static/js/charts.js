/* Dashboard Predictor de Compras Online — llamadas fetch a /api/* y Chart.js */

(function () {
  const chartInstances = {};

  const FRIENDLY_NAMES = {
    Administrative: "Páginas de cuenta/pago",
    Administrative_Duration: "Tiempo en cuenta/pago (s)",
    Informational: "Páginas informativas",
    Informational_Duration: "Tiempo en páginas info (s)",
    ProductRelated: "Páginas de productos vistas",
    ProductRelated_Duration: "Tiempo viendo productos (s)",
    BounceRates: "Tasa de rebote",
    ExitRates: "Tasa de salida",
    PageValues: "Valor promedio de páginas",
    SpecialDay: "Cercanía a fecha especial",
    Month: "Mes",
    OperatingSystems: "Sistema operativo",
    Browser: "Navegador",
    Region: "Región",
    TrafficType: "Origen del tráfico",
    VisitorType: "Tipo de visitante",
    Weekend: "Fin de semana",
    Revenue: "¿Compró?",
    Month_Jan: "Mes: Enero",
    Month_Feb: "Mes: Febrero",
    Month_Mar: "Mes: Marzo",
    Month_Apr: "Mes: Abril",
    Month_May: "Mes: Mayo",
    Month_June: "Mes: Junio",
    Month_Jul: "Mes: Julio",
    Month_Aug: "Mes: Agosto",
    Month_Sep: "Mes: Septiembre",
    Month_Oct: "Mes: Octubre",
    Month_Nov: "Mes: Noviembre",
    Month_Dec: "Mes: Diciembre",
    VisitorType_Returning_Visitor: "Visitante recurrente",
    VisitorType_New_Visitor: "Visitante nuevo",
    VisitorType_Other: "Otro tipo de visitante",
  };

  const FRIENDLY_VALUES = {
    Jan: "Enero",
    Feb: "Febrero",
    Mar: "Marzo",
    Apr: "Abril",
    May: "Mayo",
    June: "Junio",
    Jul: "Julio",
    Aug: "Agosto",
    Sep: "Septiembre",
    Oct: "Octubre",
    Nov: "Noviembre",
    Dec: "Diciembre",
    Returning_Visitor: "Visitante recurrente",
    New_Visitor: "Visitante nuevo",
    Other: "Otro",
    "FALSO (0)": "No",
    "VERDADERO (1)": "Sí",
    FALSO: "No",
    VERDADERO: "Sí",
    False: "No",
    True: "Sí",
  };

  function friendlyColumn(name) {
    return FRIENDLY_NAMES[name] || name;
  }

  function friendlyValue(val) {
    const str = String(val);
    return FRIENDLY_VALUES[str] !== undefined ? FRIENDLY_VALUES[str] : str;
  }

  function destroyChart(key) {
    if (chartInstances[key]) {
      chartInstances[key].destroy();
      delete chartInstances[key];
    }
  }

  function formatPct(value, decimals = 1) {
    if (value === null || value === undefined || Number.isNaN(value)) return "--";
    return `${(Number(value) * 100).toFixed(decimals)}%`;
  }

  function formatNum(value, decimals = 2) {
    if (value === null || value === undefined || Number.isNaN(value)) return "--";
    return Number(value).toFixed(decimals);
  }

  function formatDate(isoStr) {
    if (!isoStr) return "--";
    return new Date(isoStr).toLocaleString("es-PE", {
      dateStyle: "short",
      timeStyle: "short",
    });
  }

  async function apiFetch(url, options = {}) {
    const resp = await fetch(url, options);
    const data = await resp.json().catch(() => ({}));
    if (!resp.ok) {
      const msg = data.detail || JSON.stringify(data) || `Error HTTP ${resp.status}`;
      throw new Error(msg);
    }
    return data;
  }

  /* ============================================================
   * 1. RESUMEN (index.html)
   * ============================================================ */
  async function initSummaryPage() {
    const selector = document.getElementById("runSelector");
    const noRunsAlert = document.getElementById("noRunsAlert");
    const summaryContent = document.getElementById("summaryContent");

    try {
      const runsData = await apiFetch("/api/runs/");
      const runs = runsData.runs || [];

      if (!runs.length) {
        noRunsAlert.classList.remove("d-none");
        summaryContent.classList.add("d-none");
        return;
      }

      selector.innerHTML = runs
        .map(
          (r) =>
            `<option value="${r.id}">Entrenamiento #${r.id} · ${r.params.n_estimators} árboles · ${formatPct(r.accuracy)} aciertos</option>`
        )
        .join("");

      selector.addEventListener("change", () => loadRunDetails(selector.value));
      await loadRunDetails(runs[0].id);
    } catch (err) {
      noRunsAlert.textContent = `Error al cargar entrenamientos: ${err.message}`;
      noRunsAlert.classList.remove("d-none");
      summaryContent.classList.add("d-none");
    }
  }

  async function loadRunDetails(runId) {
    const [metrics, cm, importance] = await Promise.all([
      apiFetch(`/api/runs/${runId}/metrics/`),
      apiFetch(`/api/runs/${runId}/confusion-matrix/`),
      apiFetch(`/api/runs/${runId}/feature-importance/`),
    ]);

    const c0 = metrics.classes["Sin Compra (0)"] || {};
    const c1 = metrics.classes["Con Compra (1)"] || {};
    const macro = metrics.macro_avg || {};
    const weighted = metrics.weighted_avg || {};

    document.getElementById("kpiAccuracy").textContent = formatPct(metrics.accuracy, 2);
    document.getElementById("kpiSamples").textContent = `${metrics.test_samples.toLocaleString("es")} visitas evaluadas`;
    document.getElementById("kpiRocAuc").textContent = formatPct(metrics.roc_auc, 2);
    document.getElementById("kpiRecallBuy").textContent = formatPct(c1.recall, 2);
    document.getElementById("kpiF1Buy").textContent = formatPct(c1.f1, 2);
    document.getElementById("kpiMacroF1").textContent = `Promedio general: ${formatPct(macro.f1, 1)}`;

    const p = metrics.params;
    const depthLabel = p.max_depth ? `Profundidad máx. ${p.max_depth}` : "Profundidad automática";
    document.getElementById("runParamsBadge").textContent =
      `${p.n_estimators} árboles · ${Math.round(p.test_size * 100)}% prueba · ${depthLabel}`;

    const tbody = document.getElementById("classificationReportBody");
    const rows = [
      { name: "Sin Compra", ...c0 },
      { name: "Con Compra", ...c1, highlight: true },
      { name: "Promedio simple", ...macro, muted: true },
      { name: "Promedio ponderado", ...weighted, muted: true },
    ];
    tbody.innerHTML = rows
      .map(
        (r) => `
        <tr class="${r.highlight ? "table-warning fw-semibold" : r.muted ? "table-light" : ""}">
          <td>${r.name}</td>
          <td class="text-end">${formatPct(r.precision, 1)}</td>
          <td class="text-end">${formatPct(r.recall, 1)}</td>
          <td class="text-end">${formatPct(r.f1, 1)}</td>
          <td class="text-end">${(r.support ?? 0).toLocaleString("es")}</td>
        </tr>`
      )
      .join("");

    renderConfusionMatrix(cm);
    renderRocChart(metrics.roc_curve, metrics.roc_auc);
    renderFeatureImportanceChart(importance.features || []);
  }

  function renderConfusionMatrix(cm) {
    const total = cm.total || 1;
    const values = {
      TN: cm.tn,
      FP: cm.fp,
      FN: cm.fn,
      TP: cm.tp,
    };
    const maxVal = Math.max(cm.tn, cm.fp, cm.fn, cm.tp, 1);

    Object.entries(values).forEach(([key, val]) => {
      const countEl = document.getElementById(`cm${key}`);
      const cellEl = document.getElementById(`cm${key}Cell`);
      if (!countEl || !cellEl) return;
      countEl.textContent = Number(val).toLocaleString("es");

      const intensity = 0.12 + 0.72 * (val / maxVal);
      const isError = key === "FP" || key === "FN";
      if (isError) {
        cellEl.style.backgroundColor = `rgba(239, 68, 68, ${Math.min(0.65, intensity)})`;
        cellEl.style.color = intensity > 0.45 ? "#ffffff" : "#7f1d1d";
      } else {
        cellEl.style.backgroundColor = `rgba(29, 78, 216, ${intensity})`;
        cellEl.style.color = intensity > 0.45 ? "#ffffff" : "#1e3a8a";
      }
    });

    const pctAcc = (((cm.tn + cm.tp) / total) * 100).toFixed(2);
    document.getElementById("cmTotalText").textContent =
      `Total evaluado: ${total.toLocaleString("es")} visitas · Aciertos: ${(cm.tn + cm.tp).toLocaleString("es")} (${pctAcc}%)`;
  }

  function renderRocChart(rocCurve, rocAuc) {
    const badge = document.getElementById("rocBadge");
    badge.textContent = `Puntaje: ${formatPct(rocAuc, 2)}`;

    destroyChart("roc");
    const ctx = document.getElementById("rocChart");
    if (!ctx || !rocCurve || !rocCurve.fpr) return;

    const points = rocCurve.fpr.map((x, idx) => ({ x, y: rocCurve.tpr[idx] }));

    chartInstances.roc = new Chart(ctx, {
      type: "line",
      data: {
        datasets: [
          {
            label: `Nuestro modelo (${formatPct(rocAuc, 2)})`,
            data: points,
            borderColor: "#1d4ed8",
            backgroundColor: "rgba(29, 78, 216, 0.12)",
            fill: true,
            pointRadius: 0,
            borderWidth: 2.5,
            tension: 0.15,
          },
          {
            label: "Adivinar al azar (50%)",
            data: [
              { x: 0, y: 0 },
              { x: 1, y: 1 },
            ],
            borderColor: "#94a3b8",
            borderDash: [6, 6],
            pointRadius: 0,
            borderWidth: 1.5,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        scales: {
          x: {
            type: "linear",
            min: 0,
            max: 1,
            title: { display: true, text: "Proporción de falsas alarmas" },
          },
          y: {
            min: 0,
            max: 1,
            title: { display: true, text: "Proporción de compras detectadas" },
          },
        },
        plugins: {
          legend: { position: "bottom" },
        },
      },
    });
  }

  function renderFeatureImportanceChart(features) {
    destroyChart("importance");
    const ctx = document.getElementById("featureImportanceChart");
    if (!ctx) return;

    const top = features.slice(0, 12);
    chartInstances.importance = new Chart(ctx, {
      type: "bar",
      data: {
        labels: top.map((f) => friendlyColumn(f.feature)),
        datasets: [
          {
            label: "Peso en la decisión (%)",
            data: top.map((f) => Number((f.importance * 100).toFixed(2))),
            backgroundColor: top.map((_, idx) =>
              idx < 3 ? "rgba(29, 78, 216, 0.85)" : "rgba(59, 130, 246, 0.55)"
            ),
            borderRadius: 4,
          },
        ],
      },
      options: {
        indexAxis: "y",
        responsive: true,
        maintainAspectRatio: false,
        scales: {
          x: {
            beginAtZero: true,
            title: { display: true, text: "Peso en la decisión (%)" },
          },
        },
        plugins: {
          legend: { display: false },
        },
      },
    });
  }

  /* ============================================================
   * 2. DATOS (dataset.html)
   * ============================================================ */
  let currentDatasetPage = 1;
  let totalDatasetPages = 1;

  async function initDatasetPage() {
    await Promise.all([loadDatasetSummary(), loadDistribution("Month"), loadDatasetRows(1)]);

    const colSelect = document.getElementById("distributionColSelect");
    colSelect.addEventListener("change", () => loadDistribution(colSelect.value));

    document.getElementById("prevPageBtn").addEventListener("click", () => {
      if (currentDatasetPage > 1) loadDatasetRows(currentDatasetPage - 1);
    });
    document.getElementById("nextPageBtn").addEventListener("click", () => {
      if (currentDatasetPage < totalDatasetPages) loadDatasetRows(currentDatasetPage + 1);
    });

    const uploadForm = document.getElementById("uploadCsvForm");
    uploadForm.addEventListener("submit", async (e) => {
      e.preventDefault();
      const feedback = document.getElementById("uploadFeedback");
      feedback.innerHTML = `<span class="text-muted">Validando y cargando archivo...</span>`;
      try {
        const formData = new FormData(uploadForm);
        const res = await apiFetch("/api/dataset/upload/", { method: "POST", body: formData });
        feedback.innerHTML = `<span class="text-success fw-semibold">Archivo "${res.name}" activado (${res.rows_count.toLocaleString("es")} visitas).</span>`;
        uploadForm.reset();
        await Promise.all([loadDatasetSummary(), loadDistribution(colSelect.value), loadDatasetRows(1)]);
      } catch (err) {
        feedback.innerHTML = `<span class="text-danger">${err.message}</span>`;
      }
    });
  }

  async function loadDatasetSummary() {
    const data = await apiFetch("/api/dataset/summary/");
    const neg = data.class_balance["Sin Compra (0)"];
    const pos = data.class_balance["Con Compra (1)"];

    document.getElementById("dsRows").textContent = data.rows.toLocaleString("es");
    document.getElementById("dsName").textContent = data.dataset?.name || "Datos de visitas";
    document.getElementById("dsCols").textContent = data.columns;
    document.getElementById("dsMissing").textContent = `${data.missing_total} datos faltantes`;
    document.getElementById("dsNegCount").textContent = neg.count.toLocaleString("es");
    document.getElementById("dsNegPct").textContent = `${neg.percentage}% del total`;
    document.getElementById("dsPosCount").textContent = pos.count.toLocaleString("es");
    document.getElementById("dsPosPct").textContent = `${pos.percentage}% del total`;

    destroyChart("balance");
    const ctx = document.getElementById("classBalanceChart");
    chartInstances.balance = new Chart(ctx, {
      type: "doughnut",
      data: {
        labels: ["Sin Compra", "Con Compra"],
        datasets: [
          {
            data: [neg.count, pos.count],
            backgroundColor: ["#64748b", "#16a34a"],
            borderWidth: 2,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: { legend: { position: "bottom" } },
      },
    });
  }

  async function loadDistribution(col) {
    const data = await apiFetch(`/api/dataset/distribution/?col=${encodeURIComponent(col)}`);
    const cats = data.categories || [];

    destroyChart("distribution");
    const ctx = document.getElementById("distributionChart");
    chartInstances.distribution = new Chart(ctx, {
      data: {
        labels: cats.map((c) => friendlyValue(c.label)),
        datasets: [
          {
            type: "bar",
            label: "Total de visitas",
            data: cats.map((c) => c.total),
            backgroundColor: "rgba(59, 130, 246, 0.55)",
            borderRadius: 4,
            yAxisID: "y",
          },
          {
            type: "line",
            label: "Porcentaje que compra (%)",
            data: cats.map((c) => c.purchase_rate_pct),
            borderColor: "#16a34a",
            backgroundColor: "#16a34a",
            borderWidth: 2.5,
            tension: 0.2,
            yAxisID: "y1",
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        scales: {
          y: {
            beginAtZero: true,
            position: "left",
            title: { display: true, text: "Cantidad de visitas" },
          },
          y1: {
            beginAtZero: true,
            position: "right",
            grid: { drawOnChartArea: false },
            title: { display: true, text: "Porcentaje que compra (%)" },
          },
        },
        plugins: { legend: { position: "bottom" } },
      },
    });
  }

  async function loadDatasetRows(page) {
    const data = await apiFetch(`/api/dataset/rows/?page=${page}&page_size=15`);
    currentDatasetPage = data.page;
    totalDatasetPages = data.total_pages;

    document.getElementById("pageInfo").textContent =
      `Página ${data.page} de ${data.total_pages} (${data.total_rows.toLocaleString("es")} visitas)`;
    document.getElementById("prevPageBtn").disabled = data.page <= 1;
    document.getElementById("nextPageBtn").disabled = data.page >= data.total_pages;

    const head = document.getElementById("datasetTableHead");
    const body = document.getElementById("datasetTableBody");
    const cols = data.columns || [];

    head.innerHTML = `<tr><th>#</th>${cols.map((c) => `<th>${friendlyColumn(c)}</th>`).join("")}</tr>`;
    body.innerHTML = (data.rows || [])
      .map(
        (row) =>
          `<tr><td class="text-muted">${row.row_number}</td>${cols
            .map((c) => `<td>${friendlyValue(row[c])}</td>`)
            .join("")}</tr>`
      )
      .join("");
  }

  /* ============================================================
   * 3. ENTRENAR (train.html)
   * ============================================================ */
  async function initTrainPage() {
    await loadRunsHistory();

    document.getElementById("resetNotebookDefaultsBtn").addEventListener("click", () => {
      document.getElementById("nEstimators").value = 100;
      document.getElementById("testSize").value = 0.3;
      document.getElementById("randomState").value = 30;
      document.getElementById("modelRandomState").value = 42;
      document.getElementById("maxDepth").value = "";
    });

    const form = document.getElementById("trainForm");
    const submitBtn = document.getElementById("trainSubmitBtn");
    const feedback = document.getElementById("trainFeedback");

    form.addEventListener("submit", async (e) => {
      e.preventDefault();
      submitBtn.disabled = true;
      submitBtn.textContent = "Entrenando...";
      feedback.innerHTML = `<div class="alert alert-info py-2 small mb-0">Entrenando el modelo, espera unos segundos...</div>`;

      const maxDepthRaw = document.getElementById("maxDepth").value.trim();
      const payload = {
        n_estimators: Number(document.getElementById("nEstimators").value),
        test_size: Number(document.getElementById("testSize").value),
        random_state: Number(document.getElementById("randomState").value),
        model_random_state: Number(document.getElementById("modelRandomState").value),
        max_depth: maxDepthRaw === "" ? null : Number(maxDepthRaw),
      };

      try {
        const run = await apiFetch("/api/train/", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        });
        feedback.innerHTML = `
          <div class="alert alert-success py-2 small mb-0">
            <strong>Entrenamiento #${run.id} completado</strong> en ${run.training_time_seconds}s ·
            Aciertos: <strong>${formatPct(run.accuracy, 2)}</strong> ·
            Distinción: <strong>${formatPct(run.roc_auc, 2)}</strong> ·
            Compras detectadas: <strong>${formatPct(run.recall_buy, 2)}</strong>
          </div>`;
        await loadRunsHistory();
      } catch (err) {
        feedback.innerHTML = `<div class="alert alert-danger py-2 small mb-0">${err.message}</div>`;
      } finally {
        submitBtn.disabled = false;
        submitBtn.textContent = "Entrenar Nuevo Modelo";
      }
    });
  }

  async function loadRunsHistory() {
    const data = await apiFetch("/api/runs/");
    const runs = data.runs || [];
    const tbody = document.getElementById("runsHistoryBody");

    if (!runs.length) {
      tbody.innerHTML = `<tr><td colspan="10" class="text-center text-muted py-4">Aún no hay entrenamientos registrados.</td></tr>`;
      return;
    }

    tbody.innerHTML = runs
      .map(
        (r) => `
        <tr>
          <td class="fw-semibold">#${r.id}</td>
          <td>${r.params.n_estimators}</td>
          <td>${r.params.max_depth ?? "Automática"}</td>
          <td>${Math.round(r.params.test_size * 100)}%</td>
          <td class="text-end fw-semibold text-primary">${formatPct(r.accuracy, 2)}</td>
          <td class="text-end text-success">${formatPct(r.roc_auc, 2)}</td>
          <td class="text-end">${formatPct(r.recall_buy, 2)}</td>
          <td class="text-end">${formatPct(r.f1_buy, 2)}</td>
          <td class="text-end">${r.training_time_seconds}s</td>
          <td class="small text-muted">${formatDate(r.created_at)}</td>
        </tr>`
      )
      .join("");

    destroyChart("runsCompare");
    const ctx = document.getElementById("runsComparisonChart");
    const ordered = [...runs].slice(0, 8).reverse();
    chartInstances.runsCompare = new Chart(ctx, {
      type: "bar",
      data: {
        labels: ordered.map((r) => `#${r.id} (${r.params.n_estimators} árboles)`),
        datasets: [
          {
            label: "Aciertos (%)",
            data: ordered.map((r) => Number((r.accuracy * 100).toFixed(2))),
            backgroundColor: "rgba(29, 78, 216, 0.75)",
          },
          {
            label: "Capacidad de distinción (%)",
            data: ordered.map((r) => Number(((r.roc_auc || 0) * 100).toFixed(2))),
            backgroundColor: "rgba(22, 163, 74, 0.75)",
          },
          {
            label: "Compras detectadas (%)",
            data: ordered.map((r) => Number((r.recall_buy * 100).toFixed(2))),
            backgroundColor: "rgba(245, 158, 11, 0.8)",
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        scales: {
          y: { beginAtZero: true, max: 100, title: { display: true, text: "Porcentaje (%)" } },
        },
        plugins: { legend: { position: "bottom" } },
      },
    });
  }

  /* ============================================================
   * 4. PREDECIR (predict.html)
   * ============================================================ */
  function applyPredictPreset(values) {
    const form = document.getElementById("predictForm");
    Object.entries(values).forEach(([key, val]) => {
      const input = form.elements[key];
      if (input) input.value = String(val);
    });
  }

  async function initPredictPage() {
    await loadRecentPredictions();

    document.getElementById("presetBuyerBtn").addEventListener("click", () => {
      applyPredictPreset({
        Administrative: 5,
        Administrative_Duration: 140,
        Informational: 2,
        Informational_Duration: 60,
        ProductRelated: 38,
        ProductRelated_Duration: 1450,
        BounceRates: 0.002,
        ExitRates: 0.01,
        PageValues: 48.5,
        SpecialDay: 0,
        Month: "Nov",
        VisitorType: "New_Visitor",
        Weekend: "false",
        OperatingSystems: 2,
        Browser: 2,
        Region: 1,
        TrafficType: 2,
      });
    });

    document.getElementById("presetNoBuyerBtn").addEventListener("click", () => {
      applyPredictPreset({
        Administrative: 0,
        Administrative_Duration: 0,
        Informational: 0,
        Informational_Duration: 0,
        ProductRelated: 2,
        ProductRelated_Duration: 15,
        BounceRates: 0.15,
        ExitRates: 0.2,
        PageValues: 0,
        SpecialDay: 0,
        Month: "Feb",
        VisitorType: "Returning_Visitor",
        Weekend: "false",
        OperatingSystems: 1,
        Browser: 1,
        Region: 1,
        TrafficType: 1,
      });
    });

    const form = document.getElementById("predictForm");
    const resultBox = document.getElementById("predictionResultBox");
    const submitBtn = document.getElementById("predictSubmitBtn");

    form.addEventListener("submit", async (e) => {
      e.preventDefault();
      submitBtn.disabled = true;
      submitBtn.textContent = "Calculando...";

      const fd = new FormData(form);
      const payload = {};
      for (const [k, v] of fd.entries()) {
        if (k === "Month" || k === "VisitorType") {
          payload[k] = v;
        } else if (k === "Weekend") {
          payload[k] = v === "true";
        } else {
          payload[k] = Number(v);
        }
      }

      try {
        const res = await apiFetch("/api/predict/", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        });
        const probPct = (res.purchase_probability * 100).toFixed(1);
        const badgeClass = res.will_purchase ? "text-bg-success" : "text-bg-secondary";
        const barClass = res.will_purchase ? "bg-success" : "bg-secondary";
        const resultTitle = res.will_purchase ? "Probable Compra" : "Sin Compra Esperada";

        resultBox.innerHTML = `
          <span class="badge ${badgeClass} fs-6 px-3 py-2 mb-3">${resultTitle}</span>
          <div class="display-5 fw-bold mb-2">${probPct}%</div>
          <div class="text-muted small mb-3">Probabilidad estimada de compra</div>
          <div class="progress mb-3" style="height: 12px;">
            <div class="progress-bar ${barClass}" role="progressbar" style="width: ${probPct}%"></div>
          </div>
          <div class="small text-muted">
            Modelo #${res.run_id} · Respuesta en <strong>${formatNum(res.latency_ms, 1)} ms</strong>
          </div>`;

        await loadRecentPredictions();
      } catch (err) {
        resultBox.innerHTML = `<div class="alert alert-danger mb-0 small">${err.message}</div>`;
      } finally {
        submitBtn.disabled = false;
        submitBtn.textContent = "Calcular Probabilidad de Compra";
      }
    });
  }

  async function loadRecentPredictions() {
    const tbody = document.getElementById("recentPredictionsBody");
    try {
      const data = await apiFetch("/api/predictions/");
      const preds = (data.predictions || []).slice(0, 8);
      if (!preds.length) {
        tbody.innerHTML = `<tr><td colspan="4" class="text-center text-muted py-3 small">Aún no hay consultas.</td></tr>`;
        return;
      }
      tbody.innerHTML = preds
        .map(
          (p) => `
          <tr>
            <td class="text-muted">#${p.id}</td>
            <td>
              <span class="badge ${p.predicted_class === 1 ? "text-bg-success" : "text-bg-secondary"}">
                ${p.predicted_class === 1 ? "Compra" : "Sin Compra"}
              </span>
            </td>
            <td class="text-end">${formatPct(p.purchase_probability, 1)}</td>
            <td class="text-end text-muted small">${formatNum(p.latency_ms, 1)} ms</td>
          </tr>`
        )
        .join("");
    } catch {
      tbody.innerHTML = `<tr><td colspan="4" class="text-center text-muted py-3 small">No disponible.</td></tr>`;
    }
  }

  window.ShoppersDashboard = {
    initSummaryPage,
    initDatasetPage,
    initTrainPage,
    initPredictPage,
  };
})();
