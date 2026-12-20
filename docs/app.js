(function () {
  "use strict";

  const FIG_META = {
    fig1: {
      src: "figures/fig1_auroc_vs_calibration.png",
      alt: "In-Distribution AUROC vs ECE-15 and Training Time",
      caption: "Figure 1. (A) In-distribution AUROC versus ECE-15; arrows track shifts from Unadjusted to Temperature Scaling. (B) Mean training time per fold (log scale) versus proper scoring loss (NLL)."
    },
    fig2: {
      src: "figures/fig2_calibrator_shift_curves.png",
      alt: "ECE-15 and NLL Across Covariate Shifts",
      caption: "Figure 2. (A) Mean ECE-15 and (B) NLL across ID, Gaussian noise, and MCAR missingness shifts for all 4 calibrators."
    },
    fig3: {
      src: "figures/fig3_natural_tail_shift.png",
      alt: "Per-Dataset Natural Feature-Tail Shift and NLL Heatmap",
      caption: "Figure 3. (A) Per-dataset ID versus Tail OOD unadjusted ECE-15 dumbbells across the 11 continuous benchmarks. (B) Tail OOD NLL heatmap across models and calibrators."
    },
    fig4: {
      src: "figures/fig4_selective_and_conformal.png",
      alt: "Selective Risk-Coverage Curves and Split Conformal Coverage",
      caption: "Figure 4. (A) Pooled risk-coverage curves under Temperature Scaling. (B) Empirical 90% split conformal coverage under distribution shift."
    },
    fig5: {
      src: "figures/fig5_reliability_and_bias.png",
      alt: "Pooled Reliability Diagrams and Signed Confidence Bias",
      caption: "Figure 5. (A) Pooled reliability diagrams comparing ID versus Tail OOD. (B) Signed confidence bias (Conf - Acc) highlighting underconfident bagging versus overconfident boosting under shift."
    },
    fig6: {
      src: "figures/fig6_collapse_predictors.png",
      alt: "HC3 OLS Regression Predictors of Shift Error",
      caption: "Figure 6. Standardized HC3 OLS coefficients (95% CIs) predicting shift-induced Delta ECE (Adj. R^2 = 0.336) and Delta NLL (Adj. R^2 = 0.275) relative to ID baselines."
    }
  };

  const SHIFT_REGIMES = {
    noise: [
      { key: "ID", label: "ID (sigma = 0.00)", note: "In-distribution baseline pooled across 12 datasets, 6 models, and 5 seeds (360 runs per calibrator)." },
      { key: "Noise_0.25", label: "Gaussian Noise (sigma = 0.25)", note: "Mild Gaussian noise on standardized numeric features (360 runs per calibrator)." },
      { key: "Noise_0.50", label: "Gaussian Noise (sigma = 0.50)", note: "Moderate Gaussian noise on standardized numeric features (360 runs per calibrator)." },
      { key: "Noise_1.00", label: "Gaussian Noise (sigma = 1.00)", note: "Strong Gaussian noise; Friedman ECE test p = 0.6149 (no significant calibrator edge) while NLL p = 3.2e-5." },
      { key: "Noise_1.50", label: "Gaussian Noise (sigma = 1.50)", note: "Severe Gaussian noise; Isotonic NLL climbs to 1.1794 versus 0.7596 unadjusted." }
    ],
    miss: [
      { key: "ID", label: "ID (m = 0%)", note: "In-distribution baseline pooled across 12 datasets, 6 models, and 5 seeds (360 runs per calibrator)." },
      { key: "Miss_0.15", label: "MCAR Missingness (15%)", note: "15% random feature dropout imputed by training medians/modes (360 runs per calibrator)." },
      { key: "Miss_0.30", label: "MCAR Missingness (30%)", note: "30% random feature dropout; Friedman ECE test p = 0.5519 while NLL p = 6.8e-5." },
      { key: "Miss_0.45", label: "MCAR Missingness (45%)", note: "45% random feature dropout; Isotonic NLL rises to 0.7742 versus 0.5336 unadjusted." }
    ],
    tail: [
      { key: "Tail_OOD", label: "Natural Feature-Tail OOD (Outer 20%)", note: "11 continuous benchmarks trained on central 80% [q10, q90] and evaluated on outer 20% tails (330 runs per calibrator); Friedman ECE p = 0.3013, NLL p = 6.2e-5." }
    ]
  };

  const state = {
    data: null,
    filter: "All",
    sortCol: "auroc_mean",
    sortAsc: false,
    dsSortCol: "tail_delta_ece_unadj",
    dsSortAsc: false,
    shiftMode: "noise"
  };

  function makeCell(text, isNum) {
    const td = document.createElement("td");
    td.textContent = text;
    if (isNum) td.className = "num";
    return td;
  }

  function renderLeaderboard() {
    if (!state.data) return;
    const tbody = document.getElementById("leaderboard-body");
    tbody.replaceChildren();

    let rows = state.data.leaderboard.slice();
    if (state.filter !== "All") {
      rows = rows.filter((r) => r.family === state.filter);
    }

    rows.sort((a, b) => {
      const va = a[state.sortCol];
      const vb = b[state.sortCol];
      if (typeof va === "string") {
        return state.sortAsc ? va.localeCompare(vb) : vb.localeCompare(va);
      }
      return state.sortAsc ? va - vb : vb - va;
    });

    for (const r of rows) {
      const tr = document.createElement("tr");
      if (r.is_pareto_auroc_ece) tr.className = "pareto-row";
      const label = r.is_pareto_auroc_ece ? r.model + " †" : r.model;
      tr.appendChild(makeCell(label, false));
      tr.appendChild(makeCell(r.family, false));
      tr.appendChild(makeCell(r.auroc_mean.toFixed(4), true));
      tr.appendChild(makeCell(r.ece_unadj.toFixed(4), true));
      tr.appendChild(makeCell(r.ece_temp.toFixed(4), true));
      tr.appendChild(makeCell(r.nll_unadj.toFixed(4), true));
      tr.appendChild(makeCell(r.aurc_mean.toFixed(4), true));
      tr.appendChild(makeCell((r.conf_cov_90 * 100).toFixed(1) + "%", true));
      tr.appendChild(makeCell(r.train_time_sec.toFixed(2) + "s", true));
      tbody.appendChild(tr);
    }
  }

  function renderShiftTable() {
    if (!state.data) return;
    const regimes = SHIFT_REGIMES[state.shiftMode];
    const slider = document.getElementById("shift-slider");
    const idx = Math.min(Number(slider.value), regimes.length - 1);
    const chosen = regimes[idx];

    document.getElementById("shift-label").textContent = chosen.label;
    document.getElementById("shift-note").textContent = chosen.note;

    const tbody = document.getElementById("calibrator-body");
    tbody.replaceChildren();
    const rows = state.data.calibrators_shift.filter((r) => r.regime === chosen.key);

    for (const r of rows) {
      const tr = document.createElement("tr");
      if (r.calibrator === "Unadjusted") tr.className = "pareto-row";
      const biasSign = r.signed_conf_bias >= 0 ? "+" : "";
      tr.appendChild(makeCell(r.calibrator, false));
      tr.appendChild(makeCell(r.auroc_mean.toFixed(4), true));
      tr.appendChild(makeCell(r.ece_15_mean.toFixed(4), true));
      tr.appendChild(makeCell(r.nll_mean.toFixed(4), true));
      tr.appendChild(makeCell(r.brier_mean.toFixed(4), true));
      tr.appendChild(makeCell(biasSign + r.signed_conf_bias.toFixed(4), true));
      tr.appendChild(makeCell(r.boundary_sat_pct.toFixed(1) + "%", true));
      tr.appendChild(makeCell((r.conformal_cov_90 * 100).toFixed(1) + "%", true));
      tbody.appendChild(tr);
    }
  }

  function renderDatasets() {
    if (!state.data) return;
    const tbody = document.getElementById("dataset-body");
    tbody.replaceChildren();

    const rows = state.data.datasets.slice().sort((a, b) => {
      const va = a[state.dsSortCol];
      const vb = b[state.dsSortCol];
      if (va === null || va === undefined) return 1;
      if (vb === null || vb === undefined) return -1;
      if (typeof va === "string") {
        return state.dsSortAsc ? va.localeCompare(vb) : vb.localeCompare(va);
      }
      return state.dsSortAsc ? va - vb : vb - va;
    });

    for (const d of rows) {
      const tr = document.createElement("tr");
      const deltaTxt = d.tail_delta_ece_unadj === null
        ? "N/A"
        : (d.tail_delta_ece_unadj >= 0 ? "+" : "") + d.tail_delta_ece_unadj.toFixed(4);
      const covTxt = d.tail_conf_cov_90 === null
        ? "N/A"
        : (d.tail_conf_cov_90 * 100).toFixed(1) + "%";
      tr.appendChild(makeCell(d.dataset, false));
      tr.appendChild(makeCell(d.n_used.toLocaleString() + " (" + d.n_raw.toLocaleString() + ")", true));
      tr.appendChild(makeCell(String(d.d_features), true));
      tr.appendChild(makeCell(d.id_auroc.toFixed(4), true));
      tr.appendChild(makeCell(d.id_ece_unadj.toFixed(4), true));
      tr.appendChild(makeCell(d.noise1_ece_temp.toFixed(4), true));
      tr.appendChild(makeCell(deltaTxt, true));
      tr.appendChild(makeCell(covTxt, true));
      tbody.appendChild(tr);
    }
  }

  function bindEvents() {
    document.querySelectorAll("[data-filter]").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("[data-filter]").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        state.filter = btn.getAttribute("data-filter") || "All";
        renderLeaderboard();
      });
    });

    document.querySelectorAll(".sort-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const col = btn.getAttribute("data-col");
        if (state.sortCol === col) {
          state.sortAsc = !state.sortAsc;
        } else {
          state.sortCol = col;
          state.sortAsc = col === "model" || col === "ece_unadj" || col === "ece_temp" || col === "nll_unadj" || col === "aurc_mean" || col === "train_time_sec";
        }
        renderLeaderboard();
      });
    });

    document.querySelectorAll(".ds-sort-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const col = btn.getAttribute("data-col");
        if (state.dsSortCol === col) {
          state.dsSortAsc = !state.dsSortAsc;
        } else {
          state.dsSortCol = col;
          state.dsSortAsc = col === "dataset";
        }
        renderDatasets();
      });
    });

    document.querySelectorAll("[data-fig]").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("[data-fig]").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        const meta = FIG_META[btn.getAttribute("data-fig")];
        if (meta) {
          const img = document.getElementById("active-figure-img");
          img.src = meta.src;
          img.alt = meta.alt;
          document.getElementById("active-figure-caption").textContent = meta.caption;
        }
      });
    });

    document.querySelectorAll("[data-shift-mode]").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("[data-shift-mode]").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        state.shiftMode = btn.getAttribute("data-shift-mode") || "noise";
        const slider = document.getElementById("shift-slider");
        const wrap = document.getElementById("shift-slider-wrap");
        const regimes = SHIFT_REGIMES[state.shiftMode];
        slider.max = String(regimes.length - 1);
        slider.value = state.shiftMode === "tail" ? "0" : String(Math.min(3, regimes.length - 1));
        wrap.classList.toggle("is-hidden", regimes.length <= 1);
        renderShiftTable();
      });
    });

    document.getElementById("shift-slider").addEventListener("input", renderShiftTable);

    document.getElementById("copy-bib-btn").addEventListener("click", async () => {
      const txt = document.getElementById("bibtex-block").textContent;
      const btn = document.getElementById("copy-bib-btn");
      try {
        await navigator.clipboard.writeText(txt);
        btn.textContent = "Copied";
        setTimeout(() => { btn.textContent = "Copy BibTeX"; }, 1800);
      } catch (_err) {
        btn.textContent = "Select & Copy";
      }
    });
  }

  document.addEventListener("DOMContentLoaded", async () => {
    bindEvents();
    document.getElementById("active-figure-caption").textContent = FIG_META.fig1.caption;
    const resp = await fetch("data.json", { cache: "no-store" });
    state.data = await resp.json();

    const slider = document.getElementById("shift-slider");
    slider.max = String(SHIFT_REGIMES.noise.length - 1);
    slider.value = "3";

    renderLeaderboard();
    renderShiftTable();
    renderDatasets();
  });
})();
