"""Build static GitHub Pages research website in docs/ from verified empirical metrics."""

from __future__ import annotations

import html
import json
import math
import re
import shutil
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
RES_DIR = ROOT_DIR / "results"
FIG_DIR = RES_DIR / "figures"
PAPER_DIR = ROOT_DIR / "paper"
DOCS_DIR = ROOT_DIR / "docs"
DOCS_FIG_DIR = DOCS_DIR / "figures"

SITE_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta http-equiv="Content-Security-Policy" content="default-src 'self'; img-src 'self' data:; style-src 'self'; font-src 'self'; script-src 'self'; object-src 'none'; base-uri 'self';">
  <title>Beyond AUROC: Probability Calibration and Covariate Shift Audit in Tabular ML</title>
<!-- SCHOLAR_META -->
  <link rel="stylesheet" href="styles.css">
  <script src="app.js" defer></script>
</head>
<body>
  <header class="masthead">
    <div class="container">
      <div class="masthead-bar">
        <span class="kicker">RESEARCH PREPRINT</span>
        <span class="kicker-muted">DECEMBER 2026</span>
      </div>
      <div class="rule rule-accent"></div>
    </div>
  </header>

  <main>
    <section class="hero">
      <div class="container hero-inner">
        <div class="title-stack">
          <h1 class="display-lead">Beyond AUROC:</h1>
          <p class="display-sub">Probability Calibration, Selective Prediction, and Covariate Shift in Tabular Machine Learning</p>
        </div>

        <div class="byline">
          <div class="author-name">Mbesa Lephoto</div>
          <div class="author-affil">BSc Information Technology (Software Engineering), Eduvos, Johannesburg, South Africa</div>
          <div class="author-email"><a href="mailto:con-1522995-q3g8@vossie.net">con-1522995-q3g8@vossie.net</a></div>
        </div>

        <nav class="btn-row" aria-label="Project resources">
          <a class="btn btn-outline" href="https://github.com/ilikeapplesandbananas/tabular-calibration-shift-audit" target="_blank" rel="noopener noreferrer">GitHub Repo &#8599;</a>
          <a class="btn btn-wine" href="paper.pdf" target="_blank" rel="noopener noreferrer">Paper PDF &#8599;</a>
          <a class="btn btn-outline" href="https://github.com/ilikeapplesandbananas/tabular-calibration-shift-audit/blob/main/data/processed/experiment_runs.csv" target="_blank" rel="noopener noreferrer">Dataset &#8599;</a>
          <a class="btn btn-outline" href="https://scholar.google.com/citations?user=VQpqvJ4AAAAJ&amp;hl=en" target="_blank" rel="noopener noreferrer">Google Scholar &#8599;</a>
        </nav>
      </div>
    </section>

    <section class="band" id="overview">
      <div class="container">
        <div class="rule rule-hairline"></div>
        <div class="overview-grid">
          <div class="overview-copy">
            <div class="section-eyebrow">01 / THE STUDY</div>
            <h2>Overview</h2>
            <p>
              Tabular machine learning models feed predicted probabilities into risk thresholds, selective abstention, and conformal prediction sets, yet benchmark leaderboards report rank discrimination (AUROC) almost exclusively. This study runs a leak-free empirical audit across 12 OpenML binary benchmarks (66,002 rows used), 6 model families (<code>L2-LR</code>, <code>RF</code>, <code>ET</code>, <code>HistGBDT</code>, <code>XGBoost</code>, and PyTorch <code>TabResNet</code>), 5 stratified seeds, and 4 post-hoc calibrators (12,840 evaluation runs).
            </p>
          </div>
          <aside class="study-card" aria-label="Study design">
            <div class="study-card-head">STUDY DESIGN</div>
            <div class="rule rule-hairline"></div>
            <div class="kv-row"><span>Benchmarks</span><strong>12 OpenML binary (11 Tail OOD)</strong></div>
            <div class="rule rule-hairline"></div>
            <div class="kv-row"><span>Split Protocol</span><strong>55 / 10 / 15 / 20 leak-free</strong></div>
            <div class="rule rule-hairline"></div>
            <div class="kv-row"><span>Models</span><strong>6 families &times; 5 seeds</strong></div>
            <div class="rule rule-hairline"></div>
            <div class="kv-row"><span>Evaluations</span><strong>12,840 model-shift runs</strong></div>
          </aside>
        </div>
      </div>
    </section>

    <section class="band" id="results">
      <div class="container">
        <div class="rule rule-hairline"></div>
        <div class="section-body">
          <div class="section-eyebrow">02 / RESULTS</div>
          <h2>Key Empirical Findings</h2>
          <div class="editorial-table-wrap">
            <table class="editorial-table">
              <thead>
                <tr>
                  <th class="col-dim">Dimension</th>
                  <th class="col-res">Core Result</th>
                  <th class="col-scope">Scope</th>
                </tr>
              </thead>
              <tbody>
                <tr class="row-alt">
                  <td class="dim-cell">ID Discrimination vs. Calibration</td>
                  <td class="res-cell">Higher AUROC strongly tracks lower ECE-15 (<strong>Spearman &rho; = &minus;0.6599, p &lt; 10<sup>&minus;12</sup></strong>; &minus;0.831 after Temperature Scaling). <strong>Random Forest (0.8954)</strong> and <strong>HistGBDT (0.8925, ECE 0.0394)</strong> anchor the Pareto frontier.</td>
                  <td class="scope-cell">12 benchmarks<br>360 ID folds</td>
                </tr>
                <tr>
                  <td class="dim-cell">Post-Hoc Recalibration Collapse</td>
                  <td class="res-cell">In-distribution calibrators separate strongly (Friedman p &lt; 10<sup>&minus;5</sup>). Under shift, <strong>ECE gains vanish completely</strong> (Noise &sigma;=1.0: p = 0.615; Miss 30%: p = 0.552; Tail OOD: p = 0.301), while <strong>NLL diverges sharply</strong> (all p &lt; 10<sup>&minus;4</sup>).</td>
                  <td class="scope-cell">4 calibrators<br>12,840 runs</td>
                </tr>
                <tr class="row-alt">
                  <td class="dim-cell">Isotonic Boundary Saturation</td>
                  <td class="res-cell">Isotonic Regression saturates near 0 or 1 on <strong>29.66% of ID</strong> and <strong>27.04% of Tail OOD</strong> predictions, pushing Tail OOD NLL from <strong>0.4426 to 0.5990</strong> (q<sub>BH</sub> &lt; 10<sup>&minus;33</sup>) and Noise &sigma;=1.5 NLL to <strong>1.1794</strong>.</td>
                  <td class="scope-cell">330 Tail OOD &amp;<br>360 ID folds</td>
                </tr>
                <tr>
                  <td class="dim-cell">Natural Feature-Tail Ranking Inversion</td>
                  <td class="res-cell"><strong>TabResNet</strong> reverses its fifth-place ID rank to lead all 6 families on extreme feature tails (<strong>AUROC 0.8880, ECE 0.0925, NLL 0.3809</strong> unadjusted). <code>adult</code> shows the steepest shift (+0.2136 ECE on <code>capital-gain</code> tails).</td>
                  <td class="scope-cell">11 continuous<br>Tail OOD sets</td>
                </tr>
                <tr class="row-alt">
                  <td class="dim-cell">Conformal Coverage &amp; Confidence Bias</td>
                  <td class="res-cell">Split conformal 90% coverage drops from <strong>90.89% (ID)</strong> to <strong>85.92% (Tail OOD)</strong>, <strong>84.71% (Miss 30%)</strong>, and <strong>78.48% (Noise &sigma;=1.0)</strong>. Bagged trees stay underconfident on tails while boosted trees swing overconfident (&gt; +0.13) under noise.</td>
                  <td class="scope-cell">6 model families<br>Temperature scaled</td>
                </tr>
                <tr>
                  <td class="dim-cell">HC3 Predictors of Shift Error</td>
                  <td class="res-cell">Robust OLS explains <strong>33.6% of variance in &Delta;ECE</strong> and <strong>27.5% in &Delta;NLL</strong>. Extra Trees cushions both metrics versus <code>L2-LR</code>, while all three post-hoc calibrators increase &Delta;NLL under shift relative to unadjusted scores.</td>
                  <td class="scope-cell">HC3 OLS<br>all shifted folds</td>
                </tr>
              </tbody>
            </table>
          </div>
        </div>
      </div>
    </section>

    <section class="band" id="interactive">
      <div class="container">
        <div class="rule rule-hairline"></div>
        <div class="section-body">
          <div class="section-eyebrow">03 / INTERACTIVE EXPLORER</div>
          <div class="section-head">
            <div>
              <h2>Leaderboard, Figures &amp; Shift Explorer</h2>
              <p class="section-sub">Sort models, filter ensembles versus linear and neural baselines, inspect all 6 figures, and scrub Gaussian noise and missingness shift intensity.</p>
            </div>
            <div class="filter-group" role="group" aria-label="Model family filter">
              <button type="button" class="chip active" data-filter="All">All (6)</button>
              <button type="button" class="chip" data-filter="Ensemble">Ensembles (4)</button>
              <button type="button" class="chip" data-filter="Linear & Neural">Linear &amp; Neural (2)</button>
            </div>
          </div>

          <div class="editorial-table-wrap">
            <table class="data-table" id="leaderboard-table">
              <thead>
                <tr>
                  <th><button type="button" class="sort-btn" data-col="model">Model</button></th>
                  <th>Family</th>
                  <th class="num"><button type="button" class="sort-btn" data-col="auroc_mean">AUROC</button></th>
                  <th class="num"><button type="button" class="sort-btn" data-col="ece_unadj">ECE (U)</button></th>
                  <th class="num"><button type="button" class="sort-btn" data-col="ece_temp">ECE (T)</button></th>
                  <th class="num"><button type="button" class="sort-btn" data-col="nll_unadj">NLL (U)</button></th>
                  <th class="num"><button type="button" class="sort-btn" data-col="aurc_mean">AURC</button></th>
                  <th class="num"><button type="button" class="sort-btn" data-col="conf_cov_90">Cov 90%</button></th>
                  <th class="num"><button type="button" class="sort-btn" data-col="train_time_sec">Train (s)</button></th>
                </tr>
              </thead>
              <tbody id="leaderboard-body"></tbody>
            </table>
          </div>
          <p class="table-note">Dagger (&dagger;) marks Pareto optimality on higher AUROC and lower unadjusted ECE-15 across 12 OpenML binary benchmarks (5 seeds each; 60 folds per model).</p>

          <div class="sub-panel">
            <h3>Empirical Figures</h3>
            <div class="tab-bar" role="tablist" aria-label="Paper Figures">
              <button type="button" class="tab-btn active" data-fig="fig1">Fig 1: AUROC vs. ECE</button>
              <button type="button" class="tab-btn" data-fig="fig2">Fig 2: Shift Curves</button>
              <button type="button" class="tab-btn" data-fig="fig3">Fig 3: Natural Tail OOD</button>
              <button type="button" class="tab-btn" data-fig="fig4">Fig 4: Selective &amp; Conformal</button>
              <button type="button" class="tab-btn" data-fig="fig5">Fig 5: Reliability &amp; Bias</button>
              <button type="button" class="tab-btn" data-fig="fig6">Fig 6: Predictors (HC3)</button>
            </div>
            <div class="figure-frame">
              <img id="active-figure-img" src="figures/fig1_auroc_vs_calibration.png" alt="In-Distribution AUROC vs ECE-15 and Training Time">
              <p id="active-figure-caption" class="figure-caption"></p>
            </div>
          </div>

          <div class="sub-panel">
            <h3>Post-Hoc Calibrator Stress Explorer (Pooled Across 6 Models)</h3>
            <div class="explorer-controls">
              <div class="filter-group" role="group" aria-label="Shift regime">
                <button type="button" class="chip active" data-shift-mode="noise">Gaussian Noise (&sigma;)</button>
                <button type="button" class="chip" data-shift-mode="miss">MCAR Missingness (m)</button>
                <button type="button" class="chip" data-shift-mode="tail">Natural Tail OOD</button>
              </div>
              <div class="slider-inline" id="shift-slider-wrap">
                <label for="shift-slider">Selected regime: <strong id="shift-label">ID (Baseline)</strong></label>
                <input id="shift-slider" type="range" min="0" max="4" value="0" step="1">
              </div>
            </div>
            <div class="editorial-table-wrap">
              <table class="data-table" id="calibrator-table">
                <thead>
                  <tr>
                    <th>Calibrator</th>
                    <th class="num">AUROC</th>
                    <th class="num">ECE-15</th>
                    <th class="num">NLL</th>
                    <th class="num">Brier</th>
                    <th class="num">Signed Bias</th>
                    <th class="num">Sat. %</th>
                    <th class="num">Cov 90%</th>
                  </tr>
                </thead>
                <tbody id="calibrator-body"></tbody>
              </table>
            </div>
            <p class="table-note" id="shift-note">ID baseline pooled across 12 datasets, 6 models, and 5 seeds (360 runs per calibrator). Natural Tail OOD covers the 11 continuous benchmarks (330 runs per calibrator).</p>
          </div>

          <div class="sub-panel">
            <h3>12-Benchmark Dataset Stratification</h3>
            <div class="editorial-table-wrap">
              <table class="data-table" id="dataset-table">
                <thead>
                  <tr>
                    <th><button type="button" class="ds-sort-btn" data-col="dataset">Dataset</button></th>
                    <th class="num"><button type="button" class="ds-sort-btn" data-col="n_used">Used (Raw)</button></th>
                    <th class="num"><button type="button" class="ds-sort-btn" data-col="d_features">d</button></th>
                    <th class="num"><button type="button" class="ds-sort-btn" data-col="id_auroc">ID AUROC</button></th>
                    <th class="num"><button type="button" class="ds-sort-btn" data-col="id_ece_unadj">ID ECE</button></th>
                    <th class="num"><button type="button" class="ds-sort-btn" data-col="noise1_ece_temp">N1 ECE (T)</button></th>
                    <th class="num"><button type="button" class="ds-sort-btn" data-col="tail_delta_ece_unadj">Tail &Delta;ECE</button></th>
                    <th class="num"><button type="button" class="ds-sort-btn" data-col="tail_conf_cov_90">Tail Cov 90%</button></th>
                  </tr>
                </thead>
                <tbody id="dataset-body"></tbody>
              </table>
            </div>
            <p class="table-note"><code>PhishingWebsites</code> (OpenML #4534) contains only ordinal <code>{-1, 0, 1}</code> indicators, so continuous tail splitting is N/A and numeric Gaussian noise leaves its ECE unchanged (0.0140).</p>
          </div>
        </div>
      </div>
    </section>

    <section class="band" id="materials">
      <div class="container">
        <div class="rule rule-hairline"></div>
        <div class="materials-bar">
          <div class="materials-copy">
            <div class="section-eyebrow">04 / PUBLICATION MATERIALS</div>
            <h2 class="materials-title">Full preprint</h2>
            <p class="materials-sub">14 pages, with LaTeX source and a BibTeX bibliography.</p>
          </div>
          <div class="btn-row">
            <a class="btn btn-wine" href="paper.pdf" target="_blank" rel="noopener noreferrer">Paper PDF &#8599;</a>
            <a class="btn btn-outline" href="paper.tex" target="_blank" rel="noopener noreferrer">LaTeX source &#8599;</a>
            <a class="btn btn-outline" href="references.bib" target="_blank" rel="noopener noreferrer">BibTeX &#8599;</a>
          </div>
        </div>

        <div class="bibtex-wrap">
          <div class="bibtex-head">
            <span>CITATION (BIBTEX)</span>
            <button type="button" class="btn btn-outline btn-compact" id="copy-bib-btn">Copy BibTeX</button>
          </div>
          <pre id="bibtex-block" class="bib-pre">@misc{lephoto2026beyondauroc,
  title={Beyond AUROC: An Empirical Audit of Probability Calibration, Selective Prediction, and Post-Hoc Recalibration Under Covariate Shift in Tabular Machine Learning},
  author={Lephoto, Mbesa},
  year={2026},
  month={December},
  institution={Eduvos, Johannesburg, South Africa},
  url={https://github.com/ilikeapplesandbananas/tabular-calibration-shift-audit}
}</pre>
        </div>
      </div>
    </section>
  </main>

  <footer class="pub-footer">
    <div class="container footer-bar">
      <span>Mbesa Lephoto &middot; Eduvos, Johannesburg, South Africa</span>
      <a href="https://github.com/ilikeapplesandbananas/tabular-calibration-shift-audit" target="_blank" rel="noopener noreferrer">GitHub repository &#8599;</a>
    </div>
  </footer>
</body>
</html>
"""

SITE_CSS = """@font-face {
  font-family: 'Newsreader';
  src: url('fonts/newsreader-400.woff2') format('woff2');
  font-weight: 400;
  font-style: normal;
  font-display: swap;
}
@font-face {
  font-family: 'Newsreader';
  src: url('fonts/newsreader-500.woff2') format('woff2');
  font-weight: 500;
  font-style: normal;
  font-display: swap;
}
@font-face {
  font-family: 'Inter';
  src: url('fonts/inter-400.woff2') format('woff2');
  font-weight: 400;
  font-style: normal;
  font-display: swap;
}
@font-face {
  font-family: 'Inter';
  src: url('fonts/inter-500.woff2') format('woff2');
  font-weight: 500;
  font-style: normal;
  font-display: swap;
}
@font-face {
  font-family: 'Inter';
  src: url('fonts/inter-600.woff2') format('woff2');
  font-weight: 600;
  font-style: normal;
  font-display: swap;
}
@font-face {
  font-family: 'Inter';
  src: url('fonts/inter-700.woff2') format('woff2');
  font-weight: 700;
  font-style: normal;
  font-display: swap;
}

*, *::before, *::after { box-sizing: border-box; }

:root {
  --bg: #F9F5ED;
  --surface: #F1E9DF;
  --row-alt: #F6EFE6;
  --wine: #702D43;
  --wine-dark: #572033;
  --ink: #28211E;
  --muted: #61534C;
  --rule: #D8CABD;
  --cream: #FFF9F2;
}

body {
  margin: 0;
  background: var(--bg);
  color: var(--ink);
  font-family: 'Inter', -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
  line-height: 1.55;
  -webkit-font-smoothing: antialiased;
}

.container {
  max-width: 1104px;
  margin: 0 auto;
  padding: 0 24px;
}

.rule { width: 100%; height: 1px; }
.rule-accent { background: var(--wine); }
.rule-hairline { background: var(--rule); }

/* Masthead */
.masthead-bar {
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: center;
  gap: 10px;
  padding: 24px 0 21px 0;
}
.kicker, .section-eyebrow, .study-card-head {
  font-family: 'Inter', sans-serif;
  font-weight: 700;
  font-size: 11px;
  line-height: 16px;
  letter-spacing: 1.55px;
  color: var(--wine);
  text-transform: uppercase;
}
.kicker-muted {
  font-family: 'Inter', sans-serif;
  font-weight: 700;
  font-size: 11px;
  line-height: 16px;
  letter-spacing: 1.55px;
  color: var(--muted);
  text-transform: uppercase;
}

/* Hero */
.hero-inner {
  padding-top: 50px;
  padding-bottom: 45px;
  display: flex;
  flex-direction: column;
  gap: 21px;
}
.title-stack { display: flex; flex-direction: column; gap: 4px; }
.display-lead {
  margin: 0;
  font-family: 'Newsreader', Georgia, serif;
  font-weight: 500;
  font-size: clamp(38px, 5.7vw, 82px);
  line-height: 1.07;
  letter-spacing: -0.025em;
  color: var(--wine);
}
.display-sub {
  margin: 0;
  max-width: 820px;
  font-family: 'Newsreader', Georgia, serif;
  font-weight: 400;
  font-size: clamp(26px, 3.3vw, 48px);
  line-height: 1.08;
  letter-spacing: -0.013em;
  color: var(--ink);
}
.byline { display: flex; flex-direction: column; gap: 3px; }
.author-name { font-weight: 700; font-size: 17px; line-height: 24px; color: var(--ink); }
.author-affil { font-weight: 400; font-size: 14px; line-height: 21px; color: var(--muted); }
.author-email a { font-weight: 500; font-size: 13px; line-height: 20px; color: var(--wine); text-decoration: none; }
.author-email a:hover { text-decoration: underline; }

.btn-row { display: flex; flex-wrap: wrap; gap: 9px; }
.btn {
  display: inline-flex;
  align-items: center;
  padding: 11px 15px;
  border-radius: 4px;
  font-family: 'Inter', sans-serif;
  font-weight: 600;
  font-size: 13px;
  line-height: 20px;
  text-decoration: none;
  cursor: pointer;
  transition: background-color 0.15s ease, border-color 0.15s ease;
}
.btn-wine { background: var(--wine); color: var(--cream); border: 1px solid var(--wine); }
.btn-wine:hover { background: var(--wine-dark); border-color: var(--wine-dark); }
.btn-outline { background: transparent; color: var(--ink); border: 1px solid var(--rule); }
.btn-outline:hover { background: var(--surface); border-color: var(--muted); }
.btn-compact { padding: 6px 12px; font-size: 12px; }

/* Overview */
.overview-grid {
  padding: 36px 0 40px 0;
  display: grid;
  grid-template-columns: minmax(0, 1fr) 325px;
  gap: 67px;
  align-items: start;
}
.overview-copy { display: flex; flex-direction: column; gap: 9px; }
.overview-copy h2, .section-body h2 {
  margin: 0;
  font-family: 'Newsreader', Georgia, serif;
  font-weight: 500;
  font-size: 43px;
  line-height: 48px;
  color: var(--ink);
}
.overview-copy p { margin: 0; font-size: 17px; line-height: 28px; color: var(--ink); }
.overview-copy code, .table-note code, .res-cell code {
  font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  font-size: 0.9em;
  background: var(--surface);
  padding: 1px 5px;
  border-radius: 3px;
}

.study-card {
  background: var(--surface);
  border-radius: 4px;
  padding: 17px 18px;
  display: flex;
  flex-direction: column;
  gap: 13px;
}
.kv-row {
  display: flex;
  justify-content: space-between;
  align-items: flex-start;
  gap: 10px;
  font-size: 12px;
  line-height: 18px;
}
.kv-row span { color: var(--muted); font-weight: 500; }
.kv-row strong { color: var(--ink); font-weight: 600; text-align: right; }

/* Editorial Findings Table */
.section-body {
  padding: 36px 0 40px 0;
  display: flex;
  flex-direction: column;
  gap: 17px;
}
.editorial-table-wrap { overflow-x: auto; width: 100%; }
.editorial-table { width: 100%; border-collapse: collapse; }
.editorial-table thead th {
  background: var(--wine);
  color: var(--cream);
  font-weight: 700;
  font-size: 11px;
  line-height: 17px;
  letter-spacing: 0.9px;
  text-transform: uppercase;
  text-align: left;
  padding: 12px 18px;
}
.editorial-table tbody tr { border-bottom: 1px solid var(--rule); }
.editorial-table tbody tr.row-alt { background: var(--row-alt); }
.editorial-table td { padding: 16px 18px; vertical-align: top; }
.col-dim { width: 225px; }
.col-scope { width: 175px; }
.dim-cell {
  font-family: 'Newsreader', Georgia, serif;
  font-weight: 500;
  font-size: 20px;
  line-height: 24px;
  color: var(--wine);
}
.res-cell { font-size: 14px; line-height: 23px; color: var(--ink); }
.scope-cell { font-size: 12px; line-height: 19px; font-weight: 500; color: var(--muted); }

/* Interactive Section */
.section-head {
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: flex-end;
  gap: 16px;
}
.section-sub { margin: 6px 0 0 0; font-size: 14px; color: var(--muted); }
.filter-group, .tab-bar { display: flex; flex-wrap: wrap; gap: 8px; }
.chip, .tab-btn {
  background: transparent;
  color: var(--ink);
  border: 1px solid var(--rule);
  border-radius: 4px;
  padding: 7px 13px;
  font-family: 'Inter', sans-serif;
  font-size: 12px;
  font-weight: 600;
  cursor: pointer;
}
.chip:hover, .tab-btn:hover { background: var(--surface); }
.chip.active, .tab-btn.active {
  background: var(--wine);
  color: var(--cream);
  border-color: var(--wine);
}

.data-table { width: 100%; border-collapse: collapse; font-size: 13px; }
.data-table thead th {
  background: var(--surface);
  color: var(--ink);
  font-weight: 700;
  font-size: 12px;
  text-align: left;
  padding: 10px 12px;
  border-top: 1px solid var(--wine);
  border-bottom: 1px solid var(--wine);
  white-space: nowrap;
}
.data-table td { padding: 9px 12px; border-bottom: 1px solid var(--rule); }
.data-table tr.pareto-row { background: var(--row-alt); font-weight: 600; }
.data-table th.num, .data-table td.num { text-align: right; font-variant-numeric: tabular-nums; }
.sort-btn, .ds-sort-btn {
  background: none;
  border: none;
  padding: 0;
  font: inherit;
  font-weight: 700;
  color: inherit;
  cursor: pointer;
}
.sort-btn:hover, .ds-sort-btn:hover { color: var(--wine); text-decoration: underline; }
.table-note { margin: 0; font-size: 12px; color: var(--muted); }

.sub-panel {
  margin-top: 14px;
  padding-top: 22px;
  border-top: 1px solid var(--rule);
  display: flex;
  flex-direction: column;
  gap: 12px;
}
.sub-panel h3 {
  margin: 0;
  font-family: 'Newsreader', Georgia, serif;
  font-weight: 500;
  font-size: 26px;
  line-height: 32px;
  color: var(--ink);
}
.figure-frame {
  background: #FFFFFF;
  border: 1px solid var(--rule);
  border-radius: 4px;
  padding: 14px;
}
.figure-frame img { display: block; width: 100%; height: auto; }
.figure-caption { margin: 10px 0 0 0; font-size: 13px; line-height: 20px; color: var(--muted); }

.explorer-controls {
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: center;
  gap: 16px;
  background: var(--surface);
  border-radius: 4px;
  padding: 14px 16px;
}
.slider-inline {
  display: flex;
  flex-direction: column;
  gap: 4px;
  min-width: 240px;
  flex: 1;
  max-width: 360px;
}
.slider-inline label { font-size: 13px; color: var(--muted); }
.slider-inline strong { color: var(--wine); }
.slider-inline input[type="range"] { width: 100%; accent-color: var(--wine); }
.slider-inline.is-hidden { opacity: 0.45; pointer-events: none; }

.bib-pre {
  margin: 0;
  padding: 12px;
  font-size: 12px;
  line-height: 1.4;
  overflow-x: auto;
  white-space: pre-wrap;
  overflow-wrap: anywhere;
  font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  background: var(--bg);
  border: 1px solid var(--rule);
  border-radius: 4px;
}

/* Publication Materials */
.materials-bar {
  padding: 36px 0 28px 0;
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: center;
  gap: 20px;
}
.materials-copy { display: flex; flex-direction: column; gap: 5px; }
.materials-title {
  margin: 0;
  font-family: 'Newsreader', Georgia, serif;
  font-weight: 500;
  font-size: 33px;
  line-height: 37px;
  color: var(--ink);
}
.materials-sub { margin: 0; font-size: 14px; line-height: 21px; color: var(--muted); }
.bibtex-wrap {
  margin-bottom: 38px;
  background: var(--surface);
  border-radius: 4px;
  padding: 14px 16px;
}
.bibtex-head {
  display: flex;
  justify-content: space-between;
  align-items: center;
  font-size: 11px;
  font-weight: 700;
  letter-spacing: 1.2px;
  color: var(--wine);
  margin-bottom: 8px;
}

/* Footer */
.pub-footer { background: var(--wine); color: var(--cream); }
.footer-bar {
  padding: 21px 24px;
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: center;
  gap: 12px;
  font-size: 13px;
  line-height: 20px;
}
.footer-bar span { font-weight: 500; }
.footer-bar a { color: var(--cream); font-weight: 600; text-decoration: none; }
.footer-bar a:hover { text-decoration: underline; }

@media (max-width: 900px) {
  .overview-grid { grid-template-columns: 1fr; gap: 24px; }
  .data-table th:first-child,
  .data-table td:first-child {
    position: sticky;
    left: 0;
    z-index: 1;
    background: var(--bg);
    border-right: 1px solid var(--rule);
  }
  .data-table thead th:first-child { background: var(--surface); z-index: 2; }
  .data-table tr.pareto-row td:first-child { background: var(--row-alt); }
}

@media (max-width: 760px) {
  .hero-inner { padding-top: 34px; padding-bottom: 32px; }
  .overview-copy h2, .section-body h2 { font-size: 32px; line-height: 38px; }
  .editorial-table thead { display: none; }
  .editorial-table,
  .editorial-table tbody,
  .editorial-table tr,
  .editorial-table td { display: block; width: 100%; }
  .editorial-table tbody tr { padding: 16px; border-top: 1px solid var(--rule); }
  .editorial-table tbody tr:first-child { border-top: 2px solid var(--wine); }
  .editorial-table td { padding: 0; }
  .col-dim, .col-scope { width: auto; }
  .dim-cell { font-size: 19px; line-height: 24px; margin-bottom: 6px; }
  .res-cell { margin-bottom: 8px; }
  .scope-cell { font-size: 12px; line-height: 18px; }
}
"""

SITE_JS = """(function () {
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
      const label = r.is_pareto_auroc_ece ? r.model + " \u2020" : r.model;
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
"""

FAMILY_MAP = {
    "RF": "Ensemble",
    "ET": "Ensemble",
    "HistGBDT": "Ensemble",
    "XGBoost": "Ensemble",
    "TabResNet": "Linear & Neural",
    "L2-LR": "Linear & Neural",
}


def _clean_latex(text: str) -> str:
    replacements = {
        r"{\'e}": "é", r"{\'E}": "É", r"{\'a}": "á", r"{\'o}": "ó",
        r"{\"u}": "ü", r"{\"o}": "ö", r"{\"a}": "ä", r"\`a": "à",
        "``": '"', "''": '"', "--": "-", "~": " ",
    }
    for src, dst in replacements.items():
        text = text.replace(src, dst)
    text = text.replace("{", "").replace("}", "")
    return re.sub(r"\s+", " ", text).strip()


def _parse_bibtex(bib_path: Path) -> list[dict[str, str]]:
    raw = bib_path.read_text(encoding="utf-8")
    entries: list[dict[str, str]] = []
    chunks = re.split(r"(?m)^@", raw)
    for chunk in chunks[1:]:
        header = re.match(r"(\w+)\s*\{\s*([^,]+),", chunk)
        if not header:
            continue
        fields: dict[str, str] = {"_key": header.group(2).strip(), "_type": header.group(1).lower()}
        pos = header.end()
        while pos < len(chunk):
            m = re.match(r"\s*(\w+)\s*=\s*", chunk[pos:])
            if not m:
                break
            name = m.group(1).lower()
            pos += m.end()
            if pos >= len(chunk):
                break
            if chunk[pos] == "{":
                depth = 1
                start = pos + 1
                pos += 1
                while pos < len(chunk) and depth > 0:
                    if chunk[pos] == "{":
                        depth += 1
                    elif chunk[pos] == "}":
                        depth -= 1
                    pos += 1
                val = chunk[start : pos - 1]
            elif chunk[pos] == '"':
                start = pos + 1
                pos += 1
                while pos < len(chunk) and chunk[pos] != '"':
                    pos += 1
                val = chunk[start:pos]
                pos += 1
            else:
                m_val = re.match(r"([^,\s}]+)", chunk[pos:])
                val = m_val.group(1) if m_val else ""
                pos += len(val)
            fields[name] = _clean_latex(val)
            comma = chunk.find(",", pos)
            if comma == -1:
                break
            pos = comma + 1
        entries.append(fields)
    return entries


def build_scholar_meta_tags(bib_path: Path, meta: dict[str, object]) -> str:
    lines: list[str] = []

    def add(name: str, content: str) -> None:
        lines.append(f'  <meta name="{name}" content="{html.escape(content, quote=True)}">')

    add("citation_title", str(meta["title"]))
    add("citation_author", str(meta["author"]))
    add("citation_publication_date", str(meta["pub_date"]))
    add("citation_online_date", str(meta["online_date"]))
    add("citation_technical_report_institution", str(meta["institution"]))
    add("citation_pdf_url", str(meta["pdf_url"]))
    add("citation_abstract_html_url", str(meta["page_url"]))
    add("citation_fulltext_html_url", str(meta["page_url"]))
    add("citation_language", "en")
    add("citation_keywords", str(meta["keywords"]))

    for entry in _parse_bibtex(bib_path):
        parts: list[str] = []
        if entry.get("title"):
            parts.append(f"citation_title={entry['title']}")
        if entry.get("author"):
            parts.append(f"citation_author={entry['author']}")
        if entry.get("year"):
            parts.append(f"citation_publication_date={entry['year']}")
        venue = entry.get("journal") or entry.get("booktitle") or entry.get("howpublished") or entry.get("publisher")
        if venue:
            key = "citation_journal_title" if entry.get("journal") else "citation_conference_title"
            parts.append(f"{key}={venue}")
        if entry.get("volume"):
            parts.append(f"citation_volume={entry['volume']}")
        if entry.get("number"):
            parts.append(f"citation_issue={entry['number']}")
        if entry.get("pages"):
            p_bits = entry["pages"].split("-")
            if p_bits[0].strip():
                parts.append(f"citation_firstpage={p_bits[0].strip()}")
            if len(p_bits) > 1 and p_bits[-1].strip():
                parts.append(f"citation_lastpage={p_bits[-1].strip()}")
        if entry.get("doi"):
            parts.append(f"citation_doi={entry['doi']}")
        note_arxiv = re.search(r"arXiv:\s*(\d{4}\.\d{4,5})", f"{entry.get('note', '')} {entry.get('journal', '')}")
        if note_arxiv:
            parts.append(f"citation_arxiv_id={note_arxiv.group(1)}")
        if parts:
            add("citation_reference", "; ".join(parts) + ";")
    return "\n".join(lines)


def main() -> None:
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    DOCS_FIG_DIR.mkdir(parents=True, exist_ok=True)

    metrics = json.loads((RES_DIR / "metrics.json").read_text(encoding="utf-8"))

    leaderboard = []
    for r in metrics["table1_id_leaderboard"]:
        leaderboard.append({
            "model": r["model"],
            "family": FAMILY_MAP[r["model"]],
            "auroc_mean": float(r["auroc_mean"]),
            "ece_unadj": float(r["ece_unadj"]),
            "ece_temp": float(r["ece_temp"]),
            "nll_unadj": float(r["nll_unadj"]),
            "aurc_mean": float(r["aurc_mean"]),
            "conf_cov_90": float(r["conf_cov_90"]),
            "train_time_sec": float(r["train_time_sec"]),
            "is_pareto_auroc_ece": bool(r["is_pareto_auroc_ece"]),
        })

    calibrators_shift = []
    for r in metrics["table2_calibrators_shift"]:
        calibrators_shift.append({
            "regime": r["regime"],
            "calibrator": r["calibrator"],
            "auroc_mean": float(r["auroc_mean"]),
            "ece_15_mean": float(r["ece_15_mean"]),
            "nll_mean": float(r["nll_mean"]),
            "brier_mean": float(r["brier_mean"]),
            "signed_conf_bias": float(r["signed_conf_bias"]),
            "boundary_sat_pct": float(r["boundary_sat_pct"]),
            "conformal_cov_90": float(r["conformal_cov_90"]),
        })

    def opt_float(val):
        if val is None:
            return None
        f = float(val)
        return f if math.isfinite(f) else None

    datasets = []
    for r in metrics["table5_dataset_stratification"]:
        datasets.append({
            "dataset": r["dataset"],
            "n_raw": int(r["n_raw"]),
            "n_used": int(r["n_used"]),
            "d_features": int(r["d_features"]),
            "id_auroc": float(r["id_auroc"]),
            "id_ece_unadj": float(r["id_ece_unadj"]),
            "noise1_ece_temp": float(r["noise1_ece_temp"]),
            "tail_delta_ece_unadj": opt_float(r["tail_delta_ece_unadj"]),
            "tail_conf_cov_90": opt_float(r["tail_conf_cov_90"]),
        })

    site_data = {
        "leaderboard": leaderboard,
        "calibrators_shift": calibrators_shift,
        "datasets": datasets,
    }

    scholar_meta = build_scholar_meta_tags(PAPER_DIR / "references.bib", {
        "title": "Beyond AUROC: An Empirical Audit of Probability Calibration, Selective Prediction, and Post-Hoc Recalibration Under Covariate Shift in Tabular Machine Learning",
        "author": "Lephoto, Mbesa",
        "pub_date": "2026/12/20",
        "online_date": "2026/12/20",
        "institution": "Eduvos, Johannesburg, South Africa",
        "pdf_url": "https://ilikeapplesandbananas.github.io/tabular-calibration-shift-audit/paper.pdf",
        "page_url": "https://ilikeapplesandbananas.github.io/tabular-calibration-shift-audit/",
        "keywords": "Probability Calibration, Covariate Shift, Tabular Machine Learning, Selective Prediction, Conformal Prediction, Post-Hoc Recalibration",
    })
    rendered_html = SITE_HTML.replace("<!-- SCHOLAR_META -->", scholar_meta)

    (DOCS_DIR / ".nojekyll").write_text("", encoding="utf-8")
    (DOCS_DIR / "data.json").write_text(json.dumps(site_data, indent=2, allow_nan=False), encoding="utf-8")
    (DOCS_DIR / "index.html").write_text(rendered_html, encoding="utf-8")
    (DOCS_DIR / "styles.css").write_text(SITE_CSS, encoding="utf-8")
    (DOCS_DIR / "app.js").write_text(SITE_JS, encoding="utf-8")

    shutil.copy2(PAPER_DIR / "paper.pdf", DOCS_DIR / "paper.pdf")
    shutil.copy2(PAPER_DIR / "paper.tex", DOCS_DIR / "paper.tex")
    shutil.copy2(PAPER_DIR / "references.bib", DOCS_DIR / "references.bib")
    for png in sorted(FIG_DIR.glob("*.png")):
        shutil.copy2(png, DOCS_FIG_DIR / png.name)

    print(f"[DONE] Built editorial GitHub Pages site in {DOCS_DIR}")


if __name__ == "__main__":
    main()
