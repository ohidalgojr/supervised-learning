"""Gera a dashboard interativa autocontida (dashboard.html) a partir de modelo_final.pkl.

O script extrai automaticamente os parametros aprendidos no Pipeline do scikit-learn
(SimpleImputer, OneHotEncoder, StandardScaler e LogisticRegression), valida a paridade
matematica contra predict_proba em todas as 801 linhas de teste (erro < 1e-12) e gera
um arquivo HTML unico com CSS e JavaScript puros, que abre direto no navegador.
"""

import json
import os
import pickle
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PKL_PATH = os.path.join(BASE_DIR, "modelo_final.pkl")
DATA_PATH = os.path.join(BASE_DIR, "dataset.csv")
OUT_HTML = os.path.join(BASE_DIR, "dashboard.html")

# 1. Carrega o modelo serializado oficial
with open(PKL_PATH, "rb") as f:
    art = pickle.load(f)

modelo = art["model"]
threshold = float(art["threshold"])
prep = modelo.named_steps["preprocessor"]
clf = modelo.named_steps["clf"]

# 2. Extrai parametros de cada ramo do ColumnTransformer pelo nome
cols_by_name = {name: list(cols) for name, _, cols in prep.transformers_}
num_cols = cols_by_name["num"]
bin_cols = cols_by_name["bin"]

num_pipe = prep.named_transformers_["num"]
nom_pipe = prep.named_transformers_["nom"]
bin_pipe = prep.named_transformers_["bin"]

num_params = {
    col: {
        "impute": float(num_pipe.named_steps["imputer"].statistics_[i]),
        "mean": float(num_pipe.named_steps["scaler"].mean_[i]),
        "scale": float(num_pipe.named_steps["scaler"].scale_[i]),
    }
    for i, col in enumerate(num_cols)
}

hosp_cats = [int(v) for v in nom_pipe.named_steps["onehot"].categories_[0]]
nom_params = {
    "impute": int(nom_pipe.named_steps["imputer"].statistics_[0]),
    "categories": hosp_cats,
    "mean": [float(v) for v in nom_pipe.named_steps["scaler"].mean_],
    "scale": [float(v) for v in nom_pipe.named_steps["scaler"].scale_],
}

bin_params = {
    col: {
        "impute": float(bin_pipe.named_steps["imputer"].statistics_[i]),
        "mean": float(bin_pipe.named_steps["scaler"].mean_[i]),
        "scale": float(bin_pipe.named_steps["scaler"].scale_[i]),
    }
    for i, col in enumerate(bin_cols)
}

feat_names = list(prep.get_feature_names_out())
coefs = [float(v) for v in clf.coef_[0]]
intercept = float(clf.intercept_[0])

model_spec = {
    "threshold": threshold,
    "intercept": intercept,
    "feature_names": feat_names,
    "coefs": coefs,
    "num_cols": num_cols,
    "num_params": num_params,
    "nom_params": nom_params,
    "bin_cols": bin_cols,
    "bin_params": bin_params,
    "labels": {
        "age_int": "Idade (anos)",
        "baseline_creat": "Creatinina basal (mg/dL)",
        "general_diag_rec_count": "Recs. diagnóstico geral",
        "volume_rec_count": "Recs. controle de volume",
        "potas_rec_count": "Recs. potássio",
        "acidosis_rec_count": "Recs. acidose",
        "meds_rec_count": "Recs. ajuste de medicamentos",
        "hospital_1": "Hospital 1",
        "hospital_2": "Hospital 2",
        "hospital_3": "Hospital 3",
        "hospital_4": "Hospital 4",
        "hospital_5": "Hospital 5",
        "hospital_6": "Hospital 6",
        "femalesex": "Sexo feminino",
        "ckd_pmhx": "Doença renal crônica prévia",
        "chf_pmhx": "Insuficiência cardíaca prévia",
        "dm_pmhx": "Diabetes mellitus prévio",
        "htn_pmhx": "Hipertensão prévia",
        "cirrhosis_pmhx": "Cirrose prévia",
        "randomization": "Braço de intervenção (ensaio)",
        "meds": "Alerta de medicamento (binário)",
        "renal_consult_rec": "Sugestão de consulta renal",
    },
}


# 3. Validacao matematica exata contra predict_proba nas 801 linhas de teste
def predict_from_spec(row_dict, spec):
    z = []
    for col in spec["num_cols"]:
        p = spec["num_params"][col]
        val = p["impute"] if pd.isna(row_dict[col]) else float(row_dict[col])
        z.append((val - p["mean"]) / p["scale"])

    np_ = spec["nom_params"]
    h_val = np_["impute"] if pd.isna(row_dict["hospital"]) else int(row_dict["hospital"])
    for idx, cat in enumerate(np_["categories"]):
        oh = 1.0 if h_val == cat else 0.0
        z.append((oh - np_["mean"][idx]) / np_["scale"][idx])

    for col in spec["bin_cols"]:
        p = spec["bin_params"][col]
        val = p["impute"] if pd.isna(row_dict[col]) else float(row_dict[col])
        z.append((val - p["mean"]) / p["scale"])

    logit = spec["intercept"] + sum(c * zv for c, zv in zip(spec["coefs"], z))
    return float(1.0 / (1.0 + np.exp(-logit)))


df = pd.read_csv(DATA_PATH)
X = df[art["features"]]
y = df["primary_outcome"]
X_train, X_test, _, _ = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

bounds = {
    col: {"min": float(X_train[col].min()), "max": float(X_train[col].max())}
    for col in num_cols
}
model_spec["bounds"] = bounds
model_spec["c_param"] = float(clf.C)

sklearn_probs = modelo.predict_proba(X_test)[:, 1]
manual_probs = np.array([predict_from_spec(row, model_spec) for row in X_test.to_dict("records")])
max_abs_diff = float(np.max(np.abs(sklearn_probs - manual_probs)))
print(f"Validacao matematica (n={len(X_test)}): max_abs_diff = {max_abs_diff:.3e}")
assert max_abs_diff < 1e-12, f"Divergencia acima da tolerancia: {max_abs_diff}"

spec_json = json.dumps(model_spec, ensure_ascii=False)
thr_pct_br = f"{threshold * 100:.2f}".replace(".", ",")
c_param_br = f"{float(clf.C):g}".replace(".", ",")

# 4. Template HTML autocontido (CSS + JS puro, sem dependencias externas)
html = f"""<!DOCTYPE html>
<html lang="pt-BR">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Dashboard KAT-AKI | IA004 UFRGS</title>
  <style>
    :root {{
      --bg: #f4f6f9;
      --card: #ffffff;
      --text: #1c2430;
      --muted: #5a6678;
      --border: #dde3ec;
      --accent: #1d4ed8;
      --danger: #b91c1c;
      --danger-bg: #fee2e2;
      --ok: #15803d;
      --ok-bg: #dcfce7;
      --warn-bg: #fff7ed;
      --warn-border: #fdba74;
      --warn-text: #9a3412;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.45;
    }}
    .container {{
      max-width: 1120px;
      margin: 0 auto;
      padding: 20px 18px 36px;
    }}
    header {{
      margin-bottom: 14px;
    }}
    header h1 {{
      font-size: 1.38rem;
      margin: 0 0 4px;
    }}
    header p {{
      margin: 0;
      font-size: 0.88rem;
      color: var(--muted);
    }}
    .banner {{
      background: var(--warn-bg);
      border: 1px solid var(--warn-border);
      color: var(--warn-text);
      padding: 10px 14px;
      border-radius: 8px;
      font-size: 0.84rem;
      margin-bottom: 16px;
    }}
    .presets {{
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      margin-bottom: 16px;
    }}
    .presets button {{
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 7px 12px;
      font-size: 0.83rem;
      color: var(--text);
      cursor: pointer;
      transition: background 0.15s, border-color 0.15s;
    }}
    .presets button:hover {{
      border-color: var(--accent);
      background: #eff6ff;
    }}
    .grid {{
      display: grid;
      grid-template-columns: 1.25fr 0.95fr;
      gap: 16px;
      align-items: start;
    }}
    @media (max-width: 860px) {{
      .grid {{ grid-template-columns: 1fr; }}
    }}
    .card {{
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 16px 18px;
      margin-bottom: 14px;
      box-shadow: 0 1px 2px rgba(16, 24, 40, 0.04);
    }}
    .card h2 {{
      font-size: 0.96rem;
      margin: 0 0 12px;
      padding-bottom: 6px;
      border-bottom: 1px solid var(--border);
    }}
    .fields {{
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 11px 14px;
    }}
    @media (max-width: 560px) {{
      .fields {{ grid-template-columns: 1fr; }}
    }}
    .field label {{
      display: block;
      font-size: 0.8rem;
      font-weight: 600;
      margin-bottom: 4px;
      color: var(--text);
    }}
    .field input[type="number"], .field select {{
      width: 100%;
      padding: 6px 9px;
      border: 1px solid var(--border);
      border-radius: 6px;
      font-size: 0.88rem;
      color: var(--text);
      background: #fff;
    }}
    .field small {{
      display: block;
      font-size: 0.72rem;
      color: var(--muted);
      margin-top: 2px;
    }}
    .toggle {{
      display: flex;
      align-items: center;
      gap: 8px;
      padding: 7px 10px;
      border: 1px solid var(--border);
      border-radius: 6px;
      font-size: 0.82rem;
      cursor: pointer;
      background: #fafbfc;
    }}
    .toggle input {{
      margin: 0;
      width: 15px;
      height: 15px;
      accent-color: var(--accent);
    }}
    .result-box {{
      position: sticky;
      top: 14px;
    }}
    .score-val {{
      font-size: 2.35rem;
      font-weight: 700;
      margin: 4px 0 6px;
      letter-spacing: -0.02em;
    }}
    .badge {{
      display: inline-block;
      padding: 5px 11px;
      border-radius: 999px;
      font-size: 0.82rem;
      font-weight: 600;
      margin-bottom: 12px;
    }}
    .badge.high {{ background: var(--danger-bg); color: var(--danger); }}
    .badge.low {{ background: var(--ok-bg); color: var(--ok); }}
    .bar-wrap {{
      position: relative;
      height: 16px;
      background: #e5e7eb;
      border-radius: 999px;
      overflow: visible;
      margin: 12px 0 6px;
    }}
    .bar-fill {{
      height: 100%;
      border-radius: 999px;
      transition: width 0.2s ease, background 0.2s ease;
    }}
    .thr-line {{
      position: absolute;
      top: -5px;
      bottom: -5px;
      width: 2px;
      background: #111827;
    }}
    .bar-scale {{
      display: flex;
      justify-content: space-between;
      font-size: 0.72rem;
      color: var(--muted);
      margin-bottom: 12px;
    }}
    .meta {{
      font-size: 0.79rem;
      color: var(--muted);
      margin: 6px 0 0;
    }}
    .contrib-row {{
      display: grid;
      grid-template-columns: 1fr 78px 60px;
      align-items: center;
      gap: 8px;
      font-size: 0.79rem;
      margin-bottom: 7px;
    }}
    .contrib-bar-bg {{
      height: 8px;
      background: #edf0f5;
      border-radius: 99px;
      overflow: hidden;
    }}
    .contrib-bar {{
      height: 100%;
      border-radius: 99px;
    }}
    .contrib-val {{
      text-align: right;
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
      font-size: 0.76rem;
    }}
    .warn-inline {{
      background: var(--warn-bg);
      border: 1px solid var(--warn-border);
      color: var(--warn-text);
      border-radius: 6px;
      padding: 8px 10px;
      font-size: 0.78rem;
      margin-top: 10px;
      display: none;
    }}
    footer {{
      margin-top: 8px;
      font-size: 0.77rem;
      color: var(--muted);
      text-align: center;
    }}
  </style>
</head>
<body>
  <div class="container">
    <header>
      <h1>Dashboard Interativa: Risco em Lesão Renal Aguda (KAT-AKI)</h1>
      <p>IA004 (UFRGS) | Orlando Vilmar Rodrigues Hidalgo Junior (Cartão UFRGS: 00620691) | Regressão Logística (L2, C = {c_param_br}, peso balanceado) extraída de <code>modelo_final.pkl</code></p>
    </header>

    <div class="banner">
      Aviso de uso: ferramenta exclusivamente acadêmica para demonstração do modelo treinado. O desempenho no teste foi baixo (AUC-ROC = 0,5930; AUC-PR = 0,2562) e o score abaixo reflete um classificador com <code>class_weight="balanced"</code> (não calibrado como probabilidade clínica real). Não deve ser usado em decisões médicas.
    </div>

    <div class="presets">
      <button type="button" onclick="applyPreset('typical')">Paciente típico (mediana)</button>
      <button type="button" onclick="applyPreset('high')">Perfil alto risco (acidose + cirrose)</button>
      <button type="button" onclick="applyPreset('low')">Perfil baixo risco (Hospital 1)</button>
    </div>

    <div class="grid">
      <div>
        <div class="card">
          <h2>Demografia e estudo (t = 0)</h2>
          <div class="fields">
            <div class="field">
              <label for="age_int">Idade (anos)</label>
              <input id="age_int" type="number" min="18" max="90" step="1" value="71">
              <small>Faixa da base: 18 a 90 anos</small>
            </div>
            <div class="field">
              <label for="hospital">Hospital</label>
              <select id="hospital">
                <option value="1" selected>Hospital 1</option>
                <option value="2">Hospital 2</option>
                <option value="3">Hospital 3</option>
                <option value="4">Hospital 4</option>
                <option value="5">Hospital 5</option>
                <option value="6">Hospital 6</option>
              </select>
              <small>Artefato do ensaio clínico (moda: Hospital 1, 49% do treino)</small>
            </div>
            <label class="toggle"><input id="femalesex" type="checkbox"> Sexo feminino</label>
            <label class="toggle"><input id="randomization" type="checkbox"> Braço de intervenção (artefato do ensaio)</label>
          </div>
        </div>

        <div class="card">
          <h2>Exame basal e comorbidades prévias</h2>
          <div class="fields">
            <div class="field" style="grid-column: 1 / -1;">
              <label for="baseline_creat">Creatinina basal (mg/dL)</label>
              <input id="baseline_creat" type="number" min="0.2" max="4.19" step="0.01" value="1.18">
              <small>Faixa da base: 0,20 a 4,19 mg/dL</small>
            </div>
            <label class="toggle"><input id="ckd_pmhx" type="checkbox"> Doença renal crônica prévia (ckd_pmhx)</label>
            <label class="toggle"><input id="chf_pmhx" type="checkbox"> Insuficiência cardíaca (chf_pmhx)</label>
            <label class="toggle"><input id="dm_pmhx" type="checkbox"> Diabetes mellitus (dm_pmhx)</label>
            <label class="toggle"><input id="htn_pmhx" type="checkbox" checked> Hipertensão arterial (htn_pmhx)</label>
            <label class="toggle"><input id="cirrhosis_pmhx" type="checkbox"> Cirrose hepática (cirrhosis_pmhx)</label>
          </div>
        </div>

        <div class="card">
          <h2>Recomendações no alerta inicial (t = 0)</h2>
          <div class="fields">
            <div class="field">
              <label for="general_diag_rec_count">Diagnóstico geral</label>
              <input id="general_diag_rec_count" type="number" min="0" max="7" step="1" value="1">
              <small>0 a 7 recomendações</small>
            </div>
            <div class="field">
              <label for="volume_rec_count">Controle de volume</label>
              <input id="volume_rec_count" type="number" min="0" max="4" step="1" value="1">
              <small>0 a 4 recomendações</small>
            </div>
            <div class="field">
              <label for="potas_rec_count">Potássio</label>
              <input id="potas_rec_count" type="number" min="0" max="5" step="1" value="0">
              <small>0 a 5 recomendações</small>
            </div>
            <div class="field">
              <label for="acidosis_rec_count">Acidose</label>
              <input id="acidosis_rec_count" type="number" min="0" max="3" step="1" value="0">
              <small>0 a 3 recomendações</small>
            </div>
            <div class="field">
              <label for="meds_rec_count">Ajuste de medicamentos</label>
              <input id="meds_rec_count" type="number" min="0" max="6" step="1" value="1">
              <small>0 a 6 recomendações</small>
            </div>
            <div style="display:flex; flex-direction:column; gap:8px; justify-content:center;">
              <label class="toggle"><input id="meds" type="checkbox" checked> Indicador de medicamento (meds)</label>
              <label class="toggle"><input id="renal_consult_rec" type="checkbox"> Consulta renal sugerida</label>
            </div>
          </div>
        </div>
      </div>

      <div class="result-box">
        <div class="card">
          <h2>Resultado em tempo real</h2>
          <div class="score-val" id="scoreVal">--%</div>
          <div class="badge low" id="riskBadge">Calculando...</div>

          <div class="bar-wrap">
            <div class="bar-fill" id="barFill" style="width: 0%;"></div>
            <div class="thr-line" id="thrLine" title="Limiar oficial"></div>
          </div>
          <div class="bar-scale">
            <span>0%</span>
            <span>Limiar oficial: {thr_pct_br}%</span>
            <span>100%</span>
          </div>
          <p class="meta" id="logitMeta"></p>
          <div class="warn-inline" id="rangeWarn"></div>
        </div>

        <div class="card">
          <h2>Principais fatores nesta predição (coef &times; z)</h2>
          <p class="meta" style="margin:0 0 10px;">Valores relativos ao paciente médio do treino: positivos aumentam o score e negativos reduzem.</p>
          <div id="contribList"></div>
        </div>
      </div>
    </div>

    <footer>
      Parâmetros gerados automaticamente por <code>gerar_dashboard.py</code> a partir de <code>modelo_final.pkl</code> (17 atributos brutos, 22 após one-hot de hospital). Execução 100% local no navegador.
    </footer>
  </div>

  <script>
    const MODEL = {spec_json};

    const PRESETS = {{
      typical: {{
        age_int: 71, baseline_creat: 1.18,
        general_diag_rec_count: 1, volume_rec_count: 1, potas_rec_count: 0,
        acidosis_rec_count: 0, meds_rec_count: 1, hospital: 1,
        femalesex: false, ckd_pmhx: false, chf_pmhx: false, dm_pmhx: false,
        htn_pmhx: true, cirrhosis_pmhx: false, randomization: false,
        meds: true, renal_consult_rec: false
      }},
      high: {{
        age_int: 82, baseline_creat: 1.40,
        general_diag_rec_count: 3, volume_rec_count: 0, potas_rec_count: 1,
        acidosis_rec_count: 2, meds_rec_count: 2, hospital: 6,
        femalesex: false, ckd_pmhx: false, chf_pmhx: true, dm_pmhx: false,
        htn_pmhx: false, cirrhosis_pmhx: true, randomization: true,
        meds: true, renal_consult_rec: true
      }},
      low: {{
        age_int: 42, baseline_creat: 0.90,
        general_diag_rec_count: 0, volume_rec_count: 2, potas_rec_count: 0,
        acidosis_rec_count: 0, meds_rec_count: 0, hospital: 1,
        femalesex: true, ckd_pmhx: false, chf_pmhx: false, dm_pmhx: false,
        htn_pmhx: true, cirrhosis_pmhx: false, randomization: false,
        meds: false, renal_consult_rec: false
      }}
    }};

    function readInputs() {{
      const warnings = [];
      const vals = {{}};
      for (const col of MODEL.num_cols) {{
        const el = document.getElementById(col);
        const raw = parseFloat(el.value);
        const b = MODEL.bounds[col];
        let v = Number.isFinite(raw) ? raw : MODEL.num_params[col].impute;
        if (v < b.min) {{
          v = b.min;
          warnings.push((MODEL.labels[col] || col) + " limitado ao mínimo do treino (" + fmtBR(b.min, col === "baseline_creat" ? 2 : 0) + ").");
        }} else if (v > b.max) {{
          v = b.max;
          warnings.push((MODEL.labels[col] || col) + " limitado ao máximo do treino (" + fmtBR(b.max, col === "baseline_creat" ? 2 : 0) + ").");
        }}
        vals[col] = v;
      }}
      vals.hospital = parseInt(document.getElementById("hospital").value, 10) || MODEL.nom_params.impute;
      for (const col of MODEL.bin_cols) {{
        vals[col] = document.getElementById(col).checked ? 1 : 0;
      }}
      if (vals.meds_rec_count > 0 && vals.meds === 0) {{
        vals.meds = 1;
        document.getElementById("meds").checked = true;
        warnings.push("No treino, toda contagem de ajuste de medicamentos maior que 0 tem meds = 1; mantive o campo marcado.");
      }}
      return {{ vals, warnings }};
    }}

    function predict(vals) {{
      const z = [];
      for (const col of MODEL.num_cols) {{
        const p = MODEL.num_params[col];
        z.push((vals[col] - p.mean) / p.scale);
      }}
      for (let i = 0; i < MODEL.nom_params.categories.length; i++) {{
        const oh = vals.hospital === MODEL.nom_params.categories[i] ? 1 : 0;
        z.push((oh - MODEL.nom_params.mean[i]) / MODEL.nom_params.scale[i]);
      }}
      for (const col of MODEL.bin_cols) {{
        const p = MODEL.bin_params[col];
        z.push((vals[col] - p.mean) / p.scale);
      }}

      let logit = MODEL.intercept;
      const contribs = [];
      for (let i = 0; i < MODEL.feature_names.length; i++) {{
        const c = MODEL.coefs[i] * z[i];
        logit += c;
        contribs.push({{ name: MODEL.feature_names[i], val: c }});
      }}
      const prob = 1 / (1 + Math.exp(-logit));
      return {{ prob, logit, contribs }};
    }}

    function fmtBR(v, dec) {{
      return v.toFixed(dec).replace(".", ",");
    }}

    function render() {{
      const {{ vals, warnings }} = readInputs();
      const {{ prob, logit, contribs }} = predict(vals);
      const warnEl = document.getElementById("rangeWarn");
      if (warnings.length > 0) {{
        warnEl.style.display = "block";
        warnEl.textContent = warnings.join(" ");
      }} else {{
        warnEl.style.display = "none";
        warnEl.textContent = "";
      }}
      const pct = prob * 100;
      const isHigh = prob >= MODEL.threshold;

      document.getElementById("scoreVal").textContent = fmtBR(pct, 2) + "%";
      document.getElementById("scoreVal").style.color = isHigh ? "#b91c1c" : "#15803d";

      const badge = document.getElementById("riskBadge");
      badge.textContent = isHigh ? "Alerta de alto risco (acima do limiar)" : "Abaixo do limiar de alerta";
      badge.className = "badge " + (isHigh ? "high" : "low");

      const bar = document.getElementById("barFill");
      bar.style.width = Math.min(100, Math.max(0, pct)).toFixed(2) + "%";
      bar.style.background = isHigh ? "#dc2626" : "#16a34a";

      document.getElementById("thrLine").style.left = (MODEL.threshold * 100).toFixed(2) + "%";
      document.getElementById("logitMeta").textContent =
        "Logit linear: " + fmtBR(logit, 4) + " | Intercepto: " + fmtBR(MODEL.intercept, 4) +
        " | Limiar oficial: " + fmtBR(MODEL.threshold, 4);

      const top = contribs
        .slice()
        .sort((a, b) => Math.abs(b.val) - Math.abs(a.val))
        .slice(0, 8);
      const maxAbs = Math.max(0.05, ...top.map(t => Math.abs(t.val)));

      const listEl = document.getElementById("contribList");
      listEl.innerHTML = top.map(item => {{
        const label = MODEL.labels[item.name] || item.name;
        const width = (Math.abs(item.val) / maxAbs) * 100;
        const color = item.val >= 0 ? "#dc2626" : "#2563eb";
        const sign = item.val >= 0 ? "+" : "";
        return `
          <div class="contrib-row">
            <span>${{label}}</span>
            <div class="contrib-bar-bg">
              <div class="contrib-bar" style="width:${{width.toFixed(1)}}%; background:${{color}};"></div>
            </div>
            <span class="contrib-val" style="color:${{color}};">${{sign}}${{fmtBR(item.val, 3)}}</span>
          </div>
        `;
      }}).join("");
    }}

    function applyPreset(key) {{
      const p = PRESETS[key];
      if (!p) return;
      for (const [k, v] of Object.entries(p)) {{
        const el = document.getElementById(k);
        if (!el) continue;
        if (el.type === "checkbox") el.checked = Boolean(v);
        else el.value = String(v);
      }}
      render();
    }}

    document.querySelectorAll("input, select").forEach(el => {{
      el.addEventListener("input", render);
      el.addEventListener("change", render);
    }});

    render();
  </script>
</body>
</html>
"""

with open(OUT_HTML, "w", encoding="utf-8", newline="\n") as f:
    f.write(html)

print(f"Dashboard gerada em: {OUT_HTML} ({len(html)} bytes)")
