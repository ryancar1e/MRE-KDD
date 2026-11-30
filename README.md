# KBMiner — MRE-KDD+ OLAM Framework (Case Study 1: E-Commerce CSP)

A modular Python implementation and interactive **KBMiner** visual dashboard for the **MRE-KDD+** (*Multi-Resolution, Ensemble-Based Framework for Supporting OLAM-Based Big Data Analytics Over Big Data Warehouses*) proposed by **Alfredo Cuzzocrea & Pablo Garcia Bringas** (*International Journal of Data Warehousing and Mining*, Vol. 21, Issue 1, 2025).

This project implements **Case Study 1: Optimizing E-Commerce Company Customer Service Processes (CSP)** (Figure 9 from the paper), following a **cubing-then-mining** Online Analytical Mining (OLAM) architecture backed by **DuckDB**, **NetworkX**, **MLxtend**, **Plotly**, and **Streamlit**.

---

## Architecture & Workflow (Figure 9)

The pipeline maps operational customer service records into subject-oriented OLAP data marts, executes conditional Knowledge Discovery Task (KDT) branches gated by Mining Rule $R_p$, mines association rules via Apriori, and merges heterogeneous branch outputs into a queryable **Knowledge Visualization Data Mart (KVDM, cube $L$)**.

```mermaid
flowchart LR
    RAW["E-Commerce CSP Dataset<br/>(Kaggle CSV or Synthetic Fallback)"] -->|MMF| DH["D_h: Product & Order Mart"]
    RAW -->|MMF| DK["D_k: Customer Info Mart"]
    RAW -->|MMF| DW["D_w: Delayed Orders Mart"]

    subgraph Upper ["Upper Branch (Product, Time & Delays)"]
        DH -->|Q_t| OI["O_i (OLAP View)"]
        OI --> RP{"R_p: Max Regional<br/>Return+Cancel > Threshold?"}
        RP -->|FALSE| AY["A_y: Apriori<br/>(Reasons & Weekdays)"]
        RP -->|TRUE| QL["Q_l: Partition<br/>DS(Q_l) Weekend vs Weekday"]
        QL -->|DS_Ql JOIN D_w| OF["O_f (MCFE Join)"]
        DW --> OF
        OF --> AG["A_g: Apriori -> O_g"]
        OF --> INTER["O_f ∩ O_g<br/>(Matched Orders & Revenue at Risk)"]
        AG --> INTER
    end

    subgraph Lower ["Lower Branch (Customer Demographics)"]
        DK -->|Q_o| OJ["O_j (Customer View)"]
        OJ --> QS["Q_s: Age Partition"]
        QS -->|"DS(Q_s): Age > 40"| ASPOS["Apriori<br/>(Spending vs Cancellations)"]
        QS -->|"¬DS(Q_s): Age <= 40"| ASNEG["Apriori<br/>(Education vs Cancellations)"]
        ASPOS --> COMB["Combine Lower"]
        ASNEG --> COMB
    end

    AY --> MEF["MEF (Ensembling)"]
    INTER --> MEF
    COMB --> MEF
    MEF --> KVDM["KVDM Cube (L)"]
```

### Core Framework Components

* **Multidimensional Mapping Function (`MMF`)** — [`mre_kdd/olap/mmf.py`](mre_kdd/olap/mmf.py):
  Builds three DuckDB data marts from the 20-column Kaggle CSP schema:
  * `D_h`: Product & order records (categories, regions, pricing tiers, returns, cancellations, complaints, CSAT).
  * `D_k`: Customer-level aggregations and demographics (`total_spending`, `cancellation_rate`, `age_group`, `education_level`).
  * `D_w`: Orders experiencing support response SLA breaches or delivery transit delays.
* **Multidimensional Cubing Functions (`MCF`)** — [`mre_kdd/olap/mcf.py`](mre_kdd/olap/mcf.py):
  Implements all six formal OLAP operators in DuckDB SQL:
  1. View Extraction ($\mathcal{V}$)
  2. Range Aggregate ($\mathcal{Q}$)
  3. Top-$K$ ($\mathcal{K}$)
  4. Drill-down ($\mathcal{U}$)
  5. Roll-up ($\mathcal{R}$)
  6. Pivot ($\mathcal{P}$)
* **Extended Cubing Functions (`MCFE`)** — [`mre_kdd/olap/mcfe.py`](mre_kdd/olap/mcfe.py):
  Implements both multi-mart join strategies (`transform_then_join` and `join_then_transform`), complementary view partitioning (`DS(Q)` vs `¬DS(Q)`), and rule-view intersection ($O_f \cap O_g$).
* **Knowledge Discovery Engine (`KDF` / `KDT`)** — [`mre_kdd/engine/kdf.py`](mre_kdd/engine/kdf.py), [`mre_kdd/engine/kdt.py`](mre_kdd/engine/kdt.py):
  NetworkX-backed DAG scheduler supporting conditional Mining Rule (`R_p`) routing, skipped/executed node tracking, and execution metrics.
* **Association Rule Mining (`AprioriMiner`)** — [`mre_kdd/mining/apriori_miner.py`](mre_kdd/mining/apriori_miner.py):
  MLxtend Apriori wrapper encoding categorical OLAP dimensions into boolean `attr=value` baskets and computing `support`, `confidence`, `lift`, `leverage`, and `conviction`.
* **Ensemble & Knowledge Cube (`MEF` / `KVDM`)** — [`mre_kdd/ensemble/mef.py`](mre_kdd/ensemble/mef.py), [`mre_kdd/ensemble/kvdm.py`](mre_kdd/ensemble/kvdm.py):
  Harmonizes active branch outputs, computes a weighted `interest_score` ($0.25 \cdot \text{support} + 0.35 \cdot \text{confidence} + 0.40 \cdot \text{lift}$ normalized), and stores the unified rules in DuckDB table `KVDM_L` for slice/dice, roll-up, and recommendation extraction.

---

## Project Structure

```text
MRE-KDD/
├── app.py                        # Interactive KBMiner Streamlit dashboard (3 tabs)
├── run_pipeline.py               # CLI pipeline runner & JSON snapshot exporter
├── index.html                    # Static web dashboard reading public/mre_kdd_snapshot.json
├── pyproject.toml                # Project metadata & pytest configuration
├── requirements.txt              # Python dependencies
├── package.json / vite.config.ts # Vite dev server for the static HTML viewer
├── public/
│   └── mre_kdd_snapshot.json     # Precomputed R_p=TRUE / R_p=FALSE snapshot for index.html
├── mre_kdd/
│   ├── data/loader.py            # Kaggle 20-column CSV loader + synthetic fallback generator
│   ├── olap/
│   │   ├── mmf.py                # Data mart builder (D_h, D_k, D_w)
│   │   ├── mcf.py                # 6 atomic OLAP operators (V, Q, K, U, R, P)
│   │   └── mcfe.py               # Multi-mart joins, partitioning, O_f ∩ O_g intersection
│   ├── mining/apriori_miner.py   # MLxtend Apriori wrapper
│   ├── engine/
│   │   ├── kdf.py                # KDF nodes, context, and Mining Rule R_p evaluator
│   │   └── kdt.py                # NetworkX DAG engine & Case Study 1 pipeline
│   └── ensemble/
│       ├── mef.py                # Multidimensional Ensembling Function (MEF)
│       └── kvdm.py               # DuckDB-backed KVDM cube L
└── tests/
    ├── test_olap.py              # Loader, MMF, MCF (6 operators), MCFE join & intersection tests
    ├── test_kdt.py               # KDT DAG tests for R_p=TRUE and R_p=FALSE paths
    └── test_ensemble_e2e.py      # End-to-end MEF + KVDM slicing, roll-up & insights tests
```

---

## Setup & Installation

**Prerequisites:** Python `>= 3.11` (and optionally Node.js if using the static Vite viewer).

```powershell
# 1. Create and activate a virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install Python dependencies
pip install -r requirements.txt
```

---

## Usage

### 1. Launch the Interactive KBMiner Dashboard (Streamlit)
```powershell
streamlit run app.py
```
Features three interactive tabs:
1. **Data Marts & OLAP Explorer**: Slice & dice, range aggregate, top-$K$, roll-up/drill-down, pivot, and compare `transform_then_join` vs `join_then_transform` across `D_h`, `D_k`, and `D_w`.
2. **KDT Workflow & Mining Rules**: Interactive Figure 9 DAG highlighting executed vs. skipped paths, regional density threshold controls for $R_p$, and $O_f \cap O_g$ revenue-at-risk inspection.
3. **KVDM Knowledge Explorer**: Slice/dice and rank ensembled rules across branches, explore support/confidence/lift bubble plots, and export filtered rules to CSV.

You can upload the Kaggle **eCommerce Customer Service Satisfaction** CSV directly in the sidebar, or run immediately with the built-in synthetic dataset generator (2,000–85,907 rows).

### 2. Run the End-to-End CLI Pipeline
Runs both `R_p = TRUE` (`threshold=0.35`) and `R_p = FALSE` (`threshold=0.70`), prints top business insights, and updates `public/mre_kdd_snapshot.json`:

```powershell
# Using synthetic fallback (default 12,000 rows)
python run_pipeline.py --rows 12000

# Using a downloaded Kaggle CSV
python run_pipeline.py --csv path\to\Customer_support_data.csv
```

### 3. View the Static Web Dashboard (Optional)
```powershell
npm install
npm run dev
```
Serves `index.html` at `http://localhost:3000` backed by `public/mre_kdd_snapshot.json`.

---

## Running Tests

```powershell
pytest -v
```

Covers schema validation, CSV round-tripping, all 6 `MCF` operators, `MCFE` join equivalence, `R_p = TRUE` / `R_p = FALSE` DAG branching, and end-to-end `KVDM` ensembling (`8 passed`).
