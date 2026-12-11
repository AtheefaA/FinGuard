<div align="center">

<img src="assets/banner.svg" alt="FinGuard — AI-Powered Credit Risk Prediction and Monitoring" width="100%"/>

<br/>

[![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-Random%20Forest-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![SHAP](https://img.shields.io/badge/SHAP-Explainable%20AI-8B5CF6?style=for-the-badge)](https://shap.readthedocs.io/)
[![Plotly](https://img.shields.io/badge/Plotly-Interactive-3F4F75?style=for-the-badge&logo=plotly&logoColor=white)](https://plotly.com/python/)
[![SQLite](https://img.shields.io/badge/SQLite-History-003B57?style=for-the-badge&logo=sqlite&logoColor=white)](https://www.sqlite.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-34D399?style=for-the-badge)](LICENSE)

**Predict · Explain · Simulate · Monitor**: an end-to-end credit risk intelligence platform.

[**🚀 Live Demo**](https://finguard-credit-risk-ai.streamlit.app/) &nbsp;·&nbsp;
[**🎬 Demo Video**](https://drive.google.com/file/d/1fjs9W5pFwEobYI9R55a6OYmaUQSgzxJ4/view?usp=sharing) &nbsp;·&nbsp;
[**🐞 Report a Bug**](https://github.com/AtheefaA/FinGuard/issues) &nbsp;·&nbsp;
[**✨ Request a Feature**](https://github.com/AtheefaA/FinGuard/issues)

</div>

<img src="assets/divider.svg" width="100%" alt=""/>

## 📑 Table of Contents

- [About the Project](#-about-the-project)
- [Key Features](#-key-features)
- [Screenshots](#-screenshots)
- [Architecture](#-architecture)
- [Tech Stack](#-tech-stack)
- [Project Structure](#-project-structure)
- [Dataset](#-dataset)
- [Methodology](#-methodology)
- [Model Performance](#-model-performance)
- [Getting Started](#-getting-started)
- [Deployment](#-deployment)
- [Usage Guide](#-usage-guide)
- [Roadmap](#-roadmap)
- [License](#-license)
- [Author](#-author)

<img src="assets/divider.svg" width="100%" alt=""/>

## 🛡️ About the Project

**FinGuard** is a machine-learning credit risk system that estimates the probability that a customer will experience **serious financial delinquency (90+ days past due) within the next two years**.

Lenders need more than a score: they need to know **why** a customer is risky, **what would change** the outcome, and whether the model is **still reliable** months after deployment. FinGuard brings all of that together in one interactive dashboard:

- A tuned **Random Forest** classifier produces the default probability.
- **SHAP (SHapley Additive exPlanations)** breaks every prediction into per-feature contributions.
- A **What-If simulator**, **risk segmentation**, **drift monitoring**, **PDF reporting** and a **searchable prediction history** turn the model into a decision-support tool.

<img src="assets/pipeline.svg" width="100%" alt="FinGuard pipeline: customer data → preprocessing → Random Forest → SHAP explainer → dashboard and reports"/>

<img src="assets/divider.svg" width="100%" alt=""/>

## ✨ Key Features

### 👤 1. Customer Risk Prediction
Enter a customer's financial profile and get an instant **default probability**, an animated **risk gauge**, a **Low / Medium / High** risk band and the predicted class. Every prediction is saved automatically to the history database.

### 🧪 2. What-If Risk Simulator
Start from the latest prediction, a saved record or the training medians, **change any input** and compare the baseline and the scenario side by side.

<img src="assets/whatif.svg" width="100%" alt="What-If Simulator: baseline vs scenario risk gauges"/>

- Probability change in percentage points and relative %, plus the risk-band transition
- **SHAP driver comparison** showing which features moved and by how much
- **Sensitivity curve**: sweep one feature across its real training range (1st–99th percentile) and see exactly where the customer crosses the decision threshold
- Save scenarios, export them as PDF, or send them back to the prediction form

### 🧠 3. Explainable AI with SHAP
Every prediction comes with an interactive SHAP waterfall, the classic SHAP plot and a full contribution table.

<img src="assets/shap.svg" width="100%" alt="SHAP explanation: red bars raise risk, green bars lower it"/>

### 📄 4. Professional PDF Reports
Generate a branded, downloadable report for any customer, from the Prediction page, the What-If simulator or any saved record. It includes:
- Prediction summary, risk band and decision threshold
- Probability chart with the Low / Medium / High zones
- SHAP contribution chart and top-10 driver table
- Customer inputs and a responsible-use disclaimer

### 🧭 5. Customer Segmentation
Score an entire portfolio with the model and classify every customer into **Low**, **Medium** or **High Risk**.

<img src="assets/segments.svg" width="100%" alt="Customer segmentation into Low, Medium and High risk"/>

- Three portfolio sources: **training portfolio (scored live)**, **validation predictions** or **saved history**
- Adjustable segment cut-offs with animated segment cards
- Predicted vs **actual default rate** per segment
- **Segment profile heatmap** (z-scores vs the portfolio), feature explorer scatter and box plots
- Drill-down table of the riskiest customers with CSV export

### 📡 6. Model Monitoring
Production-style monitoring so you know when the model needs attention.

<img src="assets/monitoring.svg" width="100%" alt="Model monitoring: prediction trends and PSI data drift"/>

| Monitor | What it tracks |
|---|---|
| **Prediction trends** | Volume, average probability and high-risk share (hourly / daily / weekly) |
| **Risk mix** | Low / Medium / High distribution over time |
| **Score drift** | Live score distribution vs validation (PSI) |
| **Feature drift** | Population Stability Index + Kolmogorov–Smirnov test per feature vs the training data |
| **Live performance** | Accuracy, precision, recall and ROC-AUC on predictions whose real outcome has been labelled |
| **Calibration** | Predicted probability vs observed default rate |
| **Threshold trade-off** | Precision, recall, F1 and flagged share across thresholds |

### 🗂️ 7. Prediction History
A persistent **SQLite** log of every prediction, including inputs and SHAP values.
- 🔎 Search by reference, note or ID
- 🎚️ Filter by risk level, source, date range, probability range and outcome
- ✏️ Edit notes and label **real outcomes** (feeds live performance monitoring)
- ⚖️ **Compare 2–4 predictions** side by side, inputs and SHAP drivers
- ⬇️ Export to CSV · 📄 PDF per record · 🧪 open any record in the What-If simulator

### 📊 Plus: Analytics & Performance Dashboards
Accuracy, precision, recall, F1, ROC-AUC, ROC curve, confusion matrix, feature importance, and default-rate analysis by age group, credit utilization and delinquency history.

> All charts and numbers in the app come from the trained model, the SHAP explainer, the project datasets and the history database. The animated graphics in this README are illustrations of the interface.

<img src="assets/divider.svg" width="100%" alt=""/>

## 📸 Screenshots

<!-- Add your own screenshots to docs/screenshots/ with these names -->
| Dashboard | Customer Prediction |
|:---:|:---:|
| ![Dashboard](docs/screenshots/dashboard.png) | ![Prediction](docs/screenshots/prediction.png) |
| **What-If Simulator** | **Prediction History** |
| ![What-If](docs/screenshots/whatif.png) | ![History](docs/screenshots/history.png) |
| **Customer Segmentation** | **Model Monitoring** |
| ![Segmentation](docs/screenshots/segmentation.png) | ![Monitoring](docs/screenshots/monitoring.png) |

<img src="assets/divider.svg" width="100%" alt=""/>

## 🏗️ Architecture

```mermaid
flowchart LR
    U([👤 Analyst]) --> UI[Streamlit Dashboard<br/>app.py]

    subgraph Core["🧠 ML Core"]
        M[(Random Forest<br/>finguard_complete.pkl)]
        X[SHAP TreeExplainer]
    end

    subgraph Modules["⚙️ Modules"]
        DB[fg_db.py<br/>SQLite history]
        AN[fg_analytics.py<br/>drift · calibration · segments]
        RP[fg_report.py<br/>PDF reports]
    end

    subgraph Data["📁 Data"]
        T[(train_cleaned.csv)]
        V[(finguard_validation.csv)]
        FI[(feature_importance.csv)]
        H[(finguard_history.db)]
    end

    UI --> M --> X --> UI
    UI <--> DB <--> H
    UI --> AN
    UI --> RP --> PDF[[📄 PDF Report]]
    T --> AN
    V --> AN
    FI --> UI
```

<img src="assets/divider.svg" width="100%" alt=""/>

## 🧰 Tech Stack

| Layer | Technologies |
|---|---|
| **Language** | ![Python](https://img.shields.io/badge/-Python-3776AB?logo=python&logoColor=white) |
| **Machine learning** | ![scikit-learn](https://img.shields.io/badge/-scikit--learn-F7931E?logo=scikitlearn&logoColor=white) ![Joblib](https://img.shields.io/badge/-Joblib-4B5563) |
| **Explainability** | ![SHAP](https://img.shields.io/badge/-SHAP-8B5CF6) |
| **Data** | ![Pandas](https://img.shields.io/badge/-Pandas-150458?logo=pandas&logoColor=white) ![NumPy](https://img.shields.io/badge/-NumPy-013243?logo=numpy&logoColor=white) ![SciPy](https://img.shields.io/badge/-SciPy-8CAAE6?logo=scipy&logoColor=white) |
| **Visualization** | ![Plotly](https://img.shields.io/badge/-Plotly-3F4F75?logo=plotly&logoColor=white) ![Matplotlib](https://img.shields.io/badge/-Matplotlib-11557C) |
| **App & UI** | ![Streamlit](https://img.shields.io/badge/-Streamlit-FF4B4B?logo=streamlit&logoColor=white) custom CSS (glassmorphism, animations) |
| **Storage** | ![SQLite](https://img.shields.io/badge/-SQLite-003B57?logo=sqlite&logoColor=white) |
| **Reporting** | ![ReportLab](https://img.shields.io/badge/-ReportLab-E11D48) |

<img src="assets/divider.svg" width="100%" alt=""/>

## 📁 Project Structure

```text
FinGuard/
├── dashboard/
│   ├── app.py                    # Streamlit app: 9 pages, UI and orchestration
│   ├── fg_db.py                  # SQLite prediction history (save, load, edit, export)
│   ├── fg_analytics.py           # PSI / KS drift, calibration, threshold sweep, segments
│   ├── fg_report.py              # PDF report builder (ReportLab + Matplotlib)
│   └── data/
│       ├── finguard_validation.csv
│       ├── feature_importance.csv
│       └── finguard_history.db   # created automatically (git-ignored)
├── models/
│   └── finguard_complete.pkl     # model + threshold + features + medians
├── data/
│   └── processed/
│       └── train_cleaned.csv
├── notebooks/                    # EDA, training and evaluation
├── assets/                       # README graphics
├── requirements.txt
└── README.md
```

<img src="assets/divider.svg" width="100%" alt=""/>

## 📚 Dataset

FinGuard uses the **Give Me Some Credit** credit-scoring dataset (Kaggle). The target is `SeriousDlqin2yrs`, which is 1 when the borrower became 90+ days past due within two years.

| Feature | Description |
|---|---|
| `RevolvingUtilizationOfUnsecuredLines` | Share of unsecured credit limits currently used |
| `age` | Borrower age in years |
| `NumberOfTime30-59DaysPastDueNotWorse` | Times 30–59 days past due in the last 2 years |
| `DebtRatio` | Monthly debt payments ÷ monthly gross income |
| `MonthlyIncome` | Monthly income |
| `NumberOfOpenCreditLinesAndLoans` | Open loans and lines of credit |
| `NumberOfTimes90DaysLate` | Times 90+ days late |
| `NumberRealEstateLoansOrLines` | Mortgage and real-estate loans |
| `NumberOfTime60-89DaysPastDueNotWorse` | Times 60–89 days past due in the last 2 years |
| `NumberOfDependents` | Number of dependents |

<img src="assets/divider.svg" width="100%" alt=""/>

## 🔬 Methodology

1. **Data preparation**: cleaning, outlier handling and median imputation of missing values (`MonthlyIncome`, `NumberOfDependents`).
2. **Exploratory analysis**: default rates by age, utilization and delinquency history.
3. **Modeling**: Logistic Regression baseline vs **Random Forest** (selected).
4. **Class imbalance & threshold tuning**: the decision threshold is optimized to balance recall (catching defaulters) against precision (avoiding false alarms), instead of using the default 0.5.
5. **Explainability**: SHAP `TreeExplainer` for local (per-customer) and global explanations.
6. **Deployment & monitoring**: Streamlit dashboard with drift detection and outcome tracking.

**Risk bands** (with decision threshold *t*):

| Band | Rule |
|---|---|
| 🟢 Low Risk | probability < *t* / 2 |
| 🟡 Medium Risk | *t* / 2 ≤ probability < *t* |
| 🔴 High Risk | probability ≥ *t* |

**Drift rules**: PSI < 0.10 means stable · 0.10–0.25 means moderate shift · ≥ 0.25 means significant shift. Drift statistics are shown once at least 30 live predictions have been collected.

<img src="assets/divider.svg" width="100%" alt=""/>

## 📈 Model Performance

<!-- Copy these values from the app's "Model Performance" page -->
| Metric | Random Forest (validation) |
|---|:---:|
| Accuracy | `xx.xx%` |
| Precision | `xx.xx%` |
| Recall | `xx.xx%` |
| F1 Score | `xx.xx%` |
| ROC-AUC | `xx.xx%` |
| Decision threshold | `0.xx` |

<img src="assets/divider.svg" width="100%" alt=""/>

## 🚀 Getting Started

### Prerequisites
- Python **3.10 or 3.11**
- pip and Git

### Installation

```bash
# 1. Clone the repository
git clone https://github.com/AtheefaA/FinGuard
cd FinGuard

# 2. Create and activate a virtual environment
python -m venv venv
# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Launch the dashboard
streamlit run dashboard/app.py
```

The app opens at **http://localhost:8501**. The prediction history database is created automatically on first run.

<img src="assets/divider.svg" width="100%" alt=""/>

## ☁️ Deployment

FinGuard deploys for free on **Streamlit Community Cloud**:

1. Push the repository to GitHub (files must be under 100 MB; compress the model with `joblib.dump(bundle, path, compress=3)` if needed).
2. Go to **[share.streamlit.io](https://share.streamlit.io)**, then **Create app**.
3. Select the repository, branch `main` and main file `dashboard/app.py`.
4. Under *Advanced settings* choose **Python 3.11**, then click **Deploy**.

> ℹ️ Streamlit Cloud storage is temporary, so the SQLite history resets when the app restarts. Use a hosted database for permanent history.

<img src="assets/divider.svg" width="100%" alt=""/>

## 🧭 Usage Guide

| Step | Page | Action |
|:---:|---|---|
| 1 | 👤 **Customer Prediction** | Enter customer details and a reference, then **Predict** |
| 2 | 📄 **PDF Report** | Click **Download PDF report** |
| 3 | 🧪 **What-If Simulator** | Adjust inputs and compare risk and SHAP drivers |
| 4 | 🗂️ **Prediction History** | Search, filter, label outcomes, compare and export |
| 5 | 🧭 **Customer Segmentation** | Explore Low / Medium / High risk groups |
| 6 | 📡 **Model Monitoring** | Check trends, drift and live performance |

<img src="assets/divider.svg" width="100%" alt=""/>

## 🗺️ Roadmap

- [x] Random Forest credit risk model with threshold tuning
- [x] SHAP explainability
- [x] What-If risk simulator
- [x] PDF reports
- [x] Model monitoring and drift detection
- [x] Customer segmentation
- [x] Prediction history with outcome labelling
- [ ] User authentication and role-based access
- [ ] Hosted database (PostgreSQL) for persistent history
- [ ] REST API for batch scoring
- [ ] Gradient boosting (XGBoost / LightGBM) comparison
- [ ] Fairness and bias analysis

<img src="assets/divider.svg" width="100%" alt=""/>

## 🤝 Contributing

Contributions, issues and feature requests are welcome.

1. Fork the project
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m "Add amazing feature"`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📄 License

Distributed under the **MIT License**. See [`LICENSE`](LICENSE) for details.

## 👨‍💻 Author

**SAJARATH ATHEEFA A**

[![GitHub](https://img.shields.io/badge/GitHub-AtheefaA-181717?style=flat-square&logo=github)](https://github.com/AtheefaA)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-Connect-0A66C2?style=flat-square&logo=linkedin)]({https://www.linkedin.com/in/sajarath-atheefa-a-aa3b212a1/)
[![Email](https://img.shields.io/badge/Email-Contact-EA4335?style=flat-square&logo=gmail&logoColor=white)](mailto:atheefa1406@gmail.com)

## 🙏 Acknowledgements

- [Kaggle: Give Me Some Credit](https://www.kaggle.com/c/GiveMeSomeCredit)
- [SHAP](https://github.com/shap/shap) by Scott Lundberg
- [Streamlit](https://streamlit.io) · [Plotly](https://plotly.com) · [scikit-learn](https://scikit-learn.org)

<img src="assets/divider.svg" width="100%" alt=""/>

<div align="center">

⚠️ **Disclaimer:** FinGuard is an educational and analytical prototype. Its predictions are model estimates and must not be the sole basis for real lending decisions.

<br/>

**If you find FinGuard useful, please give it a ⭐**

</div>
