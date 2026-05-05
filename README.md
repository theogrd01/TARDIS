# TARDIS Dashboard — Predicting the Unpredictable

Interactive Streamlit dashboard for visualizing SNCF train delay data and predicting delay durations using a trained machine learning model.

---

## 🎓 Academic Context

Group project.
Completed with Mattéo François and Mathieu Helfer.
Project carried out at my school, Epitech.

Date of the project: 23/02/2026.

---

## Prerequisites

- Python 3.9+
- The `cleaned_dataset.csv` file generated from `tardis_eda.ipynb`
- The `model.pkl` (or `model.joblib`) file generated from `tardis_model.ipynb`

---

## Installation

**1. Clone the repository**

```bash
git clone <your-repo-url>
cd tardis
```

**2. Install dependencies**

```bash
pip install -r requirements.txt
```

> It is recommended to use a virtual environment:
> ```bash
> python -m venv .venv
> source .venv/bin/activate  # Linux/macOS
> .venv\Scripts\activate     # Windows
> pip install -r requirements.txt
> ```

---

## Usage

Make sure `cleaned_dataset.csv` and `model.pkl` are present at the root of the project, then run:

```bash
streamlit run tardis_dashboard.py
```

The app will open automatically in your browser at `http://localhost:8501`.

---

## Dashboard Features

### Delay Distribution
A chart showing the distribution of train delay durations across the dataset, helping identify the most common delay patterns.

### Summary Statistics Panel
Key metrics displayed at a glance:
- Average delay (in minutes)
- Total number of trips
- Punctuality rate (% of trains on time)

###  Delay Prediction Interface
Enter journey parameters to get an estimated delay:
- Departure station
- Arrival station
- Departure time
- Day of the week
- Train type

Click **"Predict"** to get the model's estimated delay in minutes.

###  Interactive Filters
Use the sidebar filters to narrow down the data displayed (by station, route, or time period) and dynamically update all charts and statistics.

---

## Project Structure

```
tardis/
├── tardis_eda.ipynb        # Data cleaning, EDA & feature engineering
├── tardis_model.ipynb      # Model training & evaluation
├── tardis_dashboard.py     # Streamlit dashboard (this app)
├── cleaned_dataset.csv     # Processed dataset (output of EDA notebook)
├── model.pkl               # Trained model file
├── requirements.txt        # Python dependencies
└── README.md               # This file
```

---

## Dependencies

See `requirements.txt`. Main libraries used:

| Library | Usage |
|---|---|
| `streamlit` | Dashboard framework |
| `pandas` | Data manipulation |
| `numpy` | Numerical operations |
| `matplotlib` / `seaborn` | Visualizations |
| `scikit-learn` | ML model & preprocessing |
| `joblib` | Model serialization |

---

## Notes

- The dashboard requires both `cleaned_dataset.csv` and the trained model file to function correctly. Run the notebooks in order (`tardis_eda.ipynb` → `tardis_model.ipynb`) before launching the dashboard.
