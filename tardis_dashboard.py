import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import numpy as np
import tardis_ml


@st.cache_resource
def load_model():
    return joblib.load("model.joblib")



st.set_page_config(page_title="TARDIS Dashboard", page_icon="🚄", layout="wide")

col1, col2 = st.columns([4, 1])
with col1:
    st.title("TARDIS Dashboard")
with col2:
    st.image("image/sncf.png")

st.write("Welcome to the TARDIS Dashboard! Here you can visualize delays and predict arrival delay.")



def histogramme_retards(df: pd.DataFrame) -> None:
    st.subheader("Distribution des retards")

    delay_cols = [
        "retard moyen de tous les trains à l'arrivée",
        "retard moyen des trains en retard à l'arrivée",
        "retard moyen de tous les trains au départ",
        "retard moyen des trains en retard au départ",
    ]

    delay_cols = [c for c in delay_cols if c in df.columns]
    if not delay_cols:
        st.error("Aucune colonne de retard trouvée. Colonnes disponibles :")
        st.write(df.columns.tolist())
        return

    col1, col2 = st.columns(2)
    with col1:
        colonne = st.selectbox("Colonne à visualiser", options=delay_cols, key="hist_col")
    with col2:
        nb_bins = st.slider("Nombre de bins", 5, 50, 20, key="hist_bins")

    data = pd.to_numeric(df[colonne], errors="coerce").dropna()

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.hist(data, bins=nb_bins, edgecolor="white", linewidth=0.5)
    ax.set_title(f"Distribution — {colonne}")
    ax.set_xlabel("Retard (minutes)")
    ax.set_ylabel("Nombre de liaisons")
    ax.axvline(data.mean(), linestyle="--", linewidth=1.5, label=f"Moyenne : {data.mean():.1f} min")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    st.pyplot(fig)

    c1, c2, c3 = st.columns(3)
    c1.metric("Moyenne", f"{data.mean():.1f} min")
    c2.metric("Médiane", f"{data.median():.1f} min")
    c3.metric("Max", f"{data.max():.1f} min")


def cammembert(df: pd.DataFrame) -> None:
    st.subheader("Statistiques des causes de retard")

    causes = [
        "prct retard pour causes externes",
        "prct retard pour cause infrastructure",
        "prct retard pour cause gestion trafic",
        "prct retard pour cause matériel roulant",
        "prct retard pour cause gestion en gare et réutilisation de matériel",
        "prct retard pour cause prise en compte voyageurs (affluence, gestions psh, correspondances)",
    ]

    causes = [c for c in causes if c in df.columns]
    if not causes:
        st.error("Aucune colonne de causes trouvée. Colonnes disponibles :")
        st.write(df.columns.tolist())
        return

    sizes = [pd.to_numeric(df[c], errors="coerce").mean() for c in causes]
    labels = [
        "Externes",
        "Infrastructure",
        "Gestion trafic",
        "Matériel roulant",
        "Gestion en gare",
        "Voyageurs",
    ][: len(causes)]

    # Highlight 
    max_val = np.nanmax(sizes) if len(sizes) else 0
    explode = [0.1 if (s == max_val) else 0 for s in sizes]

    fig, ax = plt.subplots(figsize=(7, 7))
    wedges, texts, autotexts = ax.pie(
        sizes,
        labels=labels,
        autopct=lambda p: f"{p:.1f}%",
        explode=explode,
        startangle=140,
        textprops={"color": "w", "fontsize": 12},
        shadow=True,
    )
    plt.setp(autotexts, size=10, weight="bold")
    ax.set_title("Causes de retard", fontsize=14)
    ax.legend(wedges, labels, loc="lower center", bbox_to_anchor=(0.5, -0.15), ncol=3, fontsize=10)
    st.pyplot(fig)


def panneau_statistique(df: pd.DataFrame) -> None:
    st.subheader("Statistiques diverses")

    possible_cols = [
        "nombre de circulations prévues",
        "nombre de trains annulés",
        "prct retard pour causes externes",
        "prct retard pour cause infrastructure",
        "prct retard pour cause gestion trafic",
        "prct retard pour cause matériel roulant",
        "prct retard pour cause gestion en gare et réutilisation de matériel",
        "prct retard pour cause prise en compte voyageurs (affluence, gestions psh, correspondances)",
    ]

    possible_cols = [c for c in possible_cols if c in df.columns]
    if not possible_cols:
        st.error("Aucune colonne de stats trouvée. Colonnes disponibles :")
        st.write(df.columns.tolist())
        return

    col1, col2 = st.columns(2)
    with col1:
        colonne = st.selectbox("Colonne à visualiser", options=possible_cols, key="panel_col")
    with col2:
        nb_bins = st.slider("Nombre de bins", 5, 50, 20, key="panel_bins")

    data = pd.to_numeric(df[colonne], errors="coerce").dropna()

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.hist(data, bins=nb_bins, edgecolor="white", linewidth=0.5)
    ax.set_title(f"Graphique — {colonne}")
    ax.set_xlabel("Valeur")
    ax.set_ylabel("Nombre d'observations")
    ax.axvline(data.mean(), linestyle="--", linewidth=1.5, label=f"Moyenne : {data.mean():.1f}")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    st.pyplot(fig)

    c1, c2, c3 = st.columns(3)
    c1.metric("Moyenne", f"{data.mean():.1f}")
    c2.metric("Médiane", f"{data.median():.1f}")
    c3.metric("Max", f"{data.max():.1f}")

def prediction_retard(df: pd.DataFrame) -> None:
    st.subheader("Prédiction de retard (à l'arrivée)")

    model = load_model()

    expected_cols = list(getattr(model, "feature_names_in_", []))
    if not expected_cols:
        st.error(
            "Le modèle ne contient pas feature_names_in_. "
            "Ré-entraîne et re-sauvegarde model.joblib (pipeline sklearn)."
        )
        return

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        default_date = pd.to_datetime(df.get("date"), errors="coerce").min()
        default_date = default_date.date() if pd.notna(default_date) else pd.Timestamp.today().date()
        date_val = st.date_input("Date", value=default_date)

    with col2:
        service = st.selectbox("Service", options=sorted(df["service"].dropna().unique()))

    with col3:
        gare_depart = st.selectbox("Gare de départ", options=sorted(df["gare de départ"].dropna().unique()))

    with col4:
        gare_arrivee = st.selectbox("Gare d'arrivée", options=sorted(df["gare d'arrivée"].dropna().unique()))

    if st.button("Prédire le retard", key="predict_btn"):
        row = {
            "date": pd.to_datetime(date_val).strftime("%Y-%m-%d"),
            "service": service,
            "gare de départ": gare_depart,
            "gare d'arrivée": gare_arrivee,
        }

        # Fill all expected columns with medians (if available) or 0
        for c in expected_cols:
            if c in row:
                continue
            if c in df.columns:
                med = pd.to_numeric(df[c], errors="coerce").median()
                row[c] = float(med) if pd.notna(med) else 0.0
            else:
                row[c] = 0.0

        X_pred = pd.DataFrame([row], columns=expected_cols)
        pred = float(model.predict(X_pred)[0])
        st.metric("Retard prédit", f"{pred:.2f} min")



if __name__ == "__main__":
    df = pd.read_csv("cleaned_dataset.csv")
    df.columns = [c.strip().lower() for c in df.columns]

    histogramme_retards(df)
    cammembert(df)
    panneau_statistique(df)
    prediction_retard(df)