
import hashlib
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st

from pathlib import Path

st.set_page_config(
    page_title="WASPADA | Intelligent Fraud Detection",
    page_icon="🛡️",
    layout="centered"
)

BASE = Path(__file__).resolve().parents[1]

@st.cache_resource
def load_model():

    folder = BASE / "02_MODEL"

    manifest = json.loads(
        (folder / "WASPADA_FINAL_EXPERIMENT_MANIFEST.json").read_text()
    )

    model_path = folder / "WASPADA_FINAL_BASELINE_MODEL.joblib"

    vector_path = folder / "WASPADA_FINAL_BASELINE_VECTORIZER.joblib"

    assert hashlib.sha256(
        model_path.read_bytes()
    ).hexdigest() == manifest["model_sha256"]

    assert hashlib.sha256(
        vector_path.read_bytes()
    ).hexdigest() == manifest["vectorizer_sha256"]

    return joblib.load(model_path), joblib.load(vector_path)


model, vectorizer = load_model()

LABELS = {
    0: "Normal",
    1: "Penipuan",
    2: "Promosi"
}

# HEADER

st.title("🛡️ WASPADA")
st.subheader("Intelligent Fraud Detection System")

st.caption("Universitas Lampung | Research Project 2026")

st.write(
    "Sistem deteksi pesan mencurigakan berbahasa Indonesia "
    "berbasis Character TF-IDF dan Linear SVM."
)

a, b, c = st.columns(3)

a.metric("Test Accuracy", "94,76%")
b.metric("Macro F1", "94,27%")
c.metric("Recall Penipuan", "94,64%")

st.caption(
    "Evaluasi internal menggunakan 191 SMS berlabel."
)

st.divider()

# INPUT

st.info(
    "Gunakan pesan simulasi tanpa informasi pribadi."
)

def clear_message():
    st.session_state["message"] = ""

message = st.text_area(
    "Masukkan isi pesan",
    placeholder="Ketik pesan yang ingin diperiksa...",
    height=160,
    max_chars=2000,
    key="message"
)

a, b = st.columns(2)

analyze = a.button(
    "Analisis Pesan",
    type="primary",
    use_container_width=True
)

b.button(
    "Hapus Pesan",
    on_click=clear_message,
    use_container_width=True
)

# CLASSIFICATION

if analyze:

    if not message.strip():

        st.warning("Masukkan pesan terlebih dahulu.")

    else:

        X = vectorizer.transform([message.strip()])

        if X.nnz == 0:

            st.warning(
                "Bukti tekstual tidak mencukupi."
            )

        else:

            pred = int(model.predict(X)[0])

            scores = model.decision_function(X)[0]

            classes = list(model.classes_)

            winner = classes.index(pred)

            runner = max(
                [i for i in range(len(classes)) if i != winner],
                key=lambda i: scores[i]
            )

            margin = float(
                scores[winner] - scores[runner]
            )

            st.divider()
            st.subheader("Hasil Deteksi")

            if pred == 1:

                st.error("Prediksi model: PENIPUAN")

                st.write(
                    "Jangan melakukan transfer atau memberikan "
                    "data pribadi. Verifikasi melalui kanal resmi."
                )

            elif pred == 2:

                st.info("Prediksi model: PROMOSI")

                st.write(
                    "Periksa keaslian penyelenggara "
                    "sebelum mengikuti penawaran."
                )

            else:

                st.info("Prediksi model: NORMAL")

                st.write(
                    "Tetap verifikasi identitas pengirim "
                    "jika meminta informasi sensitif."
                )

            st.metric("Decision Margin", f"{margin:.4f}")

            st.caption(
                "Kategori pembanding: "
                + LABELS[int(classes[runner])]
            )

            st.subheader("Skor Keputusan Model")

            score_df = pd.DataFrame({
                "Kategori": [LABELS[int(i)] for i in classes],
                "Skor": scores.round(4)
            })

            st.dataframe(
                score_df,
                hide_index=True,
                use_container_width=True
            )

            st.caption(
                "Skor LinearSVC bukan probabilitas terkalibrasi."
            )

            # EXPLAINABLE AI

            weights = (
                model.coef_[winner] -
                model.coef_[runner]
            )

            contributions = (
                X.multiply(weights).toarray().ravel()
            )

            reconstructed = (
                contributions.sum()
                + model.intercept_[winner]
                - model.intercept_[runner]
            )

            assert np.isclose(
                margin, reconstructed, atol=1e-8
            )

            features = vectorizer.get_feature_names_out()

            active = np.flatnonzero(
                np.abs(contributions) > 1e-12
            )

            order = active[
                np.argsort(
                    -np.abs(contributions[active])
                )
            ][:10]

            explanation = pd.DataFrame({
                "Fitur Karakter": [
                    repr(features[i]) for i in order
                ],
                "Kontribusi": [
                    round(float(contributions[i]), 6)
                    for i in order
                ],
                "Pengaruh": [
                    "Mendukung prediksi"
                    if contributions[i] > 0
                    else "Mendukung pembanding"
                    for i in order
                ]
            })

            with st.expander(
                "Explainable AI — Kontribusi Fitur",
                expanded=True
            ):

                st.dataframe(
                    explanation,
                    hide_index=True,
                    use_container_width=True
                )

            st.warning(
                "Hasil merupakan prediksi model, bukan bukti "
                "terjadinya penipuan atau jaminan keamanan pesan."
            )

# RESEARCH INFORMATION

st.divider()

with st.expander("Tentang Penelitian WASPADA"):

    st.markdown("""
    - Dataset: 1.142 SMS berbahasa Indonesia.
    - Model: Linear Support Vector Machine.
    - Representasi: Character TF-IDF.
    - Jumlah fitur: 16.042.
    - Pengujian: 15 skenario manipulasi pada data validasi.
    - Konsistensi prediksi: 98,93%.
    - Explanation cosine similarity: 0,9557.

    Prototipe belum divalidasi secara eksternal.
    """)

st.caption(
    "Mochamad Effan Syah | Tua Bernando Nainggolan"
)

st.caption("Universitas Lampung © 2026")
