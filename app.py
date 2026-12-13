
import os

os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"

import hashlib
import json
import joblib
import numpy as np
import pandas as pd
import gradio as gr

from pathlib import Path

# 2. LOAD FROZEN MODEL

BASE = Path(__file__).resolve().parent

model_dir = BASE / "02_MODEL"

model_path = (
    model_dir / "WASPADA_FINAL_BASELINE_MODEL.joblib"
)

vectorizer_path = (
    model_dir / "WASPADA_FINAL_BASELINE_VECTORIZER.joblib"
)

with open(
    model_dir / "WASPADA_FINAL_EXPERIMENT_MANIFEST.json"
) as f:
    manifest = json.load(f)

# Verify model integrity

assert hashlib.sha256(
    model_path.read_bytes()
).hexdigest() == manifest["model_sha256"]

assert hashlib.sha256(
    vectorizer_path.read_bytes()
).hexdigest() == manifest["vectorizer_sha256"]

app_model = joblib.load(model_path)
app_vectorizer = joblib.load(vectorizer_path)

assert list(app_model.classes_) == [0, 1, 2]

assert app_model.n_features_in_ == 16042

feature_names = app_vectorizer.get_feature_names_out()

print("Frozen model integrity: PASS")

# 3. LABEL CONFIGURATION

LABELS = {
    0: "Normal",
    1: "Penipuan",
    2: "Promosi"
}

RECOMMENDATIONS = {
    0: (
        "Pesan memiliki karakteristik komunikasi normal. "
        "Tetap verifikasi identitas pengirim jika pesan "
        "meminta tindakan atau informasi sensitif."
    ),
    1: (
        "Pesan memiliki karakteristik yang diasosiasikan "
        "model dengan kelas Penipuan. Jangan melakukan "
        "transfer atau membagikan data pribadi. "
        "Verifikasi melalui kanal resmi."
    ),
    2: (
        "Pesan memiliki karakteristik promosi. "
        "Periksa keaslian penyelenggara sebelum mengikuti "
        "penawaran atau membuka tautan."
    )
}

TABLE_COLUMNS = [
    "Fitur Karakter",
    "Kontribusi",
    "Pengaruh"
]

# 4. CORE PREDICTION FUNCTION

def analyze_message(message):

    message = str(message or "").strip()

    if not message:

        return (
            "### Masukkan pesan terlebih dahulu.",
            pd.DataFrame(columns=TABLE_COLUMNS),
            ""
        )

    if len(message) > 2000:

        return (
            "### Pesan terlalu panjang.",
            pd.DataFrame(columns=TABLE_COLUMNS),
            "Batas input prototipe adalah 2.000 karakter."
        )

    X = app_vectorizer.transform([message])

    if X.nnz == 0:

        return (
            "### Bukti tekstual tidak mencukupi.",
            pd.DataFrame(columns=TABLE_COLUMNS),
            "Model tidak dapat memberikan klasifikasi "
            "yang informatif untuk input ini."
        )

    prediction = int(app_model.predict(X)[0])

    scores = app_model.decision_function(X)[0]

    classes = list(app_model.classes_)

    winner = classes.index(prediction)

    runner = max(
        [j for j in range(len(classes)) if j != winner],
        key=lambda j: scores[j]
    )

    margin = float(scores[winner] - scores[runner])

    runner_label = LABELS[int(classes[runner])]

    # Contrastive explanation

    weights = (
        app_model.coef_[winner] -
        app_model.coef_[runner]
    )

    contributions = (
        X.multiply(weights).toarray().ravel()
    )

    intercept_gap = (
        app_model.intercept_[winner] -
        app_model.intercept_[runner]
    )

    reconstructed_margin = (
        contributions.sum() + intercept_gap
    )

    assert np.isclose(
        margin,
        reconstructed_margin,
        atol=1e-8
    )

    active = np.flatnonzero(
        np.abs(contributions) > 1e-12
    )

    order = active[
        np.argsort(
            -np.abs(contributions[active])
        )
    ][:10]

    explanation = []

    for idx in order:

        value = float(contributions[idx])

        explanation.append({
            "Fitur Karakter": repr(feature_names[idx]),
            "Kontribusi": round(value, 6),
            "Pengaruh": (
                "Mendukung kelas prediksi"
                if value > 0
                else "Mendukung kelas pembanding"
            )
        })

    explanation_df = pd.DataFrame(
        explanation,
        columns=TABLE_COLUMNS
    )

    # Prediction summary

    result = f"""
## Hasil Deteksi: {LABELS[prediction]}

**Kategori pembanding:** {runner_label}

**Decision margin:** {margin:.4f}

**Rekomendasi keamanan**

{RECOMMENDATIONS[prediction]}

> Hasil merupakan prediksi model, bukan verifikasi
> keaslian pesan atau bukti terjadinya penipuan.
"""

    # Decision scores

    score_text = "### Skor Keputusan Model\n\n"

    for c, score in zip(classes, scores):

        score_text += (
            f"- **{LABELS[int(c)]}:** "
            f"{score:.4f}\n"
        )

    score_text += (
        "\nSkor keputusan LinearSVC bukan "
        "probabilitas yang terkalibrasi."
    )

    return result, explanation_df, score_text


# 5. BASIC FUNCTIONAL TESTING

test_examples = [
    "Besok rapat dimulai pukul sembilan pagi.",
    "Dapatkan diskon pembelian produk hari ini.",
    "Ada permintaan pembayaran yang mencurigakan."
]

for sample in test_examples:

    result, features, scores = analyze_message(sample)

    assert isinstance(result, str)
    assert isinstance(features, pd.DataFrame)
    assert len(features) <= 10

empty_result = analyze_message("")

assert "Masukkan pesan" in empty_result[0]

print("Basic functional testing: PASS")

# 6. CREATE APPLICATION

with gr.Blocks(
    title="WASPADA - Fraud Detection System"
) as demo:

    gr.Markdown("""
# WASPADA
### Intelligent Fraud Detection System

Sistem deteksi pesan mencurigakan berbahasa Indonesia
berbasis Character TF-IDF dan Linear Support Vector Machine.

**Universitas Lampung | Research Project 2026**
""")

    gr.Markdown("""
| Test Accuracy | Macro F1 | Recall Penipuan |
|---:|---:|---:|
| 94,76% | 94,27% | 94,64% |

*Evaluasi menggunakan 191 SMS berlabel dari dataset penelitian.*
""")

    message_input = gr.Textbox(
        label="Masukkan isi pesan",
        placeholder="Ketik pesan simulasi di sini...",
        lines=6
    )

    with gr.Row():

        analyze_button = gr.Button(
            "Analisis Pesan",
            variant="primary"
        )

        reset_button = gr.Button(
            "Hapus Pesan"
        )

    result_output = gr.Markdown()

    with gr.Row():

        explanation_output = gr.Dataframe(
            headers=TABLE_COLUMNS,
            interactive=False,
            label="10 Fitur dengan Kontribusi Terbesar"
        )

        score_output = gr.Markdown()

    analyze_button.click(
        fn=analyze_message,
        inputs=message_input,
        outputs=[
            result_output,
            explanation_output,
            score_output
        ]
    )

    reset_button.click(
        fn=lambda: (
            "",
            "",
            pd.DataFrame(columns=TABLE_COLUMNS),
            ""
        ),
        outputs=[
            message_input,
            result_output,
            explanation_output,
            score_output
        ]
    )

    gr.Examples(
        examples=[[x] for x in test_examples],
        inputs=message_input
    )

    gr.Markdown("""
---

### Tentang penelitian

- Dataset: 1.142 SMS berbahasa Indonesia.
- Model: Linear Support Vector Machine.
- Representasi: Character TF-IDF.
- Jumlah fitur: 16.042.
- Pengujian manipulasi: 15 skenario validasi.
- Konsistensi prediksi: 98,93%.
- Rata-rata kemiripan penjelasan: 95,57%.

### Tim Peneliti

Mochamad Effan Syah

Tua Bernando Nainggolan

Universitas Lampung

**Catatan:** WASPADA merupakan prototipe penelitian.
Gunakan pesan simulasi dan jangan memasukkan data pribadi,
OTP, nomor rekening, atau informasi rahasia.
""")



if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=int(os.environ.get("PORT", "7860")),
        share=False,
        show_error=False
    )
