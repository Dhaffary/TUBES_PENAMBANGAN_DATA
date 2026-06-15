from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


st.set_page_config(
    page_title="Dashboard Performa Akademik Siswa",
    page_icon="📊",
    layout="wide",
)

BASE_DIR = Path(__file__).resolve().parents[1]
DATASET_PATH = BASE_DIR / "dataset" / "Student_performance_data.csv"
CLUSTER_PATH = BASE_DIR / "output" / "hasil_cluster_siswa.csv"
MODEL_COMPARISON_PATH = BASE_DIR / "output" / "perbandingan_model.csv"

FEATURE_COLUMNS = [
    "Age",
    "Gender",
    "Ethnicity",
    "ParentalEducation",
    "StudyTimeWeekly",
    "Absences",
    "Tutoring",
    "ParentalSupport",
    "Extracurricular",
    "Sports",
    "Music",
    "Volunteering",
    "GPA",
]

GRADE_LABELS = {
    0: "A",
    1: "B",
    2: "C",
    3: "D",
    4: "F",
}


@st.cache_data
def load_dashboard_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Membaca dataset dan file keluaran yang digunakan dashboard."""
    df_raw = pd.read_csv(DATASET_PATH)
    df_cluster = pd.read_csv(CLUSTER_PATH)
    df_comparison = pd.read_csv(MODEL_COMPARISON_PATH)
    return df_raw, df_cluster, df_comparison


@st.cache_resource
def train_prediction_models(df_raw: pd.DataFrame):
    """Melatih model final untuk prediksi interaktif pada dashboard.

    Evaluasi penelitian tetap mengikuti hasil pada notebook. Untuk keperluan
    deployment, model final dilatih menggunakan seluruh dataset agar dapat
    menerima data baru dari pengguna.
    """
    X = df_raw[FEATURE_COLUMNS]
    y = df_raw["GradeClass"].astype(int)

    grade_model = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "classifier",
                LogisticRegression(max_iter=1000, random_state=42),
            ),
        ]
    )
    grade_model.fit(X, y)

    cluster_scaler = StandardScaler()
    X_cluster_scaled = cluster_scaler.fit_transform(X)
    cluster_model = KMeans(n_clusters=3, random_state=42, n_init=10)
    cluster_labels = cluster_model.fit_predict(X_cluster_scaled)

    cluster_profile_data = df_raw[["GPA", "Absences"]].copy()
    cluster_profile_data["Cluster"] = cluster_labels
    cluster_summary = cluster_profile_data.groupby("Cluster").mean()

    ordered_clusters = cluster_summary.sort_values("GPA", ascending=False).index.tolist()
    cluster_descriptions = {
        int(ordered_clusters[0]): "Performa akademik terbaik",
        int(ordered_clusters[1]): "Performa akademik sedang / cukup berisiko",
        int(ordered_clusters[2]): "Performa akademik paling rendah",
    }

    return grade_model, cluster_scaler, cluster_model, cluster_descriptions


def yes_no_selectbox(label: str, key: str) -> int:
    options = {"Tidak": 0, "Ya": 1}
    selected = st.selectbox(label, options=list(options.keys()), key=key)
    return options[selected]


try:
    df_raw, df_cluster, df_model = load_dashboard_data()
except FileNotFoundError as error:
    st.error(f"File yang dibutuhkan tidak ditemukan: {error}")
    st.stop()


grade_model, cluster_scaler, cluster_model, cluster_descriptions = train_prediction_models(
    df_raw
)

st.title("Dashboard Analisis Performa Akademik Siswa")
st.write(
    """
Dashboard ini menampilkan hasil analisis data siswa menggunakan K-Means Clustering,
Logistic Regression, dan Naïve Bayes Classifier. Dashboard juga menyediakan simulasi
prediksi GradeClass dan cluster berdasarkan data yang dimasukkan pengguna.
"""
)

st.header("1. Data Hasil Clustering")
st.write("Berikut adalah data siswa yang sudah memiliki label cluster.")
st.dataframe(df_cluster.head(20), use_container_width=True)

st.header("2. Ringkasan Dataset")
col_data, col_columns, col_clusters = st.columns(3)
col_data.metric("Jumlah Data", f"{df_cluster.shape[0]:,}".replace(",", "."))
col_columns.metric("Jumlah Kolom", df_cluster.shape[1])
col_clusters.metric("Jumlah Cluster", df_cluster["Cluster"].nunique())

st.header("3. Distribusi Hasil Cluster")
cluster_counts = df_cluster["Cluster"].value_counts().sort_index()
fig1, ax1 = plt.subplots()
cluster_counts.plot(kind="bar", ax=ax1)
ax1.set_title("Distribusi Hasil Cluster")
ax1.set_xlabel("Cluster")
ax1.set_ylabel("Jumlah Data")
ax1.tick_params(axis="x", rotation=0)
st.pyplot(fig1)
plt.close(fig1)

st.header("4. Karakteristik Rata-Rata Setiap Cluster")
cluster_summary = df_cluster.groupby("Cluster")[[
    "StudyTimeWeekly",
    "Absences",
    "ParentalSupport",
    "GPA",
    "GradeClass",
]].mean()
st.dataframe(cluster_summary.round(2), use_container_width=True)
st.write(
    """
**Interpretasi:** Cluster dengan GPA lebih tinggi dan absensi lebih rendah menunjukkan
kelompok siswa dengan performa akademik yang lebih baik. Sebaliknya, cluster dengan
absensi tinggi dan GPA rendah menunjukkan kelompok siswa yang lebih berisiko.
"""
)

st.header("5. Distribusi GradeClass")
grade_counts = df_cluster["GradeClass"].value_counts().sort_index()
fig2, ax2 = plt.subplots()
grade_counts.plot(kind="bar", ax=ax2)
ax2.set_title("Distribusi GradeClass")
ax2.set_xlabel("GradeClass")
ax2.set_ylabel("Jumlah Data")
ax2.tick_params(axis="x", rotation=0)
st.pyplot(fig2)
plt.close(fig2)

st.header("6. Perbandingan Model Klasifikasi")
st.dataframe(df_model, use_container_width=True, hide_index=True)
fig3, ax3 = plt.subplots()
df_model.set_index("Model").plot(kind="bar", ax=ax3)
ax3.set_title("Perbandingan Evaluasi Model")
ax3.set_ylabel("Score")
ax3.set_ylim(0, 1)
ax3.tick_params(axis="x", rotation=0)
st.pyplot(fig3)
plt.close(fig3)

st.header("7. Prediksi Performa Akademik Siswa")
st.write(
    "Masukkan karakteristik siswa berikut, kemudian tekan tombol **Prediksi**. "
    "Hasil yang ditampilkan merupakan simulasi berdasarkan model penelitian."
)

with st.form("prediction_form"):
    col1, col2, col3 = st.columns(3)

    with col1:
        age = st.selectbox("Usia", [15, 16, 17, 18])
        gender_map = {"Laki-laki": 0, "Perempuan": 1}
        gender_text = st.selectbox("Jenis Kelamin", list(gender_map.keys()))
        ethnicity_map = {
            "Caucasian": 0,
            "African American": 1,
            "Asian": 2,
            "Lainnya": 3,
        }
        ethnicity_text = st.selectbox("Etnis", list(ethnicity_map.keys()))
        parental_education_map = {
            "Tidak Ada": 0,
            "SMA": 1,
            "Sebagian Perguruan Tinggi": 2,
            "Sarjana": 3,
            "Pendidikan Lebih Tinggi": 4,
        }
        parental_education_text = st.selectbox(
            "Pendidikan Orang Tua", list(parental_education_map.keys())
        )
        study_time = st.slider(
            "Waktu Belajar per Minggu (jam)", 0.0, 20.0, 10.0, 0.5
        )

    with col2:
        absences = st.slider("Jumlah Absensi", 0, 29, 10)
        tutoring = yes_no_selectbox("Mengikuti Tutoring", "tutoring")
        parental_support_map = {
            "Tidak Ada": 0,
            "Rendah": 1,
            "Sedang": 2,
            "Tinggi": 3,
            "Sangat Tinggi": 4,
        }
        parental_support_text = st.selectbox(
            "Dukungan Orang Tua", list(parental_support_map.keys())
        )
        extracurricular = yes_no_selectbox(
            "Mengikuti Ekstrakurikuler", "extracurricular"
        )
        sports = yes_no_selectbox("Mengikuti Olahraga", "sports")

    with col3:
        music = yes_no_selectbox("Mengikuti Kegiatan Musik", "music")
        volunteering = yes_no_selectbox("Mengikuti Kegiatan Sukarela", "volunteering")
        gpa = st.slider("GPA", 0.0, 4.0, 2.5, 0.01)
        st.info(
            "Model prediksi menggunakan Logistic Regression karena memperoleh "
            "hasil evaluasi terbaik pada penelitian."
        )

    submitted = st.form_submit_button("Prediksi", use_container_width=True)

if submitted:
    input_data = pd.DataFrame(
        [
            {
                "Age": age,
                "Gender": gender_map[gender_text],
                "Ethnicity": ethnicity_map[ethnicity_text],
                "ParentalEducation": parental_education_map[parental_education_text],
                "StudyTimeWeekly": study_time,
                "Absences": absences,
                "Tutoring": tutoring,
                "ParentalSupport": parental_support_map[parental_support_text],
                "Extracurricular": extracurricular,
                "Sports": sports,
                "Music": music,
                "Volunteering": volunteering,
                "GPA": gpa,
            }
        ],
        columns=FEATURE_COLUMNS,
    )

    predicted_grade = int(grade_model.predict(input_data)[0])
    probabilities = grade_model.predict_proba(input_data)[0]
    confidence = float(probabilities.max())

    scaled_input = cluster_scaler.transform(input_data)
    predicted_cluster = int(cluster_model.predict(scaled_input)[0])
    cluster_description = cluster_descriptions[predicted_cluster]

    st.subheader("Hasil Prediksi")
    result_col1, result_col2, result_col3 = st.columns(3)
    result_col1.metric(
        "Prediksi GradeClass",
        f"{predicted_grade} ({GRADE_LABELS[predicted_grade]})",
    )
    result_col2.metric("Prediksi Cluster", f"Cluster {predicted_cluster}")
    result_col3.metric("Keyakinan Model", f"{confidence * 100:.2f}%")

    st.success(
        f"Siswa diprediksi memiliki **GradeClass {predicted_grade} "
        f"({GRADE_LABELS[predicted_grade]})** dan termasuk **Cluster "
        f"{predicted_cluster}**, yaitu kelompok dengan karakteristik "
        f"**{cluster_description.lower()}**."
    )

    probability_table = pd.DataFrame(
        {
            "GradeClass": [f"{grade} ({GRADE_LABELS[grade]})" for grade in range(5)],
            "Probabilitas": probabilities,
        }
    )
    st.caption("Probabilitas prediksi untuk setiap GradeClass")
    st.dataframe(
        probability_table.style.format({"Probabilitas": "{:.2%}"}),
        use_container_width=True,
        hide_index=True,
    )

st.header("8. Kesimpulan")
st.write(
    """
Berdasarkan hasil evaluasi model, Logistic Regression memiliki performa yang lebih baik
 dibandingkan Naïve Bayes berdasarkan accuracy, recall, dan F1-score. Hasil clustering
 menunjukkan bahwa siswa dapat dikelompokkan berdasarkan pola absensi, waktu belajar,
 dukungan orang tua, GPA, dan GradeClass. Fitur prediksi interaktif membantu pengguna
 mencoba data siswa baru dan melihat perkiraan GradeClass serta clusternya.
"""
)
