import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
st.title("Dashboard Analisis Performa Akademik Siswa")
st.write("""
Dashboard ini menampilkan hasil analisis data siswa menggunakan 
K-Means Clustering, Logistic Regression, dan Naïve Bayes Classifier.
""")
df_cluster = pd.read_csv("output/hasil_cluster_siswa.csv")
df_model = pd.read_csv("output/perbandingan_model.csv")
st.header("1. Data Hasil Clustering")
st.write("Berikut adalah data siswa yang sudah memiliki label cluster.")
st.dataframe(df_cluster.head(20))
st.header("2. Ringkasan Dataset")
st.write("Jumlah data:", df_cluster.shape[0])
st.write("Jumlah kolom:", df_cluster.shape[1])
st.header("3. Distribusi Hasil Cluster")
cluster_counts = df_cluster["Cluster"].value_counts().sort_index()
fig1, ax1 = plt.subplots()
cluster_counts.plot(kind="bar", ax=ax1)
ax1.set_title("Distribusi Hasil Cluster")
ax1.set_xlabel("Cluster")
ax1.set_ylabel("Jumlah Data")
st.pyplot(fig1)
st.header("4. Karakteristik Rata-Rata Setiap Cluster")
cluster_summary = df_cluster.groupby("Cluster")[[
    "StudyTimeWeekly",
    "Absences",
    "ParentalSupport",
    "GPA",
    "GradeClass"
]].mean()
st.dataframe(cluster_summary)
st.write("""
Interpretasi awal:
- Cluster dengan GPA lebih tinggi dan absensi lebih rendah menunjukkan kelompok siswa dengan performa akademik lebih baik.
- Cluster dengan absensi tinggi dan GPA rendah menunjukkan kelompok siswa yang lebih berisiko memiliki performa akademik rendah.
""")
st.header("5. Distribusi GradeClass")
grade_counts = df_cluster["GradeClass"].value_counts().sort_index()
fig2, ax2 = plt.subplots()
grade_counts.plot(kind="bar", ax=ax2)
ax2.set_title("Distribusi GradeClass")
ax2.set_xlabel("GradeClass")
ax2.set_ylabel("Jumlah Data")
st.pyplot(fig2)
st.header("6. Perbandingan Model Klasifikasi")
st.dataframe(df_model)
fig3, ax3 = plt.subplots()
df_model.set_index("Model").plot(kind="bar", ax=ax3)
ax3.set_title("Perbandingan Evaluasi Model")
ax3.set_ylabel("Score")
ax3.set_ylim(0, 1)
st.pyplot(fig3)
st.header("7. Kesimpulan")
st.write("""
Berdasarkan hasil evaluasi model, Logistic Regression memiliki performa yang lebih baik 
dibandingkan Naïve Bayes berdasarkan accuracy, recall, dan F1-score. 
Hasil clustering juga menunjukkan bahwa siswa dapat dikelompokkan berdasarkan pola 
absensi, waktu belajar, dukungan orang tua, GPA, dan GradeClass.
""")