# ==================================================
# 1. MEMANGGIL LIBRARY
# ==================================================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    r2_score,
    mean_absolute_error,
    mean_squared_error,
    silhouette_score
)

# ==================================================
# 2. MEMBACA DATASET
# ==================================================
path = "https://raw.githubusercontent.com/pplonski/datasets-for-start/refs/heads/master/red-wine-quality/winequality-red.csv"
data = pd.read_csv(path)

print("LIMA DATA PERTAMA")
print(data.head())
print("\nUKURAN DATA")
print(data.shape)
print("\nINFORMASI DATA")
data.info()

# ==================================================
# 3. PEMERIKSAAN DATA
# ==================================================

# Memeriksa missing values
print("\nJUMLAH MISSING VALUES")
print(data.isnull().sum())

# Memeriksa data duplikat
print("\nJUMLAH DATA DUPLIKAT")
print(data.duplicated().sum())

# Statistik deskriptif
print("\nSTATISTIK DESKRIPTIF")
print(data.describe())

# ==================================================
# 4. PENANGANAN DATA
# ==================================================

# Menghapus data duplikat
data = data.drop_duplicates()

# Menghapus missing values jika ada
data = data.dropna()

# Mengatur ulang indeks
data = data.reset_index(drop=True)

print("\nHASIL PEMBERSIHAN DATA")
print("Jumlah Data:", data.shape[0])
print("Jumlah Variabel:", data.shape[1])
print("Jumlah Missing Values:", data.isnull().sum().sum())
print("Jumlah Data Duplikat:", data.duplicated().sum())

print("\nUKURAN DATA SETELAH PEMBERSIHAN")
print(data.shape)

# ==================================================
# 5. MENENTUKAN VARIABEL REGRESI
# ==================================================

# Variabel independen (X)
X = data.drop(columns=["quality"])

# Variabel dependen (Y)
y = data["quality"]

print("\nVARIABEL INDEPENDEN")
print(X.columns.tolist())

print("\nVARIABEL DEPENDEN")
print("quality")

# ==================================================
# 6. MEMBAGI DATA TRAINING DAN TESTING
# ==================================================

X_train, X_test, y_train, y_test = train_test_split(X, y,
    test_size=0.2,
    random_state=123
)

print("\nPEMBAGIAN DATA")
print("Data Training:", X_train.shape)
print("Data Testing :", X_test.shape)

# ==================================================
# 7. MODELLING REGRESI LINEAR
# ==================================================

model_regresi = LinearRegression()

# Melatih model
model_regresi.fit(X_train, y_train)

# Melakukan prediksi
y_pred = model_regresi.predict(X_test)

# ==================================================
# 8. EVALUASI REGRESI
# ==================================================

r2 = r2_score(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))

print("\nHASIL MODELLING REGRESI LINEAR")
print("R2 Score :", round(r2, 4))
print("MAE      :", round(mae, 4))
print("RMSE     :", round(rmse, 4))

# ==================================================
# 9. MENYIAPKAN DATA K-MEANS
# ==================================================

# Menggunakan 11 variabel karakteristik kimia
X_cluster = data.drop(columns=["quality"])

# Melakukan standardisasi
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_cluster)

# ==================================================
# 10. MENENTUKAN JUMLAH CLUSTER (ELBOW)
# ==================================================

inertia = []

for k in range(1, 11):

    kmeans = KMeans(
        n_clusters=k,
        random_state=123,
        n_init=10
    )

    kmeans.fit(X_scaled)

    inertia.append(kmeans.inertia_)

# Visualisasi Elbow Method
plt.figure(figsize=(7, 5))

plt.plot(range(1, 11),
    inertia,
    marker="o"
)

plt.xlabel("Jumlah Cluster (K)")
plt.ylabel("Inertia")
plt.title("Elbow Method - Wine Quality")
plt.xticks(range(1, 11))
plt.grid(alpha=0.3)
plt.show()

# ==================================================
# 11. EVALUASI SILHOUETTE SCORE
# ==================================================

nilai_k = range(2, 11)
silhouette = []

for k in nilai_k:

    kmeans = KMeans(
        n_clusters=k,
        random_state=123,
        n_init=10
    )

    labels = kmeans.fit_predict(X_scaled)

    score = silhouette_score(X_scaled, labels)

    silhouette.append(score)

# Menampilkan hasil evaluasi
evaluasi_cluster = pd.DataFrame({
    "Jumlah Cluster": list(nilai_k),
    "Silhouette Score": silhouette
})

print("\nHASIL EVALUASI SILHOUETTE SCORE")
print(evaluasi_cluster.round(4).to_string(index=False))

# Menentukan K berdasarkan Silhouette Score tertinggi
k_optimal = list(nilai_k)[np.argmax(silhouette)]

print("\nJUMLAH CLUSTER BERDASARKAN SILHOUETTE")
print("K Optimal:", k_optimal)

# ==================================================
# 12. MODELLING K-MEANS CLUSTERING
# ==================================================

model_kmeans = KMeans(
    n_clusters=k_optimal,
    random_state=123,
    n_init=10
)

cluster = model_kmeans.fit_predict(X_scaled)

# Menambahkan hasil cluster ke dataset
hasil_cluster = data.copy()
hasil_cluster["Cluster"] = cluster

# ==================================================
# 13. EVALUASI HASIL K-MEANS
# ==================================================

score_akhir = silhouette_score(X_scaled, cluster)

print("\nHASIL MODELLING K-MEANS")
print("Jumlah Cluster:", k_optimal)
print("Silhouette Score:", round(score_akhir, 4))

# Jumlah anggota setiap cluster
print("\nJUMLAH ANGGOTA SETIAP CLUSTER")
print(
    hasil_cluster["Cluster"]
    .value_counts()
    .sort_index()
)

# ==================================================
# 14. KARAKTERISTIK SETIAP CLUSTER
# ==================================================

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 1500)

print("\nRATA-RATA KARAKTERISTIK SETIAP CLUSTER")

rata_cluster = hasil_cluster.groupby("Cluster")[
    X_cluster.columns
].mean()

print(rata_cluster.round(3).to_string())

# Membandingkan rata-rata quality setiap cluster
print("\nRATA-RATA QUALITY SETIAP CLUSTER")

print(
    hasil_cluster.groupby("Cluster")["quality"]
    .mean()
    .round(3)
)

# ==================================================
# 15. VISUALISASI HASIL CLUSTERING
# ==================================================

# Mengubah 11 variabel menjadi 2 dimensi dengan PCA
pca = PCA(n_components=2)

X_pca = pca.fit_transform(X_scaled)

# Visualisasi cluster
plt.figure(figsize=(8, 6))

plt.scatter(
    X_pca[:, 0],
    X_pca[:, 1],
    c=cluster,
    cmap="viridis",
    alpha=0.7
)

plt.xlabel("PCA 1")
plt.ylabel("PCA 2")
plt.title("K-Means Clustering - Wine Quality")
plt.colorbar(label="Cluster")
plt.grid(alpha=0.3)
plt.show()