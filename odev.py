import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# 1. Veri setini aynı klasördeki CSV dosyasından oku
# (Daha önce çalıştırdığında dosya adını doğru bağlamıştın; istersen kendi .csv adını yaz)
CSV_DOSYA_ADI = "coffee-review-espresso-grinder-specs.csv"
df = pd.read_csv(CSV_DOSYA_ADI)

print("İlk 5 satır:")
print(df.head())
print("\nSütun isimleri:", df.columns.tolist())

# 2. Sınıflandırma için hedef sütunu seç ('kind' sütunu yeterli değilse 'brand' dener)
hedef_sutun = "kind"

df_temp = df.dropna(subset=[hedef_sutun]).copy()
gecerli_siniflar = df_temp[hedef_sutun].value_counts()
gecerli_siniflar = gecerli_siniflar[gecerli_siniflar >= 2].index
df_filtreli = df_temp[df_temp[hedef_sutun].isin(gecerli_siniflar)]

if len(df_filtreli) < 10 and "brand" in df.columns:
    hedef_sutun = "brand"
    df_temp = df.dropna(subset=[hedef_sutun]).copy()
    gecerli_siniflar = df_temp[hedef_sutun].value_counts()
    gecerli_siniflar = gecerli_siniflar[gecerli_siniflar >= 2].index
    df_filtreli = df_temp[df_temp[hedef_sutun].isin(gecerli_siniflar)]

df = df_filtreli.copy()
if len(df) < 5:
    raise ValueError("Sınıflandırma için yeterli satır bulunamadı. CSV dosyasındaki sütunları kontrol et.")

X = df.drop(columns=[hedef_sutun])
y = df[hedef_sutun]

# 3. Sayısal ve kategorik özellikleri ayırıp ön işleme hazırla
sayisal_sutunlar = X.select_dtypes(include=[np.number]).columns.tolist()
kategorik_sutunlar = X.select_dtypes(exclude=[np.number]).columns.tolist()

sayisal_islem = Pipeline(
    steps=[
        ("eksik_doldur", SimpleImputer(strategy="median")),
        ("olcekle", StandardScaler()),
    ]
)

kategorik_islem = Pipeline(
    steps=[
        ("eksik_doldur", SimpleImputer(strategy="most_frequent")),
        ("kodla", OneHotEncoder(handle_unknown="ignore")),
    ]
)

on_islem = ColumnTransformer(
    transformers=[
        ("sayisal", sayisal_islem, sayisal_sutunlar),
        ("kategorik", kategorik_islem, kategorik_sutunlar),
    ]
)

# 4. Algoritma parametrelerini bir değişkende tut
model_params = {
    "n_estimators": 150,
    "max_depth": 8,
    "random_state": 42,
}

# 5. Modeli eğit ve tahmin yap
model = Pipeline(
    steps=[
        ("on_islem", on_islem),
        ("siniflandirici", RandomForestClassifier(**model_params)),
    ]
)

X_egitim, X_test, y_egitim, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model.fit(X_egitim, y_egitim)
tahminler = model.predict(X_test)

# 6. Başarı metriklerini ayrı değişkenlerde tut
accuracy = accuracy_score(y_test, tahminler)
precision = precision_score(y_test, tahminler, average="weighted", zero_division=0)
recall = recall_score(y_test, tahminler, average="weighted", zero_division=0)
f1 = f1_score(y_test, tahminler, average="weighted", zero_division=0)

print(f"\nHedef Sütun: {hedef_sutun}")
print(f"Accuracy : {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall   : {recall:.4f}")
print(f"F1 Score : {f1:.4f}")
print("\nVeri tablosundan örnek satırlar:\n", df.head())
