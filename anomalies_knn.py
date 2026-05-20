import pandas as pd
import numpy as np

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

# ==============================
# 1. Cargar dataset
# ==============================

df = pd.read_excel("anomalias_realista.xlsx")

# ==============================
# 2. Limpieza
# ==============================

# renombrar columna target
df = df.rename(columns={
    "anomalia(si/no)": "anomaly_flag"
})

# eliminar timestamp
df = df.drop("timestamp", axis=1)

# convertir target a entero
df["anomaly_flag"] = df["anomaly_flag"].astype(int)

print(df.head())

# ==============================
# 3. Separar variables
# ==============================

X = df.drop("anomaly_flag", axis=1)
y = df["anomaly_flag"]

# ==============================
# 4. División
# ==============================

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.3,
    random_state=42,
    stratify=y
)

# ==============================
# 5. Escalado
# ==============================

from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ==============================
# 6. Modelo KNN
# ==============================

from sklearn.neighbors import KNeighborsClassifier

knn = KNeighborsClassifier(n_neighbors=15)

knn.fit(X_train_scaled, y_train)

y_pred = knn.predict(X_test_scaled)

# ==============================
# 7. Métricas
# ==============================

from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

y_proba = knn.predict_proba(X_test_scaled)[:, 1]  # probabilidad de clase 1 (anomalía)
from sklearn.metrics import classification_report, confusion_matrix

thresholds = np.arange(0.1, 0.9, 0.1)

for t in thresholds:
    print(f"\n===== Threshold: {t:.2f} =====")

    y_pred_thresh = (y_proba >= t).astype(int)

    print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred_thresh))
    print(classification_report(y_test, y_pred_thresh))

df_results = pd.DataFrame({
    "y_real": y_test,
    "y_proba": y_proba
})

df_results.to_excel("resultados_knn.xlsx", index=False)

# ==============================
# 8. Modelo Deep Learning complementando a KNN (Stacking)
# ==============================
# Para que el DL complemente al KNN, usamos la predicción del KNN 
# como una característica adicional (feature) para la red neuronal.

# Obtener las probabilidades de KNN para el conjunto de entrenamiento y prueba
knn_proba_train = knn.predict_proba(X_train_scaled)[:, 1].reshape(-1, 1)
knn_proba_test = y_proba.reshape(-1, 1) # y_proba ya fue calculado arriba para X_test_scaled

# Concatenar las predicciones del KNN con los datos originales
# Así la red neuronal usará la "opinión" del KNN como base para tomar su decisión
X_train_augmented = np.hstack((X_train_scaled, knn_proba_train))
X_test_augmented = np.hstack((X_test_scaled, knn_proba_test))

# Convertir datos a tensores
X_train_tensor = torch.tensor(X_train_augmented, dtype=torch.float32)
y_train_tensor = torch.tensor(y_train.values, dtype=torch.float32).unsqueeze(1)
X_test_tensor = torch.tensor(X_test_augmented, dtype=torch.float32)
y_test_tensor = torch.tensor(y_test.values, dtype=torch.float32).unsqueeze(1)

# Crear DataLoader
train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)

# Definir modelo (notar que la entrada ahora es shape[1] + 1)
input_dim = X_train_augmented.shape[1]
model = nn.Sequential(
    nn.Linear(input_dim, 64),
    nn.ReLU(),
    nn.Linear(64, 32),
    nn.ReLU(),
    nn.Linear(32, 1),
    nn.Sigmoid()
)

# Definir loss y optimizer
criterion = nn.BCELoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# Entrenar modelo
epochs = 50
print("\n=== Entrenando Red Neuronal (DL) apoyada por KNN ===")
for epoch in range(epochs):
    for X_batch, y_batch in train_loader:
        optimizer.zero_grad()
        outputs = model(X_batch)
        loss = criterion(outputs, y_batch)
        loss.backward()
        optimizer.step()
    if (epoch + 1) % 10 == 0:
        print(f'Epoch {epoch+1}/{epochs}, Loss: {loss.item():.4f}')

# Predecir con el modelo complementario
with torch.no_grad():
    y_proba_dl_stacked = model(X_test_tensor).squeeze().numpy()
y_pred_dl_stacked = (y_proba_dl_stacked >= 0.5).astype(int)

# Métricas del modelo combinado
print("\n=== Resultados del Modelo Complementario (DL apoyado por KNN) ===")
print("Accuracy:", accuracy_score(y_test, y_pred_dl_stacked))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred_dl_stacked))
print("\nClassification Report:\n", classification_report(y_test, y_pred_dl_stacked))

# Guardar resultados
df_results_dl = pd.DataFrame({
    "y_real": y_test,
    "y_proba_knn": knn_proba_test.flatten(),
    "y_proba_dl_complementado": y_proba_dl_stacked
})

df_results_dl.to_excel("resultados_dl_complementario.xlsx", index=False)
print("\nResultados guardados en 'resultados_dl_complementario.xlsx'")
