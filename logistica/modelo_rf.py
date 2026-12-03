"""Actividad 2: Random Forest (aprendizaje supervisado)."""
import joblib
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix,
                             classification_report)
from config import VARIABLES


def ejecutar_random_forest(datos):
    print("\n" + "=" * 65)
    print("ACTIVIDAD 2: RANDOM FOREST")
    print("=" * 65)

    X = datos[VARIABLES]
    y = datos["retraso"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y)
    print("Entrenamiento:", len(X_train))
    print("Prueba:", len(X_test))

    modelo = RandomForestClassifier(
        n_estimators=100, max_depth=18, min_samples_split=10,
        min_samples_leaf=5, class_weight="balanced",
        random_state=42, n_jobs=-1)
    print("\nENTRENANDO MODELO...")
    modelo.fit(X_train, y_train)

    pred = modelo.predict(X_test)

    print("\nRESULTADOS RANDOM FOREST")
    print("Accuracy:", accuracy_score(y_test, pred))
    print("Precision:", precision_score(y_test, pred, zero_division=0))
    print("Recall:", recall_score(y_test, pred, zero_division=0))
    print("F1-score:", f1_score(y_test, pred, zero_division=0))
    print("\nREPORTE:")
    print(classification_report(y_test, pred, zero_division=0))

    matriz = confusion_matrix(y_test, pred, labels=[0, 1])
    print("\nMATRIZ DE CONFUSION:")
    print(matriz)

    plt.figure(figsize=(7, 5))
    plt.imshow(matriz, cmap="Blues")
    plt.title("Matriz de confusion")
    plt.xlabel("Prediccion")
    plt.ylabel("Valor real")
    plt.xticks([0, 1], ["A tiempo", "Retrasado"])
    plt.yticks([0, 1], ["A tiempo", "Retrasado"])
    for i in range(2):
        for j in range(2):
            plt.text(j, i, matriz[i, j], ha="center", va="center")
    plt.tight_layout()
    plt.savefig("resultados/matriz_confusion.png")
    plt.close()

    importancias = pd.DataFrame({
        "variable": VARIABLES,
        "importancia": modelo.feature_importances_
    }).sort_values("importancia", ascending=False)
    print("\nIMPORTANCIA DE VARIABLES:")
    print(importancias)
    importancias.to_csv("resultados/importancia_variables.csv", index=False)

    joblib.dump(modelo, "modelos/random_forest.joblib")
    return modelo
