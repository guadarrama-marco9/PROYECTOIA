"""Actividad 3: K-Means (aprendizaje no supervisado)."""
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from config import VARIABLES


def ejecutar_kmeans(datos):
    print("\n" + "=" * 65)
    print("ACTIVIDAD 3: K-MEANS")
    print("=" * 65)

    escalador = StandardScaler()
    X_escalado = escalador.fit_transform(datos[VARIABLES])

    modelo = KMeans(n_clusters=3, random_state=42, n_init=10)
    datos["cluster"] = modelo.fit_predict(X_escalado)

    print("\nCANTIDAD POR CLUSTER:")
    print(datos["cluster"].value_counts().sort_index())

    perfil = datos.groupby("cluster")[VARIABLES + ["retraso"]].mean()
    perfil["porcentaje_retrasos"] = (
        datos.groupby("cluster")["retraso"].mean() * 100)
    print("\nPERFILES DE CLUSTERS:")
    print(perfil)
    perfil.to_csv("resultados/perfil_clusters.csv")

    muestra = datos.sample(15000, random_state=42)
    plt.figure(figsize=(9, 6))
    plt.scatter(muestra["distancia_km"], muestra["peso_kg"],
                c=muestra["cluster"], alpha=0.5)
    plt.xlabel("Distancia km")
    plt.ylabel("Peso kg")
    plt.title("Segmentacion de envios")
    plt.savefig("resultados/segmentacion_kmeans.png")
    plt.close()

    joblib.dump(modelo, "modelos/kmeans.joblib")
    joblib.dump(escalador, "modelos/escalador.joblib")
    datos.to_csv("resultados/envios_segmentados.csv", index=False)
    return datos, modelo
