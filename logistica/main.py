"""Punto de entrada: ejecuta todas las actividades en orden."""
import config
from generacion_datos import generar_datos
from modelo_rf import ejecutar_random_forest
from modelo_kmeans import ejecutar_kmeans
from verificacion import verificar


def main():
    config.inicializar()
    datos = generar_datos()
    ejecutar_random_forest(datos)
    datos, _ = ejecutar_kmeans(datos)
    if config.EJECUTAR_CNN:
        from modelo_cnn import ejecutar_cnn  # import diferido (torchvision)
        ejecutar_cnn()
    verificar(datos)


if __name__ == "__main__":
    main()
