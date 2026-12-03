"""Actividad 4: Red Neuronal Convolucional (MNIST)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

EPOCAS = 5


class RedCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.pool = nn.MaxPool2d(2)
        self.relu = nn.ReLU()
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = self.pool(self.relu(self.conv1(x)))
        x = self.pool(self.relu(self.conv2(x)))
        x = x.view(x.size(0), -1)
        x = self.relu(self.fc1(x))
        return self.fc2(x)


def ejecutar_cnn():
    print("\n" + "=" * 65)
    print("ACTIVIDAD 4: CNN")
    print("=" * 65)

    dispositivo = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Dispositivo:", dispositivo)
    if dispositivo.type == "cuda":
        print(torch.cuda.get_device_name(0))

    transformacion = transforms.Compose([
        transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])
    entrenamiento = datasets.MNIST("datos/MNIST", train=True,
                                   download=True, transform=transformacion)
    prueba = datasets.MNIST("datos/MNIST", train=False,
                            download=True, transform=transformacion)
    cargador_entrenamiento = DataLoader(entrenamiento, batch_size=128,
                                        shuffle=True)
    cargador_prueba = DataLoader(prueba, batch_size=256, shuffle=False)

    modelo = RedCNN().to(dispositivo)
    perdida = nn.CrossEntropyLoss()
    optimizador = optim.Adam(modelo.parameters(), lr=0.001)

    for epoca in range(EPOCAS):
        modelo.train()
        perdida_total = 0
        for imagenes, etiquetas in cargador_entrenamiento:
            imagenes = imagenes.to(dispositivo)
            etiquetas = etiquetas.to(dispositivo)
            optimizador.zero_grad()
            error = perdida(modelo(imagenes), etiquetas)
            error.backward()
            optimizador.step()
            perdida_total += error.item()
        print(f"Epoca {epoca + 1}: "
              f"Perdida {perdida_total / len(cargador_entrenamiento):.4f}")

    modelo.eval()
    correctos = total = 0
    with torch.no_grad():
        for imagenes, etiquetas in cargador_prueba:
            imagenes = imagenes.to(dispositivo)
            etiquetas = etiquetas.to(dispositivo)
            pred = modelo(imagenes).argmax(dim=1)
            correctos += (pred == etiquetas).sum().item()
            total += etiquetas.size(0)
    accuracy_cnn = correctos / total
    print("\nACCURACY CNN:", round(accuracy_cnn * 100, 2), "%")

    imagen, etiqueta_real = prueba[0]
    with torch.no_grad():
        prediccion = modelo(imagen.unsqueeze(0).to(dispositivo)
                            ).argmax(dim=1).item()
    print("\nPREDICCION CNN")
    print("Numero real:", etiqueta_real)
    print("Numero reconocido:", prediccion)

    plt.figure(figsize=(5, 5))
    plt.imshow(imagen.squeeze().numpy() * 0.3081 + 0.1307, cmap="gray")
    plt.title(f"Real: {etiqueta_real} | Predicho: {prediccion}")
    plt.axis("off")
    plt.savefig("resultados/prediccion_cnn.png")
    plt.close()

    torch.save(modelo.state_dict(), "modelos/cnn_logistica.pth")
    return modelo, accuracy_cnn
