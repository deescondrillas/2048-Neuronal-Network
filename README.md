# ML 2048

Una red neuronal (hecha solo con NumPy) que aprende a jugar 2048.

## Requisitos
```
numpy
websockets
```

## Jugar
```
python server.py      # → http://127.0.0.1:8000
```
Con `weights.npz` presente, el botón **Watch AI** deja jugar a la red.

## Entrenar
```
python train.py --games 100000            # escribe weights.npz (el mejor promedio)
python train.py --games 10000 --resume    # continuar desde weights.npz
```

## Cómo funciona
- **Entrada:** cada casilla es un vector one-hot de 16 (vacía, 2, 4, …, 2¹⁵) → 256 entradas.
- **Red:** 256 → 256 (ReLU) → 1. La salida es el *valor* de un tablero: cuántos puntos espera ganar desde ahí.
- **Jugar:** para cada movimiento posible se calcula el tablero resultante; se elige el que maximiza puntos + valor. Con *lookahead* se promedia además sobre cada ficha nueva que puede aparecer.
- **Aprender (TD(0)):** después de cada movimiento, el valor del tablero anterior se acerca a `puntos del siguiente movimiento + valor del siguiente tablero`, con descenso de gradiente. Al perder, el objetivo es 0.

## Experimentos (10 000 juegos de entrenamiento)
| Capas ocultas | 2048 sin lookahead | 2048 con lookahead |
|---|---|---|
| ninguna (un perceptrón) | 0 % | 14 % |
| 64 | 12 % | 78 % |
| 128 | 12 % | 78 % |
| **256** | **25 %** | **88 %** |
| 1024 | 59 % | 96 % |
| DQN anterior (128-128) | 0 % (máx. 512) | – |

- Una capa ancha funciona mejor que varias capas: con dos capas el aprendizaje fue más lento e inestable.
- La codificación one-hot es esencial: con `log2(ficha)/16` como entrada la red no aprendió nada.
- Un solo perceptrón no pasa de ~4 000 puntos: necesita la capa oculta para combinar fichas.

## Estructura
```
├─ game_2048.py   # lógica del juego
├─ network.py     # red neuronal (forward, gradiente, guardar/cargar)
├─ trainer.py     # elección de movimientos y entrenamiento TD
├─ train.py       # entrenar desde la terminal
├─ server.py      # servidor web + websocket
├─ index.html     # interfaz
└─ weights.npz    # pesos entrenados
```
