# ML 2048

Una red neuronal, escrita solo con NumPy, que aprende a jugar 2048 jugando contra sí misma.

> La rama `flat` tiene el mismo código en una sola carpeta y sin documentación, para leerlo de corrido.

## Requisitos
```
pip install numpy websockets
```

## Jugar
```
python ui/server.py     # → http://127.0.0.1:8000
```
Flechas o WASD para jugar. Con `results/weights.npz` presente, el botón **Watch AI** deja jugar a la red.

## Entrenar
```
python train.py --games 100000            # escribe results/weights.npz (el mejor promedio)
python train.py --games 10000 --resume    # continuar desde results/weights.npz
```
`--resume` continúa donde terminó el entrenamiento anterior: con la tasa de aprendizaje final (0.001, bajando a 0.0001) y solo reemplaza `weights.npz` si supera el mejor promedio guardado en él.
Cada 500 juegos imprime el promedio de puntos, el % de juegos que llegó a 2048, la ficha máxima y el tiempo.
Las capas ocultas y la tasa de aprendizaje se cambian en `HIDDEN` y `LR` dentro de [train.py](train.py).

## Cómo funciona

### Entrada: one-hot (256 entradas)
Cada una de las 16 casillas se convierte en 16 entradas, una por valor posible (vacía, 2, 4, …, 2¹⁵), con un 1 en la que corresponde.
Así la red puede aprender algo distinto para cada valor de ficha.

### Red: 256 → 256 (ReLU) → 1
Un perceptrón multicapa con una capa oculta. La única salida es el **valor** de un tablero: cuántos puntos espera ganar desde ahí hasta perder (en miles).

### Jugar
Para cada movimiento posible se calcula el tablero resultante *antes* de que aparezca la ficha nueva (lo único que el jugador controla). Se elige el que maximiza `puntos del movimiento + valor del tablero resultante`.

Con **lookahead** (lo usa la UI) además se promedia, sobre cada ficha que puede aparecer (2 con 90 %, 4 con 10 %), el mejor movimiento siguiente. Es un *expectimax* de un paso y multiplica el % de juegos que llegan a 2048.

### Aprender: TD(0)
Después de cada movimiento, la red ajusta el valor del tablero anterior hacia lo que acaba de observar:

```
V(tablero anterior) ← puntos del siguiente movimiento + V(siguiente tablero)
```

Al perder, el objetivo es 0. El ajuste es un paso de descenso de gradiente sobre el error cuadrático (retropropagación en [nn/network.py](nn/network.py)). La tasa de aprendizaje baja de 0.01 a 0.001 a lo largo del entrenamiento, y solo se guardan los pesos cuando el promedio de puntos mejora.

## Resultados

### Entrenamiento final (256 neuronas, 100 000 juegos, 7.9 h)
Evaluación de `results/weights.npz` en 100 juegos con semilla fija:

| | Promedio | 1024 | 2048 | 4096 | 8192 |
|---|---|---|---|---|---|
| Sin lookahead | 44 863 | 93 % | 82 % | 48 % | 0 % |
| **Con lookahead (UI)** | **74 388** | **100 %** | **100 %** | **96 %** | **3 %** |

Curva de aprendizaje (promedio de cada bloque de 500 juegos de entrenamiento, sin lookahead):

| Juegos | 5 000 | 10 000 | 20 000 | 40 000 | 60 000 | 80 000 | 100 000 |
|---|---|---|---|---|---|---|---|
| Promedio | 14 510 | 18 866 | 22 758 | 27 077 | 33 549 | 41 639 | 51 648 |
| 2048 | 13 % | 42 % | 60 % | 60 % | 71 % | 80 % | 90 % |

La curva sigue subiendo al final: más juegos todavía mejorarían la red. Registro completo en [results/train.log](results/train.log).

### Experimentos: qué hace falta para llegar a 2048
La versión anterior (DQN: 16 entradas `log2(ficha)/16`, 4 salidas, replay buffer, red objetivo, Adam) nunca pasó de la ficha 512, aunque se le dieran más juegos o más capas.

**Fase A — arquitectura** (TD, one-hot, lr 0.01, 10 000 juegos de entrenamiento). El % de 2048 se mide con 100 juegos sin lookahead y 50 juegos con lookahead.

| Capas ocultas | Promedio (últimos 500) | 2048 en entrenamiento | 2048 sin lookahead | 2048 con lookahead | Tiempo |
|---|---|---|---|---|---|
| ninguna (un perceptrón) | 4 079 | 0 % | 0 % | 14 % | 4 min |
| 32 | 11 588 | 10 % | – | – | 12 min |
| 64 | 13 969 | 18 % | 12 % | 78 % | 16 min |
| 128 | 15 973 | 26 % | 12 % | 78 % | 21 min |
| **256** | **17 815** | **38 %** | **25 %** | **88 %** | 28 min |
| 64-64 | 13 057 | 14 % | – | – | 18 min |
| 128-128 | 12 337 | 12 % | – | – | 25 min |
| 256-256 | 10 834 (colapsando) | 9 % | – | – | 37 min |

**Fase B — codificación, tasa de aprendizaje y ancho** (10 000 juegos)

| Configuración | 2048 en entrenamiento | 2048 sin lookahead | 2048 con lookahead | Tiempo |
|---|---|---|---|---|
| 256, lr 0.01 (fase A) | 38 % | 25 % | 88 % | 28 min |
| 256, lr 0.003 | 15 % | 13 % | 64 % | 29 min |
| 512, lr 0.01 | 43 % | 3 %* | 42 %* | 44 min |
| 1024, lr 0.01 | 45 % | 59 % | 96 % | 69 min |
| 256 con entrada `log2(ficha)/16` | 0 % (≈ azar) | – | – | 4 min |
| DQN anterior 128-128 | máx. 512 | – | – | 10 min |
| DQN anterior 256-256-256 | máx. 512 | – | – | 18 min |

\* Los pesos de 512 se guardaron justo después de una racha mala: con lr 0.01 los pesos oscilan. Por eso el entrenamiento final baja la tasa de aprendizaje y guarda el mejor punto, no el último.

**Conclusiones**
- **TD + one-hot** es el cambio decisivo: con 1 000 juegos ya supera todo lo que logró el DQN.
- **Una capa ancha** gana a varias capas: con dos capas el aprendizaje fue más lento e inestable.
- **Un solo perceptrón** (sin capa oculta) se estanca en ~4 000 puntos: la capa oculta es la que combina fichas en patrones.
- **El lookahead** es lo que acerca a "2048 en cada juego": con los mismos pesos pasa de ~25 % a ~88 % (y de 82 % a 100 % con la red final).
- **Objetos `Perceptron`** (una neurona a la vez) aprenden exactamente lo mismo que la versión con matrices, pero 5× más lento con 64 neuronas y 10× con 256. Por eso la red usa matrices.

Scripts y registros de cada corrida en [results/experiments/](results/experiments/) (`./run.sh probe|a|b|eval`).

## Estructura
```
├─ README.md
├─ train.py                 # entrenar desde la terminal
├─ engine/
│  └─ game_2048.py          # lógica del juego (NumPy)
├─ nn/
│  ├─ network.py            # red neuronal: forward, retropropagación, guardar/cargar
│  └─ trainer.py            # elección de movimientos (lookahead) y entrenamiento TD(0)
├─ ui/
│  ├─ server.py             # servidor web + websocket
│  └─ index.html            # interfaz
└─ results/
   ├─ weights.npz           # pesos entrenados
   ├─ train.log             # registro del entrenamiento final
   └─ experiments/          # scripts y registros de los experimentos
```
