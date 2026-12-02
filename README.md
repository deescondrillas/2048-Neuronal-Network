# ML 2048

---

```
2048
```

---

## Requisitos
```
numpy
websockets
```
> [python ui/server.py](http://127.0.0.1:8000)

## Entrenar
```
python train.py --games 3000            # DQN headless -> models/best_model.npz
python train.py --games 3000 --resume   # continuar desde el mejor modelo
```
Con un modelo guardado, el botón **Watch AI** de la UI deja jugar a la red.

---

## Estructura
```diff
📂 2048-neural-net/
├─ README.md               # with requirements; numpy, websockets
├─ train.py                # Entry point to run headless training
│
├─ 📂 engine/
│  └─ game_2048.py        # Headless 4x4 NumPy game logic
│
├─ 📂 nn/
│  ├─ network.py          # From-scratch NumPy MLP (forward pass, save/load)
│  └─ trainer.py          # Genetic Algorithm or DQN training loop
│
├─ 📂 models/
│  └─ best_model.npz      # Saved weights of the best-performing network
│
└─ 📂 ui/
   ├─ server.py
   └─ index.html
```
