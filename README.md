# ML + 2048

```mermaid
block-beta
  columns 38
  space:8 i001((" ")) space:20 h001((" ")) space:8
  space:38
  space:38
  space:38
  space:8 i002((" ")) space:20 h002((" ")) space:8
  space:38
  space:38
  space:38
  space:8 i003((" ")) space:20 h003((" ")) space:8
  space:38
  space:38
  space:38
  space:8 i004((" ")) space:20 h004((" ")) space:8
  space:38
  o001(" ") space:36 o002((" "))
  space:38
  space:8 i005((" ")) space:20 h005((" ")) space:8
  space:38
  space:38
  space:38
  space:8 i006((" ")) space:20 h006((" ")) space:8
  space:38
  space:38
  space:38
  space:8 i007((" ")) space:20 h007((" ")) space:8
  space:38
  space:38
  space:38
  space:8 i008((" ")) space:20 h008((" ")) space:8

  o001 --- i001
  o001 --- i002
  o001 --- i003
  o001 --- i004
  o001 --- i005
  o001 --- i006
  o001 --- i007
  o001 --- i008

  i001 --- h001
  i001 --- h002
  i001 --- h003
  i001 --- h004
  i001 --- h005
  i001 --- h006
  i001 --- h007
  i001 --- h008
  
  i002 --- h001
  i002 --- h002
  i002 --- h003
  i002 --- h004
  i002 --- h005
  i002 --- h006
  i002 --- h007
  i002 --- h008
  
  i003 --- h001
  i003 --- h002
  i003 --- h003
  i003 --- h004
  i003 --- h005
  i003 --- h006
  i003 --- h007
  i003 --- h008
  
  i004 --- h001
  i004 --- h002
  i004 --- h003
  i004 --- h004
  i004 --- h005
  i004 --- h006
  i004 --- h007
  i004 --- h008
  
  i005 --- h001
  i005 --- h002
  i005 --- h003
  i005 --- h004
  i005 --- h005
  i005 --- h006
  i005 --- h007
  i005 --- h008
  
  i006 --- h001
  i006 --- h002
  i006 --- h003
  i006 --- h004
  i006 --- h005
  i006 --- h006
  i006 --- h007
  i006 --- h008
  
  i007 --- h001
  i007 --- h002
  i007 --- h003
  i007 --- h004
  i007 --- h005
  i007 --- h006
  i007 --- h007
  i007 --- h008
  
  i008 --- h001
  i008 --- h002
  i008 --- h003
  i008 --- h004
  i008 --- h005
  i008 --- h006
  i008 --- h007
  i008 --- h008
  
  
  h001 --- o002
  h002 --- o002
  h003 --- o002
  h004 --- o002
  h005 --- o002
  h006 --- o002
  h007 --- o002
  h008 --- o002
```

---

## Requisitos & ejecución
```
pip install numpy websockets
python ui/server.py
```

---

## Entrenamiento
```
python train.py --games 100000            # Reiniciar
python train.py --games 10000 --resume    # Continuar
```

---

<p align="center"><img width="512" alt="Image 02-12-2026 at 21 27" src="https://github.com/user-attachments/assets/45de7f8e-c944-403d-8227-644f273ea0f7" /></p>

---

## Estructura
```
📂 2048-Neuronal-Network
├─ README.md
├─ train.py
├─ 📂 engine/
│  └─ game_2048.py
├─ 📂 nn/
│  ├─ network.py
│  └─ trainer.py
├─ 📂 ui/
│  ├─ index.html
│  └─ server.py
└─ 📂 results/
   ├─ weights.npz
   ├─ RESULTS.md
   ├─ train.log
   └─ 📁 experiments/
```
