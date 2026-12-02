# ML + 2048

```mermaid
block-beta
  columns 10
  i001((" ")) space space space space h001((" ")) space space space space
  space space space space space space space space space space
  i002((" ")) space space space space h002((" ")) space space space space
  space space space space space space space space space space
  i003((" ")) space space space space h003((" ")) space space space space
  space space space space space space space space space space
  i004((" ")) space space space space h004((" ")) space space space space
  space space space space space space space space space o001((" "))
  i005((" ")) space space space space h005((" ")) space space space space
  space space space space space space space space space space
  i006((" ")) space space space space h006((" ")) space space space space
  space space space space space space space space space space
  i007((" ")) space space space space h007((" ")) space space space space
  space space space space space space space space space space
  i008((" ")) space space space space h008((" ")) space space space space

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
  
  
  h001 --- o001
  h002 --- o001
  h003 --- o001
  h004 --- o001
  h005 --- o001
  h006 --- o001
  h007 --- o001
  h008 --- o001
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
