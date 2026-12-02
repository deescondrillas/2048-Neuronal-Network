#!/bin/zsh
#  Franco De Escondrillas ft. Claude Code · 2026-12-02
# Reproduce los experimentos del paso 1 (resultados en logs/). Uso: ./run.sh [probe|a|b|eval]
# Cada grupo corre en paralelo, un proceso por núcleo. PY=/ruta/a/python para otro intérprete.
PY=${PY:-python3}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
cd "${0:A:h}"
td() { name=$1; games=$2; shift 2; $PY td.py "$@" --games $games --out logs/$name > logs/$name.log 2>&1 }

case $1 in
  probe)  # tasa de aprendizaje, 1 000 juegos
    for lr in 0.003 0.01 0.03; do
      td probe_h64_$lr 1000 --hidden 64 --lr $lr --every 250 &
      td probe_h128x2_$lr 1000 --hidden 128 128 --lr $lr --every 250 &
    done
    td probe_lin_0.003 1000 --lr 0.003 --every 250 &
    td probe_lin_0.03 1000 --lr 0.03 --every 250 &
    ;;
  a)  # fase A: arquitecturas, 10 000 juegos, lr 0.01
    td A_lin 10000 --lr 0.01 &
    for h in 32 64 128 256; do td A_h$h 10000 --hidden $h --lr 0.01 & done
    td A_h64x2 10000 --hidden 64 64 --lr 0.01 &
    td A_h128x2 10000 --hidden 128 128 --lr 0.01 &
    td A_h256x2 10000 --hidden 256 256 --lr 0.01 &
    ;;
  b)  # fase B: codificación log, lr menor, más ancho, velocidad con objetos Perceptron
    # (D_128x2 y D_256x3 son el DQN anterior: train.py del commit 83028ac con --hidden 128 128 / 256 256 256)
    td A_log_h256 10000 --hidden 256 --encoding log --lr 0.01 &
    td B_h256_lr003 10000 --hidden 256 --lr 0.003 &
    td B_h512 10000 --hidden 512 --lr 0.01 &
    td B_h1024 10000 --hidden 1024 --lr 0.01 &
    $PY td_perceptron.py --hidden 256 --games 300 > logs/P_h256.log 2>&1 &
    ;;
  eval)  # 100 juegos sin lookahead, 50 con lookahead
    for n in A_lin A_h64 A_h128 A_h256 B_h512 B_h1024 B_h256_lr003; do
      e=E_${n#A_}
      $PY evaluate.py logs/$n.npz > logs/${e}_greedy.log &
      $PY evaluate.py logs/$n.npz --games 50 --search > logs/${e}_search.log &
    done
    ;;
  *) echo "uso: ./run.sh [probe|a|b|eval]"; exit 1 ;;
esac
wait
