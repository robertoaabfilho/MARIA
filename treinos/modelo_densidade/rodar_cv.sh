#!/bin/bash
# Rodada com validação cruzada (5 dobras). Escolha pelo OOF; teste só para a escolhida (feito depois).
cd "$(dirname "$0")"
python3 -u treinar_densidade_cv.py --nome cv_base     --preproc padrao --amostragem nao        --epocas 12 > cv_base.log 2>&1
python3 -u treinar_densidade_cv.py --nome cv_bal      --preproc padrao --amostragem balanceada --epocas 12 > cv_bal.log 2>&1
python3 -u treinar_densidade_cv.py --nome cv_mama     --preproc mama   --amostragem nao        --epocas 12 > cv_mama.log 2>&1
python3 -u treinar_densidade_cv.py --nome cv_mama_bal --preproc mama   --amostragem balanceada --epocas 12 > cv_mama_bal.log 2>&1
grep -h "^OOF" cv_base.log cv_bal.log cv_mama.log cv_mama_bal.log
