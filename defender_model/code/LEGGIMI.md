Ordine di esecuzione (dati raw in /home/user/data/raw, download come in pitch-control-motifs/run_all.sh; episodi e modello_uscita.pkl da trova-momenti/):
1. dr_parse.py <cartella_partita> /home/user/data/dr/<id>.npz   (tracking -> array, ~30 s a partita)
2. dr_samples.py (H=10)  e  DR_H=20 dr_samples.py               (campioni ogni 0,5 s, 22 giocatori + palla)
3. dr_train.py 10 data/dr_net_v1.pt   (v1 previsione, ~10 min CPU)   -> dr_eval.py out.csv data/dr_net_v1.pt
4. dr_train2.py 15 data/dr_net2.pt    (v2 ancorato, ~14 min CPU)     -> dr_eval2.py out.csv data/dr_net2.pt
5. dr_ghost.py (v1), dr_ghost2.py <out> data/dr_net2.pt rampa|sempre|regola   (~1,5 min ciascuno)
6. dr_fig.py <ep_id> <png>
Split: test = 1959846, 1996435, 2006363, 2013725, 2015213; val = 1874553, 2017461; train = le altre 13.
Richiede torch (CPU), pyarrow, orjson, statsmodels, matplotlib.
7. Contesti (15 dic): dr_contesti.py out_dr/contesti.parquet (~1,5 min) -> dr_contesti_sum.py; dr_reale_pulito.py (misura reale con controlli + placebo)
8. Fine-tuning (15 dic): dr_fasi.py (fase per istante + b reale per fase sul train) -> dr_ft.py <nome> <usa_fase> <lambda> (3 epoche, ~3-5 min) -> dr_eval3.py, dr_b_modello.py, dr_ghost3.py <out> <pesi> <nome> <usa_fase>
