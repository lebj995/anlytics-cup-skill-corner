# Difensori reattivi per il trova-momenti: report riassuntivo

*14-15 dicembre 2026. Codice in `codice/` (ordine di esecuzione in `codice/LEGGIMI.md`), numeri in `risultati/`.*

**In breve.** Il modello scelto (v2, "ancorato") prevede la posizione dei difensori con circa metà dell'errore della velocità costante a qualsiasi orizzonte. Ha lo stesso errore sulle partite di addestramento e su quelle mai viste, quindi non ha memorizzato le partite. Riproduce anche il co-movimento reale tra marcatore e attaccante (0,33 contro 0,37). **Si può usare** per far reagire i difensori al fantasma, con un limite da dichiarare: la reazione a un attaccante spostato *da solo* è una stima plausibile, non una misura. Con i difensori che reagiscono, il guadagno del fantasma scende da +5,7 a +4,9 punti di P(uscita) per uno spostamento di 3 m, ma resta positivo.

---

## 1. L'idea
Nel trova-momenti il "fantasma" sposta un compagno di 1-5 m e ricalcola le opzioni sicure e la probabilità di uscita dal pressing. Finora i difensori restavano fermi, quindi il guadagno era ottimista: nella realtà chi marca segue. L'obiettivo era un modello che, imparando da molte situazioni di gioco come si muovono i difensori, li sposti in modo coerente quando spostiamo l'attaccante.

## 2. Come l'abbiamo messo in pratica
- **Dati.** Tracking SkillCorner delle 20 partite a 10 Hz: 22 giocatori più la palla, un campione ogni 0,5 s, circa 170.000 istanti. Ogni istante è orientato in modo che la squadra in possesso attacchi verso destra, con la stessa convenzione del trova-momenti.
- **Divisione per partita.** 13 partite per l'addestramento, 2 di validazione per scegliere quando fermarsi, 5 di test che il modello non vede mai: 1959846, 1996435, 2006363, 2013725, 2015213. Le divido per partita e non per istante perché istanti vicini della stessa partita si somigliano troppo, e il test risulterebbe falsamente facile.
- **Architettura.** Un transformer su 23 "gettoni" (22 giocatori più la palla). Ogni gettone guarda tutti gli altri, quindi la previsione di un difensore può dipendere da attaccanti, compagni e palla. Il modello prevede una **correzione alla velocità costante**: se non impara nulla, resta almeno al livello della baseline. Si addestra su CPU in circa 15 minuti.
- **Riferimento minimo (baseline).** "Velocità costante": ogni giocatore continua con la velocità che aveva. Un modello che non la batte non sta imparando niente di utile.
- **Uso nel fantasma.** Calcolo la previsione due volte, con e senza il fantasma. La reazione di ogni difensore è la differenza tra le due, e la aggiungo alle posizioni vere. Poi ricalcolo opzioni sicure, motif e P(uscita) con le stesse funzioni del trova-momenti. Con la reazione a zero ritrovo esattamente i numeri del controfattuale originale (differenza 0), quindi il confronto è pulito.

## 3. Modelli provati e scartati
| Tentativo | Idea | Perché scartato |
|---|---|---|
| **v1, previsione pura** | Vede tutti per 1 s e prevede i 3 s dopo | Prevede bene (difensori a 3 s: errore finale 2,8 m contro 4,6 della velocità costante), ma è sordo al fantasma: spostando l'attaccante di 3 m il marcatore si muove di circa 1 cm. Usa palla e inerzia, non il singolo attaccante. Prevedere bene non basta per un controfattuale. |
| **Regola del 36%** | Il marcatore entro 8 m segue il 36% dello spostamento (co-movimento nei dati reali) | È un co-movimento: quando un attaccante devia, nello stesso momento si muovono anche compagni e palla. Applicata a un attaccante spostato da solo esagera. Resta come **limite alto**. |
| **v2 + fase di gioco come feature** | Il modello sa se la difesa è in blocco alto, medio o basso, ecc. | Nessun cambiamento in errore e reazione: il contesto lo ricava già da posizioni e palla. |
| **v2 + penalità sulla reazione** | Costringo il marcatore a seguire il 30-42% (valore reale per fase) | Ci arriva, ma l'errore sui difensori in t **triplica** (da 0,31 a 0,93 m). Il marcatore reagisce e poi torna indietro. Sui dati veri esagera il co-movimento (0,78 contro 0,33 reale). |
| **v2 + fase + penalità** | Le due cose insieme | Identica alla precedente. |

## 4. Il modello scelto: v2 "ancorato"
**Idea chiave.** Attaccanti e palla sono visti fino all'istante t, i difensori solo fino a t − 1 s (l'"ancora"). Per sapere dove sono i difensori adesso, il modello deve dedurlo da come si sono mossi attaccanti e palla nell'ultimo secondo. È proprio questo che gli insegna come la difesa reagisce all'attacco. Prevede i difensori da t fino a t + 3 s.

### 4.1 Precisione: errore di posizione dei difensori (metri)
Le misure:
- **media**: errore tipico;
- **mediana**: il caso "normale";
- **p90**: 9 volte su 10 l'errore è sotto questo valore, quindi dice quanto sono brutti i casi difficili.

Il tempo si conta dall'ultimo istante in cui il modello vede i difensori: "t" vuol dire che non li vede da 1 s.

| Insieme | Istante | v2 media | v2 mediana | v2 p90 | vel. costante media | vel. costante p90 |
|---|---|---|---|---|---|---|
| Addestramento (13 partite) | t | 0,31 | 0,24 | 0,61 | 0,57 | 1,24 |
| | t+1 s | 0,91 | 0,71 | 1,86 | 1,89 | 4,09 |
| | t+3 s | 2,71 | 2,14 | 5,53 | 5,76 | 12,14 |
| Validazione (2) | t | 0,31 | 0,25 | 0,63 | 0,59 | 1,26 |
| | t+1 s | 0,94 | 0,74 | 1,92 | 1,94 | 4,20 |
| | t+3 s | 2,84 | 2,27 | 5,75 | 5,93 | 12,46 |
| **Test (5 mai viste)** | **t** | **0,31** | **0,25** | **0,62** | 0,58 | 1,26 |
| | **t+1 s** | **0,94** | **0,73** | **1,92** | 1,91 | 4,19 |
| | t+2 s | 1,79 | 1,40 | 3,66 | 3,72 | 8,08 |
| | **t+3 s** | **2,85** | **2,26** | **5,82** | 5,83 | 12,47 |

Cosa ci dice:
- **Metà dell'errore della baseline** a ogni orizzonte, e anche nei casi difficili (p90 da 12,5 a 5,8 m a 3 s).
- **Niente sovradattamento.** Addestramento e test sono quasi uguali (2,71 contro 2,85 m a 3 s), quindi il modello ha imparato regole generali e non le singole partite.
- **Ordine di grandezza.** All'istante che usiamo nel fantasma (t, oppure t+1 s), l'errore tipico è tra 0,3 e 0,9 m, cioè meno di un passo e mezzo. Per decidere se una linea di passaggio è coperta è una precisione adeguata.

Dettaglio sul test (errore medio in t | a t+1 s):
- **Per fase.** Blocco alto 0,30 | 0,93, blocco medio 0,31 | 0,95, blocco basso 0,33 | 0,99, caotica 0,36 | 1,11, transizione 0,35 | 1,06, palla inattiva 0,45 | 1,36. Il modello è più preciso a difesa schierata, che è il caso del trova-momenti (costruzione sotto pressione), e meno preciso nel caos e sulle palle inattive.
- **Per distanza del difensore dalla palla.** 0-10 m 0,46 | 1,40, 10-20 m 0,36 | 1,12, 20-35 m 0,28 | 0,85, oltre 35 m 0,23 | 0,62. Vicino alla palla è più difficile, com'è naturale: lì i movimenti sono più bruschi.

### 4.2 Ha imparato il comportamento giusto? (validazione "di calcio")
- **Co-movimento.** Nei dati veri, quando un attaccante devia dalla sua traiettoria, il difensore più vicino (entro 8 m) devia nello stesso verso con coefficiente **0,37**. Ho tolto l'effetto di palla e squadra. Il placebo con un difensore lontano più di 20 m dà circa 0, quindi la misura è pulita. Sulle previsioni del modello lo stesso coefficiente vale **0,33**: il modello riproduce il comportamento osservato.
- **Fasi.** Nei dati il marcatore segue di più in blocco basso (0,40) e in pressing (0,38), di meno a palla inattiva (0,32) e a gioco fermo (0,29). Il modello rispetta lo stesso ordine (correlazione circa 0,7).
- **Distanza.** La reazione al fantasma cala con la distanza: mediana 0,40 m entro 5 m, 0,17 m tra 10 e 15 m, 0,05 m oltre 30 m.
- **Limite onesto.** Spostando *solo* un attaccante, il marcatore segue il 3% subito e il 12% dopo 1 s. È meno del 37% osservato, perché nei dati un attaccante che devia si porta dietro altri segnali (compagni, palla) che il fantasma non muove. La risposta a uno spostamento isolato non si può misurare dai dati, quindi la presentiamo come "reazione plausibile" con una forchetta: da v2 fino alla regola del 36%.

### 4.3 Verdetto sull'uso
**Sì, si può usare**, come motore di "reazione plausibile" dei difensori nel trova-momenti e nel video:
- è nettamente migliore della baseline;
- generalizza a partite nuove;
- riproduce il co-movimento reale e le differenze tra fasi.

**Da non usare** come prova causale di come avrebbe reagito il difensore, né per singole giocate caotiche o palle inattive, dove l'errore è più alto.

## 5. Impatto sul trova-momenti (in breve)
303 episodi organizzati delle 5 partite di test, con gli stessi spostamenti del controfattuale originale. Guadagno medio di P(uscita pulita), in punti:

| Spostamento | difensori fermi | v2 (reazione dopo 1 s) | limite alto (regola 36%) |
|---|---|---|---|
| 1 m | +2,9 | +2,3 | +2,1 |
| 2 m | +4,7 | +3,8 | +3,1 |
| **3 m** | **+5,7** | **+4,9** | **+4,0** |
| 4 m | +6,2 | +5,2 | +4,4 |
| 5 m | +6,4 | +5,5 | +4,5 |

- Con i difensori fermi il guadagno era sovrastimato del 15-30% circa. Il guadagno però **resta positivo**, quindi il messaggio "un compagno meglio posizionato apre l'uscita" regge.
- Resta vero che non è una diagnosi: il guadagno è simile nelle palle perse e nelle uscite riuscite. Questo vale con e senza reazione.
- **In singoli episodi la reazione cambia il verdetto.** Esempio nella figura `risultati/fig_difensori_reattivi.png` (2015213, 1T 42:28): P(uscita) è 21% nella realtà, sale al 35% con il fantasma e difensori fermi, e torna al 21% con i difensori reattivi. Per il video è il caso più eloquente.

## File principali
- Report di dettaglio: `report_difensori_reattivi_15dic.md`, `validazione_contesti_15dic.md`, `finetuning_fasi_15dic.md`.
- Precisione v2: `risultati/precisione_v2.csv` e `risultati/precisione_v2_dettaglio.csv`.
- Pesi del modello scelto: `risultati/dr_net2.pt`. Fantasma: `risultati/ghost_rampa.parquet`.
