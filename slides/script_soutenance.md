# 🎙️ Script de soutenance — notes du présentateur

> **Document privé — à NE PAS projeter.** À lire/imprimer pour toi seul.
> **41 slides** · Klouche Djedid Yacine
> *Record Linkage with Deep Learning — A Comparative Study of Eleven Siamese Architectures across Three Heterogeneous Benchmarks*

---

## ✅ Avant de commencer (check-list 5 min avant)

- [ ] Ouvrir `slides/soutenance.html` en **plein écran** (F11) dans Chrome/Edge — vérifier la connexion Internet (les libs 3D se chargent du CDN ; sans réseau, le fond 3D disparaît mais **toutes les slides restent lisibles**).
- [ ] Garder le dossier `slides/assets/` **à côté** du fichier (logo + graphes réels).
- [ ] Lancer les deux dashboards **avant** la soutenance si tu veux la démo réelle :
  `.venv/bin/python dashboard/app.py` (7860) et `.venv/bin/python dashboard/live_app.py` (7861).
- [ ] Tester la **slide 37 (démo A↔B)** : cliquer les 3 boutons une fois.
- [ ] Numéro de slide visible en bas à gauche (`x / 41`) : il t'aide à suivre ce script.
- [ ] Navigation : **molette / flèches ↑↓** · `G` pour revenir au début · les **points à droite** sautent à une partie.
- [ ] Avoir une bouteille d'eau. Respirer.

---

## 🎯 Méthode — comment présenter (10 règles)

1. **Ne lis pas les slides.** Le jury sait lire. Toi tu **racontes** ; la slide illustre.
2. **Une slide = une idée.** Dis l'idée en une phrase, développe en 2-3, transition.
3. **Regarde le jury**, pas l'écran. Balaye les 3 personnes.
4. **Rythme** : ~1,2 min/slide. En retard ? **Accélère sur l'état de l'art (5-7) et les détails (13-14, 18)**, garde le temps pour les **5 arcs (27-31)** et la **démo (37)**.
5. **Tes deux temps forts** : la **matrice de confusion (slide 23)** — « 9 faux négatifs seulement » — et la **démo live (slide 37)**. Ralentis là.
6. **Assume les limites (slide 35).** Dire « voici où ça casse et pourquoi » = signe de maîtrise. Le jury adore.
7. **Vocabulaire cohérent** : *composite* = métrique de classement ; *objectif* = precision>0.80 & recall ; *collapse* = scores match/non-match confondus. Définis-les une fois.
8. **Mains** : pose-les. Pointe l'écran pour la confusion et la démo.
9. **Si un mot t'échappe**, fais une pause d'1 seconde. Le silence est pro ; le « euh » non.
10. **Garde de la marge.** Termine sur « Je vous remercie, je suis à votre disposition pour vos questions. »

---

## ⏱️ Plan & déroulé

| Partie | Slides | Cœur du message |
|--------|--------|-----------------|
| Ouverture | 1 | qui je suis, le thème, l'accroche |
| Sommaire | 2 | les 7 parties |
| 1 · Contexte & problématique | 3–4 | doublons · coût FN>FP · objectif honnête |
| 2 · État de l'art + MIT | 5–7 | pipeline classique · ML→DL · ancrage MIT |
| 3 · Solution Siamese | 8–10 | encodeur partagé · **prétraitement** · 3 vocabulaires |
| 4 · Méthodologie | 11–21 | datasets · 11 modèles **+ techniques** · losses · MLflow · **tuning + Optuna réel** · robustesse · **défis** |
| 5 · Résultats & analyse | 22–35 | confusion · seuil · **5 arcs** · **cadre de décision** · décisions |
| 6 · Du modèle à l'usage | 36–39 | géométrie · **démo** · dashboard · active learning |
| 7 · Conclusion | 40–41 | ce que le projet prouve · perspectives |

> *Compressibles si besoin : slides 13-14 et 18.*

---

## 🎬 L'OUVERTURE (slide 1 — tu peux la dire presque mot à mot)

> « Madame la Présidente, Monsieur l'Examinateur, Monsieur mon encadreur, bonjour.
> Je vous remercie de votre présence. Je m'appelle **Klouche Djedid Yacine**, et je vais vous présenter mon
> mémoire de fin d'études, encadré par **Dr. BENKHALED Hamid Naceur**, intitulé
> *« Record Linkage with Deep Learning : une étude comparative de onze architectures Siamese sur trois
> jeux de données hétérogènes ».*
>
> Le problème est simple à énoncer : **deux enregistrements écrits différemment désignent-ils la même
> entité réelle ?** Pour y répondre, j'ai mené une étude expérimentale de grande ampleur — **onze
> architectures, quatre fonctions de perte, trois jeux de données**, soit **132 expériences** — avec une
> exigence : non pas seulement un classement, mais comprendre **pourquoi** un modèle réussit ou échoue.
> Voici comment je m'y suis pris. »

*(Respire. Passe au sommaire.)*

---

## 🗂️ SCRIPT SLIDE PAR SLIDE

### Slide 1 — Page de garde · *1′*
- Dire l'ouverture ci-dessus. Ne reste pas trop longtemps.

### Slide 2 — Sommaire · *0,5′*
- « Mon exposé suit sept parties : contexte et problématique, état de l'art, ma solution, méthodologie, résultats, une démonstration en direct, et la conclusion. »

### Slide 3 — Contexte d'étude · *2′*
- Les doublons sont **partout** : bases clients, catalogues produits, références bibliographiques.
- Le **record linkage** = décider si deux fiches désignent la **même entité réelle**.
- Exemple « Pizza Hut » : même entité, graphies différentes → il faut **apprendre la similarité**.

### Slide 4 — Problématique & objectif · *3′*  ⭐
- **Coût asymétrique FN > FP** : rater un vrai match est une perte définitive.
- **Objectif métier** : `accuracy > 0.80 ET precision > 0.80`, puis **recall maximisé**.
- Le **composite** classe — mais **peut mentir** (C > 0.85 avec precision < 0.80). Le repérer est un de mes résultats.

### Slide 5 — État de l'art : pipeline classique · *2,5′*
- **Blocking → Comparaison → Classification**. Déterministe → **Fellegi-Sunter** → ML.
- Limite : des **features faites main**, fragiles.

### Slide 6 — Du ML au deep learning · *1,5′*
- ML « features » → **representation learning**. Les **Siamois** sont conçus pour la **similarité**.

### Slide 7 — Mapping MIT 6.S191 · *1′*  (survol, NE PAS tout lire)
- « Chaque choix est ancré dans MIT 6.S191 : **L1** = fondations supervisées ; **L2** = séquences, attention, **metric learning**. »

### Slide 8 — Solution : réseaux Siamois · *2,5′*  ⭐
- Schéma de gauche à droite : A et B → **même encodeur (poids partagés)** → vecteurs **L2-normalisés** → **cosinus** → score → seuil.
- Pourquoi le cosinus : seule la **direction** porte le sens.

### Slide 9 — Prétraitement du texte · *1′*
- « Avant de découper, le texte est **normalisé** pour que deux écritures de la même chose tombent sur le **même jeton** : NFC, minuscules, retrait du HTML, espaces. »
- « Le nettoyage **épouse le domaine** : on normalise les **téléphones** pour les restaurants, on enlève le **HTML** pour Amazon ; DBLP reste **brut** (holdout). »
- « Et le **vocabulaire ne voit jamais le test** — il est construit uniquement sur le train. »

### Slide 10 — Trois vocabulaires · *1,5′*
- **char**, **n-gramme** (2-3 car.), **TF-IDF**. Montre `katsu`. Teaser : « le vocabulaire sera décisif — arc 1. »

### Slide 11 — 3 datasets & zéro fuite · *2′*  (Tableau 1)
- Restaurants (38, homogène), Amazon (588, bruité, **fiable**), DBLP (**holdout** 4448, jamais entraîné).
- **Zéro fuite** : split sur les enregistrements **avant** les paires, vocab sur le train seul.

### Slide 12 — 11 modèles, 4 familles · *1,5′*
- CNN · RNN/LSTM · BiLSTM · Attention/Transformer + 2 références. « Voyons ce que chacun met en œuvre. »

### Slide 13 — Techniques internes des 11 modèles · *1,5′*  ⭐ (compressible)
- « Même contrat — encodeur → `F.normalize` → cosinus — mais des **briques** internes différentes. »
- 3 exemples : **char_cnn** = Conv1D multi-noyaux + mix-pool + temperature ; **rnn_attention** = GRU + **self-attention multi-tête (4 têtes)** + HNM ; **char_transformer** = **encodeur Transformer** (MultiheadAttention + **Positional Encoding sinusoïdal** + BOS/EOS).

### Slide 14 — Les briques techniques · *1′*  (compressible)
- « La **multi-head attention** pondère toutes les positions en parallèle → rnn_attention & char_transformer. Le **BiLSTM** lit dans les deux sens. **R-Drop**, **HNM**, **temperature scaling**, **canal phonétique** = mes leviers de régularisation et de features. Toutes viennent de MIT 6.S191. »

### Slide 15 — 4 losses & hyperparamètres · *2′*  (Tableau 2)
- **L1** : BCE, Focal. **L2** : Contrastive, Triplet. Hyperparamètres **réglés par dataset** (pos_weight 3.5 Amazon, seuil per-loss).

### Slide 16 — Pipeline & reproductibilité · *1′*
- YAML → Config → Trainer → Evaluator → Tracker. **27 fichiers, 132 runs, seed 42.**

### Slide 17 — MLflow & Optuna · *1,5′*
- MLflow : parent + 4 child runs, tracé par epoch. Optuna : **TPE** + pruning, ≤ 80 trials.
- Transition : « Justement, comment fonctionne ce tuning et à quoi sert-il ? »

### Slide 18 — Le tuning automatique (Optuna) · *2′*  ⭐ (compressible)
- **Le but** : « Chaque modèle a des dizaines d'hyperparamètres **couplés** (lr, dropout, marges, focal α/γ, pos_weight, seuil…) — impossibles à régler à la main. Le tuning les optimise **automatiquement** pour maximiser le **composite de validation**, **jamais le test** : zéro fuite. »
- **Comment ça marche — la boucle** : « Optuna ouvre une **étude**. À chaque **trial**, il propose un jeu d'hyperparamètres, j'entraîne, je mesure le composite de validation. Le **sampler TPE** apprend des essais passés et **concentre** la recherche sur les zones prometteuses. Le **MedianPruner** coupe tôt les essais médiocres. Après 80 trials au maximum, je garde les **best_params** → mode **tuned**. Enfin **fANOVA** me dit **quels hyperparamètres comptaient vraiment**. »
- **La clé** : « Le TPE ne s'active qu'après **8 essais** — c'est exactement ce qui explique l'arc 4. »

### Slide 19 — Optuna en pratique : historique & fANOVA · *2′*  ⭐
- « Voici le tuning **en chiffres réels**, lu depuis les fichiers `optuna_*.json`. »
- **Graphe de gauche** : « 57 essais sur ngram_rnn. L'essai 0 **s'effondre** (marge 0,50, précision 0,42) ; le TPE remonte le **meilleur composite** jusqu'à **0,965** en portant la marge à 1,25 — le collapse est réparé. »
- **Graphe de droite** : « La **fANOVA** : le **seuil per-loss** (57 %) puis le **lr** (22 %) expliquent l'essentiel de la variance du composite. Le tuning me dit **quoi régler en priorité**. »
- Si on te presse : « Bref — un tuning budgété répare un collapse, et la fANOVA hiérarchise les leviers. »

### Slide 20 — Robustesse statistique · *1,5′*
- **Bootstrap CI**, **K-fold 6 folds**, **mapping-level split**. « Le CI **ne voit pas** les collapses — seul le **score_gap** les révèle. »

### Slide 21 — Quatre bugs non triviaux, débogués · *1,5′*  ⭐
- « Je ne montre pas que les jolis graphes — voici **quatre vrais problèmes**. »
- Le plus vicieux : « un `mlflow.end_run()` mal placé **tuait le parent** du tuning → tous les essais retournaient **zéro** → le tuning ressemblait à du **hasard**. »
- « Les corriger — embedding n-grammes, seuil codé en dur, parent Optuna, timeouts — c'est ce qui a rendu les **résultats fiables**. »

### Slide 22 — Résultats : apprentissage · *1,5′*
- Courbes de loss + composite (sorties MLflow). Best epoch choisi sur la **validation**, jamais le test.

### Slide 23 — Matrice de confusion · *2′*  ⭐⭐ TEMPS FORT
- « ngram_cnn sur Amazon, 588 paires. Case en bas à gauche : **seulement 9 faux négatifs**. »
- Recall **0.954**, precision 0.870, F1 0.910, accuracy 0.937. « Notre objectif est tenu : rappel maximisé sous précision > 0.80. »

### Slide 24 — Seuil & ROC · *1,5′*
- **Seuil per-loss = 0.70** calibré où le recall reste haut sans casser la précision. Un seuil unique pénaliserait le metric learning.

### Slide 25 — Comparaison des 4 losses (MLflow) · *1′*
- MLflow compare les 4 losses ; **triplet** gagne pour ngram_cnn sur Amazon (0.9468).

### Slide 26 — K-fold & holdout · *1,5′*
- **ngram_cnn le plus stable** (0.9795 ± 0.017). Holdout DBLP : généralisation « vers le haut » → lire la **precision**.

### Slides 27–31 — LES 5 ARCS · *~5′ (1′ chacun)*  ⭐⭐ LE CŒUR
- **Arc 1 (27) — Vocabulaire** : char_lstm s'effondre → ngram_lstm (archi identique) → 0.9502. « Le **grain du token** primait. »
- **Arc 2 (28) — Architecture** : char_transformer ne s'effondre **jamais** (attention globale). « 2ᵉ voie pour le texte long. »
- **Arc 3 (29) — Feature** : char_phonetic top sur les **noms** (0.9856), bruite les **produits** (REVIEW). « Une feature ne vaut que pour son domaine. »
- **Arc 4 (30) — Tuning** : ngram_rnn (20+ trials) répare et +0.090 ; rnn_attention (3 trials) **dégrade**. « Le tuning aide **s'il est budgété** (≥ 8 trials). » *(Renvoie à la slide 19.)*
- **Arc 5 (31) — Piège `bce_focal`** : étude Optuna mutualisée casse le réglage, 7 modèles. « Artefact d'ingénierie corrigeable. »
- Clôture : « Ce n'est pas un palmarès, c'est une **expérience contrôlée**. »

### Slide 32 — Podiums & tableau maître · *1,5′*
- Le **n-gramme domine** Amazon ET DBLP. Lire la **precision** sur le holdout (ngram_cnn 0.962).

### Slide 33 — Champion : ngram_cnn · *1′*
- Amazon 0.95 · DBLP 0.988 · precision 0.962 · K-fold le plus stable. Baseline : tfidf. Noms : char_phonetic.

### Slide 34 — Comment je décide : 4 statuts, 3 verdicts · *1′*
- « Aucune décision n'est à l'œil. Un **diagnostic automatique** classe chaque run en **quatre statuts** (GOOD / OVERFIT / UNDERFIT / COLLAPSE) à partir du **gap train-val** et de la **séparation des scores**, et ça se traduit en **trois verdicts**. »
- « Résultat honnête : **18 déploiements, 4 à revoir, aucun rejet** sur les 22 cas entraînables ; les 4 REVIEW sont sur Amazon. »

### Slide 35 — Décisions & limites · *2′*  ⭐ (honnêteté = force)
- **Restaurants 11/11 DEPLOY · Amazon 7/11 (4 REVIEW) · DBLP 11/11 ROBUSTE · 0 REJECT.**
- 4 limites franches : 38 paires, composite ≠ objectif, CI aveugle aux collapses, 3 tunings dégénérés.

### Slide 36 — Du modèle à l'usage : géométrie · *1,5′*
- La chaîne : **cosinus → score → seuil → verdict**. Rien d'opaque.

### Slide 37 — DÉMO LIVE A↔B · *2′*  ⭐⭐ TEMPS FORT
- « Un essai en direct. » Clique **paire MATCH** (vert), **paire NON-MATCH** (rouge).
- Puis **piège anagramme** (« dear »/« read ») → ⚠ : « Le modèle compare des **entités**, pas des mots isolés. »
- Précise : widget **illustratif** ; l'inférence réelle est dans `live_app.py`.

### Slide 38 — Le dashboard · *1′*
- Montre les **6 onglets** d'audit + l'app test live (7861). 20 graphiques + `comparison_master.md` auto.

### Slide 39 — Active learning · *1′*
- Annoter les paires **incertaines** → la courbe monte vite → **annoter moins, apprendre plus**. Checkpoints isolés.

### Slide 40 — Conclusion : ce que le projet prouve · *1′*
- (1) n-gramme & attention globale = leviers du texte long ; (2) le feature engineering doit épouser le domaine ; (3) le tuning n'aide que budgété.

### Slide 41 — Merci & perspectives · *1′*
- Perspectives : scinder `bce_focal`, relever les budgets Optuna, compléter le holdout de char_transformer.
- « Je vous remercie de votre attention, je suis à votre disposition pour vos questions. »

---

## ❓ Questions probables du jury (+ réponses prêtes)

**Q1. Pourquoi un test de seulement 38 paires sur Restaurants ?**
> Je l'assume : 1 basculement = 2,6 %. Je décide donc via la **validation croisée 6-fold** et l'**IC bootstrap**, pas sur le score ponctuel. La taille est limitée par la vérité terrain.

**Q2. Pourquoi un composite maison plutôt que le F1 ?**
> Le F1 ignore le classement (AUC) et sous-pondère le rappel. Le composite **classe** ; la décision reste l'**objectif métier** (precision>0.80). Et je montre que le composite peut **mentir**.

**Q3. Pourquoi pas BERT / un transformer pré-entraîné ?**
> Choix méthodologique : une **étude contrôlée** où un seul facteur varie. J'ai d'ailleurs implémenté mon propre encodeur Transformer (char_transformer) pour rester comparable. C'est une perspective.

**Q4. `rnn_attention` et `char_transformer`, c'est la même attention ?**
> Les deux utilisent de la **multi-head attention**. `rnn_attention` = un GRU récurrent **surmonté** d'une self-attention à 4 têtes ; `char_transformer` = un **encodeur Transformer complet** (attention + positional encoding sinusoïdal + BOS/EOS), **sans** récurrence. Ce contraste démontre l'arc 2. *(Détail : slide 13.)*

**Q5. Comment fonctionne votre tuning, concrètement ?**
> Optuna optimise les hyperparamètres par **essais successifs** : le sampler **TPE** modélise les zones prometteuses et y concentre la recherche, le **MedianPruner** arrête tôt les essais faibles. J'optimise le **composite de validation**, jamais le test. Au-delà de 8 essais le TPE devient efficace ; en deçà il dégénère en aléatoire — c'est mon arc 4. fANOVA me donne ensuite l'importance de chaque hyperparamètre. *(Preuves chiffrées : slide 19.)*

**Q6. Qu'appelez-vous un « collapse » ?**
> Les scores « match » et « non-match » se **confondent** (score_gap < 0.05, précision ≈ 0.33-0.50). Seul le **score_gap** le détecte, pas l'IC.

**Q7. Le champion est ngram_cnn, mais ngram_lstm fait mieux sur Amazon ?**
> Marginalement, sur Amazon seul. ngram_cnn est le **plus polyvalent** : meilleur **holdout** (0.988, précision 0.962), **plus stable en K-fold**, robuste sur les deux sources.

**Q8. Sur le holdout, tous s'améliorent — suspect ?**
> Non, **effet de domaine** : titres DBLP plus propres que descriptions bruitées. Lire la **précision conservée**, pas le composite gonflé (char_phonetic sur-prédit, 0.71).

**Q9. FN>FP mais vous exigez precision>0.80 — contradiction ?**
> Non : la précision est un **plancher** ; **une fois tenu**, j'optimise le rappel. Amazon : recall 0.954 ET precision 0.870.

**Q10. À quoi sert l'active learning ?**
> Montrer que les modèles sont **exploitables** : annoter les paires **incertaines** atteint un bon niveau avec peu d'annotations — boucle vérifiable, jeu d'évaluation figé, sans fuite.

---

## 🧭 Repères de secours

- **Le seul chiffre à connaître par cœur** : *ngram_cnn — Amazon 0.95, DBLP 0.988*.
- **Si on te coupe le temps** : saute 5-7, 13-14, 18 et 25 ; garde **confusion (23)**, **arcs (27-31)**, **démo (37)**, **décisions (35)**.
- **Si la 3D rame** : recharge ; le contenu reste lisible sans le fond.
- **Transition passe-partout** : « Ce qui m'amène à… »
- **Clôture** : « Je vous remercie de votre attention. »
