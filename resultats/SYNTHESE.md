---
type: synthese
titre: "Synthèse narrative — 11 modèles Siamese pour le Record Linkage"
objectif: "accuracy > 0.80 ET precision > 0.80, recall maximisé"
composite: "0.40·AUC + 0.40·F1 + 0.20·Recall"
datasets: [restaurants, amazon_google, dblp_acm]
n_modeles: 11
date: 2026-06-14
---

# 🧭 Synthèse narrative — du vocabulaire au déploiement

> Document de soutenance, en prose. Il **raconte** ce que les expériences ont prouvé ; les tableaux
> chiffrés détaillés sont dans `BILAN.md` et `results/cpu/comparison_master.md`. Ici, le fil conducteur.

---

## 1. Le problème, et comment on l'a mesuré honnêtement

Le record linkage consiste à décider si deux enregistrements textuels désignent la **même entité**. Nous
avons traité ce problème comme un apprentissage de **similarité Siamese** : un même encodeur projette les
deux enregistrements dans un espace vectoriel, et la **distance cosinus** décide du match. Onze
architectures couvrant quatre familles (CNN, RNN/LSTM, BiLSTM, attention/transformer) et trois
vocabulaires (caractères, n-grammes de caractères, TF-IDF) ont été comparées **à conditions strictement
égales** : même graine (seed=42), même découpage 70/15/15 effectué **sur les enregistrements avant de
former les paires** (zéro fuite), et vocabulaire construit **uniquement** sur le train.

Deux niveaux de mesure ont été distingués, et cette distinction structure tout le raisonnement. Le
**composite** (`0.40·AUC + 0.40·F1 + 0.20·Recall`) sert à *classer* les modèles. Mais la décision de
déploiement répond à un **objectif métier strict** — `accuracy > 0.80 ET precision > 0.80` — qui n'est
pas le composite. Cette nuance n'est pas cosmétique : plusieurs modèles affichent un composite supérieur
à 0.85 tout en échouant l'objectif par une **précision inférieure à 0.80**. Le composite peut donc
*mentir*, et le repérer est l'un des résultats méthodologiques du projet.

Les trois jeux de données jouent des rôles complémentaires. **Restaurants** est homogène mais son test ne
compte que **38 paires** : un seul basculement vaut 2,6 points, donc tout composite proche de 1.0 y est
**non significatif** et doit être départagé par la **validation croisée K-fold**, pas par le point.
**Amazon-Google** est hétérogène (descriptions produit bruitées) mais large (**588 paires de test**,
intervalle de confiance étroit, fiable). **DBLP-ACM** n'est **jamais entraîné** : c'est un **holdout**
cross-domain de 4448 paires, ré-encodé avec le vocabulaire de chaque source, qui mesure la
**généralisation pure**.

---

## 2. Le cœur scientifique : cinq arcs qui se répondent

L'intérêt du projet n'est pas le palmarès, mais le fait que les onze modèles forment une **expérience
contrôlée**. En faisant varier un seul facteur à la fois, on isole **ce qui répare quoi**.

### Arc 1 — Le vocabulaire : c'est le grain du token qui débloque le texte long

Le `char_lstm` s'effondre sur Amazon : sur la loss contrastive, ses scores match et non-match se
confondent (score_gap ~0.02, précision 0.50). Le symptôme ressemble à un manque de capacité — mais
`ngram_lstm`, **architecture identique** à un seul détail près (vocabulaire de n-grammes de caractères au
lieu de caractères isolés), **ne s'effondre pas** et atteint 0.9133 en normal puis **0.9502** après
tuning, le meilleur score Amazon du projet. Le facteur limitant n'était donc ni la profondeur ni la
taille, mais le **grain du token** : un caractère seul ne porte aucun signal sur une description produit
longue, là où un bi/tri-gramme capture des motifs locaux discriminants.

Cet arc se **rejoue à l'identique** un cran plus haut : `char_bilstm` re-collapse sur Amazon (précision
0.333), prouvant que la **bidirectionnalité ne suffit pas** ; et `ngram_bilstm`, même BiLSTM mais vocabulaire
n-gramme, fait **disparaître** le collapse (0.80 → 0.88, REVIEW → DEPLOY). Deux familles d'architecture,
même conclusion : sur texte long, **le vocabulaire prime sur l'architecture**.

### Arc 2 — L'architecture : l'attention globale rend le vocabulaire char de nouveau viable

Si le grain char est le problème, une architecture qui *voit toute la séquence* devrait le compenser.
C'est exactement ce que montre `char_transformer` : **seul modèle à vocabulaire char qui ne s'effondre
jamais sur Amazon**, et **seul char déployable** sur ce jeu. Là où la récurrence char « oublie » le début
des longues descriptions, l'**attention globale** (plus un jeton CLS) relie directement les caractères
distants. L'arc 1 et l'arc 2 sont donc les **deux voies** pour traiter le texte long : changer le
vocabulaire, *ou* changer l'architecture pour qu'elle embrasse toute la séquence.

### Arc 3 — La feature : le phonétique ne vaut que pour le domaine qui le justifie

`char_phonetic` ajoute un canal phonétique (Metaphone/Soundex) au char. Sur les **noms** de restaurants,
c'est l'**arme décisive** : focal 0.9856 après tuning, **meilleur score restaurants du projet**, parce que
les noms propres se prononcent de façons proches malgré des graphies différentes. Mais sur les
**descriptions produit** Amazon, le même canal **bruite** le signal (précision < 0.80 partout, REVIEW), et
un tuning propre de 80 essais **ne lève pas** le verdict : c'est une **limite structurelle de la feature**,
pas un mauvais réglage. Leçon généralisable : une feature d'ingénierie n'est bonne que **pour le domaine
qui la motive**.

### Arc 4 — Le tuning : décisif s'il est correctement budgété, inutile (voire nuisible) sinon

Le tuning n'est pas un luxe automatique. `ngram_rnn` en est la **démonstration positive** : en normal il
s'effondre sur le triplet restaurants (composite 0.8314, précision 0.421, marge trop faible) et reste
moyen sur Amazon ; correctement tuné (20+ essais, TPE actif), il **répare le collapse** (0.9646) et
**gagne +0.090** sur Amazon (0.846 → 0.9362). À l'inverse, `rnn_attention` sur Amazon est la
**démonstration négative** : l'étude `bce_focal` ne tourne que **3 essais**, le sampler intelligent TPE ne
s'active jamais (il faut ≥ 8 essais), le tuning **dégénère en recherche aléatoire** et **dégrade** même le
résultat. Le tuning n'aide que **lorsqu'il tourne assez longtemps**.

### Arc 5 — Un piège d'implémentation récurrent : l'étude `bce_focal` mutualisée

Dernier fil, méthodologique : mutualiser une seule étude Optuna pour les deux losses BCE et focal **casse**
le réglage de l'une au profit de l'autre. Le motif se retrouve sur **sept** modèles. Ce n'est pas une
fatalité des données mais un **artefact d'ingénierie** identifié et nommé — action corrective claire :
**scinder l'étude en deux**.

> **Le message des arcs.** Pour vaincre un collapse de record linkage sur texte long, on dispose de trois
> leviers — **vocabulaire** (arc 1), **architecture** (arc 2), **feature** (arc 3) — et chacun doit
> **matcher le domaine**. Les arcs 4 et 5 rappellent que la *qualité du protocole de tuning* fait partie
> du résultat scientifique, pas seulement le modèle.

---

## 3. Ce que disent les chiffres, dataset par dataset

**Sur restaurants**, presque tout fonctionne (composites 0.89–1.0), mais le test de 38 paires interdit de
trancher au point. Le **K-fold** rétablit l'honnêteté : `ngram_cnn` y est le plus **stable**
(0.9795 ± 0.0169), devant `char_cnn` (0.9603 ± 0.0123) et `rnn_attention` (0.9493 ± 0.0344). Les
composites « parfaits » de `char_lstm` ou `char_cnn` se révèlent **instables** une fois validés croisé —
exactement le piège que le K-fold est là pour révéler.

**Sur Amazon**, le verdict est net : le **n-gramme domine**. Les trois premières places tunées reviennent
à `ngram_lstm` (0.9502), `ngram_cnn` (0.9494) et `ngram_rnn` (0.9362). Le char récurrent échoue
(char_lstm, char_bilstm en REVIEW), **sauf** `char_transformer` sauvé par l'attention globale. C'est la
confirmation expérimentale des arcs 1 et 2 sur le jeu le plus fiable statistiquement.

**Sur DBLP (holdout)**, tous les modèles généralisent « vers le haut » — les titres bibliographiques
propres sont plus faciles à séparer que les descriptions bruitées des sources, ce qui n'est pas une magie
mais un **effet de domaine**. Le bon réflexe est de lire la **précision**, pas le composite : `ngram_cnn`
mène avec **0.9880** et une précision de **0.962**, robuste sur les deux sources ; à l'opposé,
`char_phonetic` affiche un composite flatteur (0.9276) mais **sur-prédit** (précision 0.707), le canal
phonétique bruitant les titres. La généralisation se juge à la précision conservée, pas au composite gonflé.

---

## 4. La décision

Pour un déploiement **mono-modèle tous domaines**, le choix est `ngram_cnn` : meilleur sur Amazon (0.95),
meilleur sur le holdout DBLP (0.988, précision 0.962), solide et le plus stable en K-fold sur restaurants,
robuste sur les deux sources, et au tuning fiable. C'est le **champion polyvalent**. Pour une **baseline
interprétable et légère**, `tfidf` reste la référence à battre, déployable sur les trois jeux malgré sa
simplicité. Pour le **texte court (noms) spécifiquement**, `char_phonetic` est imbattable (focal 0.9856).
La loss de production dominante est **focal** (meilleure sur six modèles), suivie de triplet et contrastive
selon le jeu.

Quelques modèles ne se déploient **que sous condition** : `ngram_rnn` uniquement tuné (le normal
s'effondre), `rnn_attention` et `char_phonetic` en REVIEW sur Amazon, et le char récurrent (`char_lstm`,
`char_bilstm`) à réserver aux domaines à texte court.

---

## 5. Limites assumées

Trois limites sont énoncées sans les masquer. D'abord, le **test restaurants (38 paires)** rend tout
composite proche de 1.0 non significatif : seul le K-fold y fait foi. Ensuite, le **Bootstrap CI ne
détecte pas les collapses** — un intervalle étroit sur une valeur trompeuse reste trompeur ; c'est le
**score_gap** (écart des distributions match/non-match) qui révèle l'effondrement, et lui seul. Enfin,
**trois tunings ont dégénéré** sur Amazon faute d'essais suffisants (char_bilstm, ngram_bilstm,
rnn_attention) : leurs gains sont donc **sous-estimés** et seraient à reprendre avec des budgets relevés.
On note aussi que le holdout de `char_transformer` ne couvre qu'**une source** (Amazon), rendant sa
comparaison cross-source incomplète, et qu'un **delta de généralisation gonflé** en mode tuné reflète
souvent une **source dégradée** par le tuning plutôt qu'une meilleure généralisation — d'où la règle de
toujours lire le **composite DBLP absolu**.

---

## 6. Ce que le projet prouve

Au-delà du palmarès, l'expérience établit trois affirmations, chacune adossée à des modèles qui ne
diffèrent que par le facteur testé. Premièrement, sur le record linkage de **texte long**, le **n-gramme**
(vocabulaire) et l'**attention globale** (architecture) sont les deux leviers gagnants, et ils se
substituent l'un à l'autre. Deuxièmement, le **feature engineering** ne paie que lorsqu'il **épouse le
domaine** — le phonétique sauve les noms et bruite les produits. Troisièmement, le **tuning n'aide que
correctement budgété** : en deçà de huit essais, il redevient une recherche aléatoire et peut nuire. Le
champion polyvalent est `ngram_cnn`, la baseline imbattable de simplicité est `tfidf`.

---

## 7. Du modèle entraîné à l'usage : test en direct et active learning

Les chiffres précédents décrivent des modèles figés sur disque. Pour les rendre **manipulables**, une
interface de démonstration charge les poids déjà entraînés (`model.pt`) et les fait fonctionner en
**inférence pure** : on ne réentraîne rien, on évalue une paire d'enregistrements à la volée. Deux
garanties la rendent solide. D'abord, le **déterminisme** : le modèle est mis en mode évaluation, ce qui
coupe le dropout (seule couche stochastique) — la même paire donne donc **toujours exactement le même
score**, sur n'importe quelle machine. Ensuite, l'**isolation** : l'interface lit les 44 runs sans en
modifier un octet.

**Comment une paire devient une décision — la décomposition géométrique.** Chaque enregistrement est
projeté par l'encodeur en un **vecteur L2-normalisé** vivant sur une **hypersphère unité** (MIT L2,
metric learning). La similarité de deux enregistrements est alors le **cosinus de l'angle** entre leurs
deux vecteurs, dans `[-1, +1]` : `+1` pour une même direction (même entité), `0` pour des directions sans
rapport. On retient le cosinus plutôt qu'une distance euclidienne précisément parce que la normalisation
efface la longueur — **seule la direction porte le sens**, et un nom court peut alors pointer comme un nom
long vers la même entité. Ce cosinus devient un score `[0,1]` par une transformation explicite :
`(cosinus + 1)/2` pour la plupart des modèles, ou `sigmoid(température × cosinus)` pour `tfidf` et
`char_cnn`, où la **température apprise** durcit la frontière de décision (calibration, MIT L1). Le seuil
**per-loss** tranche enfin entre MATCH et NON-MATCH. L'intérêt pédagogique est que rien n'est opaque : on
montre la chaîne complète `cosinus → score → seuil → verdict`, accompagnée d'une **explicabilité de
surface** (Jaccard des n-grammes, Jaro-Winkler, distance d'édition, proximité phonétique) qui dit, en
mots, *pourquoi* deux chaînes se ressemblent.

**Un garde-fou pour rester honnête sur le périmètre.** Le modèle compare des **entités** — des
enregistrements multi-champs (nom, adresse, téléphone…) — et non le sens de deux mots. Soumettre deux
mots isolés, surtout des **anagrammes** comme « dear » et « read », sort de la tâche : les encodeurs
caractère insensibles à l'ordre (`char_cnn`, et surtout `char_phonetic` qui *moyenne* ses caractères) y
voient une composition identique et concluent à tort à un MATCH, là où les modèles sensibles à l'ordre
(`char_lstm`, `tfidf`) tranchent correctement. L'interface **détecte** ce régime hors-domaine (saisie
trop courte, anagramme, désaccord entre un Jaccard nul et un score élevé) et l'affiche. Cette frontière
est cohérente avec le reste du mémoire : le **holdout DBLP** prouve une robustesse **cross-domaine sur des
entités** (entraîné sur restaurants/produits, évalué sur des publications jamais vues) — il ne prétend
rien sur des mots isolés, qui ne relèvent pas du record linkage.

**Apprendre plus, en annotant moins — l'active learning.** Annoter coûte cher ; plutôt qu'étiqueter au
hasard, on cible les paires que le modèle juge **incertaines** — celles dont le score frôle le seuil, la
« zone grise » déjà instrumentée par la détection des near-miss (MIT L2, *uncertainty sampling*).
L'interface en fait une boucle vérifiable : le jeu de test est scindé en un **ensemble d'évaluation figé**
(jamais entraîné, pour exclure toute fuite) et un **pool de candidates** ; à chaque tour, les `K` paires
les plus incertaines sont sélectionnées, leur vrai label est révélé par un **oracle** (la vérité terrain),
ajoutées au jeu d'entraînement, et le modèle est **fine-tuné** sur l'accumulé avant d'être ré-évalué. La
**courbe composite vs nombre de paires annotées** matérialise le résultat : si la performance monte vite
avec peu de paires bien choisies, c'est la **preuve** qu'un étiquetage ciblé sur l'incertitude atteint un
bon niveau avec une fraction des annotations. Conformément à la discipline du projet, ces fine-tunings
n'écrasent **jamais** les modèles de référence : ils sont sauvegardés dans un répertoire isolé,
`active_learning/round_n/`, laissant les 44 runs canoniques intacts.