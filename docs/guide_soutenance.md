# Guide de soutenance — ce qu'il faut expliquer, et comment

**Projet 1 — Healthcare · DeepShift AI · Stage d'été 2026**  
Mohamed Khalil Kouki · INSAT

Ce document ne résume pas le rapport : il dit **quoi dire**, **dans quel ordre**, et
**comment répondre** quand on te pousse. Le rapport reste la source de vérité technique.

---

## 1. La thèse, en 60 secondes

C'est la première chose à dire, et il faut pouvoir la dire sans notes.

Un différentiel diagnostique produit par un modèle de langage a **trois défauts** qui le
rendent inutilisable en clinique : on ne sait pas **d'où vient** une affirmation, on ne
sait pas **à quel point** le système y croit, et il **répond toujours** — même quand les
données ne permettent pas de trancher.

Le moteur répond aux trois : chaque hypothèse porte sa **chaîne de preuves citée**
(supportantes *et* contradictoires), une **confiance calibrée**, et une **porte
d'abstention** qui peut refuser de répondre et escalader.

Le principe directeur tient en une phrase : **toute affirmation sur une cause doit citer
un passage réellement récupéré ; une affirmation non ancrable est rejetée, pas atténuée.**

---

## 2. Plan de soutenance (20 minutes)

| Temps | Section | Message à faire passer |
|---|---|---|
| 0-2 min | Problème | Les 3 défauts ci-dessus. Pas de généralités sur l'IA en santé. |
| 2-4 min | Périmètre | 3 présentations, 17 causes, 101 liens — arrêtés **avec un clinicien**. |
| 4-8 min | Architecture | Les 7 nœuds, et **pourquoi** un agent plutôt qu'un prompt. |
| 8-12 min | Démo live | Le moment fort. Voir §4. |
| 12-15 min | Évaluation | Le protocole, **puis** les chiffres — jamais l'inverse. |
| 15-18 min | Limites | Annoncées par toi, pas découvertes par le jury. Voir §6. |
| 18-20 min | Suite | Ce qu'il faut pour rendre les chiffres publiables. |

**Règle d'or** : consacre plus de temps au **protocole d'évaluation** qu'aux résultats.
Les chiffres ne sont pas publiables (§5) ; la méthode, elle, est le vrai livrable.

---

## 3. Les cinq décisions à savoir défendre

Le jury ne testera pas si tu as codé — il testera si tu **comprends tes propres choix**.
Pour chacune : la décision, puis le motif en une phrase.

### 3.1 Une cause réfutée reste dans le différentiel

On n'élague que les causes **sans aucune preuve ancrée**. Une cause portant uniquement des
preuves contradictoires est conservée, score 0, en bas de liste.

**Motif** : « on a envisagé X et voici pourquoi on l'écarte » est un livrable de premier
ordre — c'est exactement ce qu'un clinicien doit pouvoir auditer.

### 3.2 Somme saturante plutôt que noisy-OR

`score = saturate(support) × (1 − saturate(contradiction))`

**Motif** : le noisy-OR, pourtant le choix classique, **sature trop vite** — trois preuves
de poids 0,85 donnent 0,997, ce qui aplatit toutes les hypothèses bien étayées et détruit
la discrimination du classement, c'est-à-dire la raison d'être d'un différentiel. La somme
saturante donne 0,56. La forme **multiplicative** est délibérée : une contradiction forte
ne peut pas être annulée en empilant du support.

### 3.3 Les flags biologiques sont aveugles au contexte

Une osmolalité urinaire à 420 mOsm/kg est dans la plage physiologique — donc « normale ».
Chez un hyponatrémique, elle est **inappropriément concentrée**, et c'est *le* critère du
SIADH.

**Motif** : avant `ontology/findings.py`, la correspondance mesurée entre les labos des cas
et les findings de l'ontologie était **nulle**. Les forces d'arêtes curées par le clinicien
ne servaient à rien. C'est le chaînon qui rend l'ontologie opérante.

### 3.4 Le conformal est calibré par présentation

**Motif** : la garantie de couverture ne tient que si calibration et test sont
**échangeables**. Les cas de dyspnée DDXPlus ne le sont pas avec des cas d'hyponatrémie —
autres causes, autre présentation, aucune donnée biologique. Le calibrateur **refuse** une
présentation sur laquelle il n'a pas été fitté plutôt que de rendre un nombre sans garantie
derrière.

### 3.5 La confiance verbalisée est mélangée, jamais substituée

Poids 0,35 — **sous 0,5 délibérément**.

**Motif** : le score dérivé est traçable jusqu'aux passages cités, l'élicité ne l'est pas.
Garde-fou associé : une cause sans preuve supportante ancrée **ne peut pas** être remontée
par la confiance élicitée — cela réintroduirait exactement la croyance non ancrée que le
moteur combat.

---

## 4. La démo live — script et pièges

### Ce qu'il faut montrer, dans cet ordre

**A. Mode statique** sur `demo_hyponatremia` — montre le différentiel complet : bannière de
décision, chaîne de preuves avec **citations cliquables**, confiance, et surtout le
**trace de raisonnement** dans l'expander. C'est la transparence, en direct.

**B. La comparaison aux baselines** (case à cocher) — les trois runners côte à côte. Montre
que `single_prompt` produit un diagnostic **sans aucune citation** : c'est visuellement
l'argument le plus fort du projet.

**C. La consultation séquentielle** — le patient ouvre avec sa plainte seule, **labos
cachés**, le moteur pose sa question, le patient répond, le moteur s'engage. Sur le cas de
démo, mesuré : **une question, et il commet SIADH** — la cause de référence.

Dis explicitement pourquoi ce mode existe : l'évaluation statique teste la compréhension
d'un dossier ; la consultation teste si le moteur **sait quoi demander** et **sait
s'arrêter**. Ce n'est pas la même compétence.

### Les pièges qui tuent une démo

- **Le quota.** **500 requêtes par jour et par modèle**, chiffre renvoyé par l'API
  elle-même dans le 429. Soit ~100 cas/jour pour le moteur, à ~5 appels par cas.
  Si on te cite « 20/jour » ou « une limite par minute » depuis une version
  antérieure : les deux étaient faux, et c'est corrigé. 64 cas × 3 runners
  (~500-600 appels) ont tourné en 107 min sur `flash-lite` avec 5 throttlings absorbés ;
  `gemini-3.6-flash` s'est arrêté dès le premier cas. L'ancien chiffre « 20/jour, ~4
  cas/jour » était faux — si on te le cite depuis une version antérieure, c'est corrigé.
  Une consultation en consomme plusieurs. **Vérifie ton quota le matin même** et garde des
  captures d'écran en secours.
- **Qdrant doit tourner.** Le conteneur Docker doit être lancé avant la démo, sinon le
  retrieval échoue et tout le reste avec.
- **Le badge orange.** Il s'affichera et annoncera « development backend, not the mandated
  Claude Opus 4.x ». **Ne l'esquive pas — commente-le.** C'est ton garde-fou d'intégrité
  qui fonctionne en public, et c'est un point fort. Voir §6.

---

## 5. Les chiffres : ce que tu peux dire, ce que tu ne peux pas

Corpus : **12 case reports PMC**, split **5 calibration / 7 test**, seed 42.
Modèle : `google:gemini-3.5-flash-lite`.

| Métrique | RCA | single_prompt | retrieval_only |
|---|---:|---:|---:|
| Top-1 accuracy | 1,000 | 1,000 | 0,857 |
| ECE | 0,634 | 0,597 | 0,587 |
| Couverture (répond) | 1,000 | 0,571 | 0,429 |
| Lift d'abstention | 0,000 | 0,000 | +0,250 |

### Ce que tu ne peux PAS dire

**« Mon moteur bat les baselines. »** Avec 7 cas de test, un seul cas déplace le top-1 de
**14 points**. L'écart 100 % / 85,7 % représente **exactement un cas**. Le harness imprime
lui-même l'avertissement de sous-puissance (seuil interne : 30 cas). Revendiquer une
supériorité ici serait la faute méthodologique que tout le projet cherche à éviter.

### Ce que tu peux dire

**« Ce run valide la plomberie de bout en bout, contre un vrai modèle et de vrais
patients. »** Les trois runners ont tourné **sans une seule exception** sur 12 cas jamais
vus. Le split conscient des doublons, le fitting séparé du test, l'estampillage du modèle
et l'avertissement de sous-puissance se sont **tous déclenchés correctement en conditions
réelles** — pas seulement sous mock.

**Si on t'interroge sur l'ECE élevé** : ce n'est pas une erreur de diagnostic, c'est une
**sous-confiance systématique**. Les trois runners diagnostiquent juste presque partout,
mais annoncent des confiances basses. C'est cohérent avec la conception : la masse réservée
`UNEXPLAINED_MASS` empêche délibérément la sur-confiance d'une hypothèse unique, au prix
d'une confiance rapportée plus basse quand la chaîne de preuves est courte — ce qui est
structurellement le cas sur des case reports.

---

## 6. Les limites — annonce-les toi-même

C'est contre-intuitif mais c'est le cœur de la stratégie : **une limite que tu énonces est
une preuve de rigueur ; la même limite trouvée par le jury est une faute.**

| Limite | Comment la présenter |
|---|---|
| Modèle imposé non exécuté | Aucun crédit API obtenable. La couche LLM a été conçue **interchangeable dès la S1** : `agent/nodes.py` n'a pas changé d'une ligne. Le code **estampille lui-même** chaque rapport. Changer de fournisseur = une ligne de config. |
| Aucun cas co-curé clinicien | Le clinicien a validé les **17 correspondances UMLS** mais n'était pas disponible pour la curation. Repli documenté : case reports en accès ouvert, avec le biais de publication signalé. |
| Base de connaissances substituée | MSD/Merck sous copyright. StatPearls + Wikipedia, substitution **validée par l'encadrant**. Conséquence de licence assumée : StatPearls étant CC BY-NC-ND, il faudrait le retirer pour industrialiser. |
| Paramètres non ajustés | `EVIDENCE_SCALE`, `ONTOLOGY_WEIGHT`, `ELICITED_WEIGHT` sont des **placeholders explicites**, nommés comme tels dans le code. Les seuils d'abstention, eux, sont fittés sur données. |

**La phrase à retenir** : « Ces limites sont dans le rapport §7, énoncées plutôt que
découvertes. »

---

## 7. Les questions difficiles, avec la réponse

### « Tes chiffres montrent que single_prompt fait aussi bien. À quoi sert ton architecture ? »

C'est **la** question. Trois temps :

- **Sur les chiffres** : à 7 cas, ils ne séparent rien, et je ne prétends pas le contraire.
- **Sur ce que le top-1 ne mesure pas** : `single_prompt` produit un diagnostic **sans une
  seule citation vérifiable**. Deux systèmes peuvent avoir le même top-1 et n'avoir pas du
  tout la même valeur clinique — l'un est auditable, l'autre non.
- **Sur la couverture** : le moteur répond sur 100 % des cas, `single_prompt` sur 57 %.
  Comparer des accuracies à couvertures différentes n'a pas de sens ; c'est précisément ce
  que la courbe coverage-risk existe pour traiter.

### « Tu n'as pas utilisé le modèle imposé. Le projet est-il valide ? »

L'architecture, l'ontologie, la KB, le harness, les garde-fous et les 274 tests ne
dépendent pas du fournisseur. La contrainte a été traitée **par conception** : couche LLM
interchangeable dès la S1. Ce qui n'est pas valide, ce sont **les chiffres** — et c'est
pour ça que le code refuse de les présenter comme headline.

### « Comment sais-tu que ton système n'hallucine pas ? »

`agent/citations.py` supprime toute preuve non traçable et **réécrit** la citation depuis le
passage réellement récupéré. Ce n'est pas une déclaration d'intention : les tests le
vérifient avec des mocks **adversariaux** (cause hors-ontologie, citation hallucinée), et le
garde-fou a été validé par **mutation testing** — le casser délibérément fait échouer 4
tests.

### « Qu'est-ce qui prouve que tes tests testent quelque chose ? »

Le mutation testing, appliqué systématiquement : chaque garantie annoncée est vérifiée en
cassant volontairement le code. Une suite verte ne prouve rien si elle ne peut pas échouer.
La pratique a révélé **plusieurs de mes propres tests vides** — assertions portant sur un
cas qui n'arrive jamais. Tous réécrits.

### « Le conformal n'a jamais rien déclenché. À quoi sert-il ? »

**Il déclenche depuis le run du 27/09.** Sur 32 cas de calibration (dyspnée), `qhat = 0,833`
et aucune présentation dégénérée.

Avant cela il était dégénéré (`qhat=None`), et c'était le comportement voulu : 5 cas de
calibration contre un minimum de 9 (`ceil(1/alpha) − 1`), donc il **refusait** plutôt que
de rendre un nombre sans garantie derrière — principe « jamais de repli silencieux ». Le
calibrateur n'était pas cassé, il était sous-alimenté.

**Ce qu'il faut concéder si on insiste** : ça ne vaut que pour la dyspnée, sur un corpus
DDXPlus sans biologie. L'hyponatrémie et l'anémie restent sur 7 cas et des calibrateurs
dégénérés. Un composant imposé par le brief produit enfin une garantie — sur une
présentation des trois.

### « Pourquoi seulement 3 présentations ? »

Périmètre arrêté avec le clinicien. L'ontologie est **curée à la main** par présentation
(101 liens pondérés) : l'élargir sans clinicien produirait une ontologie non validée, donc
un moteur dont les poids ne veulent rien dire. Profondeur avant largeur.

### « DDXPlus n'a aucune valeur de labo. Pourquoi l'avoir utilisé ? »

Il a été **audité avant usage** — 1 025 602 cas, 0 valeur de labo — puis **restreint à la
dyspnée seule**. Émettre des cas dégradés pour l'hyponatrémie (qui se *définit* par un
labo) aurait empoisonné le set de calibration. L'audit a changé la conception ; c'est
documenté au rapport §4.1.

---

## 8. L'argument que peu de candidats peuvent faire

Garde-le pour la fin, c'est ton meilleur.

**Les défauts les plus graves de ce projet n'ont pas été trouvés par relecture, mais par
exécution réelle — et aucun ne levait d'erreur.** Chacun aurait produit un chiffre faux
dans le rapport :

| Défaut | Ce qu'il aurait produit |
|---|---|
| Seuil d'abstention fitté sur **un seul cas** | Un risque annoncé de 0,000, lu comme un ajustement parfait, ratant la cible d'un facteur deux |
| **69 fuites** entre calibration et test | Métriques gonflées, seuils évalués sur les copies des cas ayant servi à les fitter |
| ECE calculée via `max()` au lieu du top-1 | La justesse d'une cause comparée à la confiance d'une autre |
| Requête de récupération polluée | Le passage diagnostique du SIADH **jamais récupéré** ; corrigé, il passe au rang 1 |
| Ontologie déconnectée des données | Les forces d'arêtes curées par le clinicien inutilisées |

Deux principes en ont découlé, appliqués partout : **jamais de repli silencieux** (un
composant qui ne peut pas faire son travail le dit) et **mutation testing systématique**.

---

## 9. Les pièges à éviter

- **Ne survends pas.** Un seul « mon moteur est meilleur » non étayé détruit la crédibilité
  de tout le reste, y compris de ce qui est solide.
- **Ne cache pas le badge orange.** Commente-le avant qu'on te le demande.
- **Ne confonds pas la démo et l'évaluation.** La démo montre le raisonnement sur un cas ;
  les métriques viennent de `eval/run_eval.py`. Deux choses différentes.
- **Ne récite pas l'architecture nœud par nœud.** Explique *pourquoi* un agent plutôt qu'un
  prompt : la boucle de raffinement, l'état auditable, l'ancrage par citation.
- **Si tu ne sais pas, dis-le.** « Je ne l'ai pas mesuré » est une réponse acceptable dans
  un projet qui revendique la rigueur. Inventer ne l'est pas.

---

## 10. Checklist avant la soutenance

- Docker lancé, Qdrant accessible sur le port 6333
- Quota API vérifié le matin même — sinon, captures d'écran en secours
- `python -m pytest` passe (274 tests) — à montrer si on doute de la couverture
- Application lancée et testée sur les 3 modes **avant** d'entrer
- `outputs/eval_final.json` ouvert dans un onglet, prêt à être montré
- Trace écrite de l'accord de l'encadrant sur la substitution de KB — **à joindre**
- Savoir dire ce qu'est le SIADH sans notes : le cas de démo repose dessus

**Note** : la suite compte **296 tests** (2 skippés — les chemins de repli sans
Presidio, non testables puisque Presidio est installé), et le rapport annonce le
même chiffre. Re-vérifie avec `pytest -q` avant de rendre : l'écart précédent
(259 annoncés contre 274 réels) venait de tests ajoutés sans mise à jour du texte.
