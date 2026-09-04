# Moteur d'analyse de cause racine pour la médecine interne

- Du problème aux résultats
- Mohamed Khalil Kouki — INSAT
- DeepShift AI — Projet 1 (Healthcare) — Stage d'été 2026

---

# Le problème

## Trois défauts rendent un différentiel produit par un LLM inutilisable en clinique

- **D'où vient cette affirmation ?** — aucune source vérifiable
- **À quel point y croit-il ?** — un rang n'est pas une confiance
- **Il répond toujours** — même quand les données ne permettent pas de trancher

> Un système qui ne sait pas se taire est plus dangereux qu'un système qui se trompe.

---

# La réponse

## Un différentiel classé, où chaque affirmation est vérifiable

- Chaque hypothèse porte ses preuves — **pour et contre**
- Chaque preuve **cite un passage** réellement récupéré
- Une **confiance calibrée**, distincte du rang
- Le moteur peut **refuser de répondre** et escalader

> Une affirmation non ancrable est **rejetée**, pas atténuée.

---

# Le périmètre

## Trois présentations, arrêtées avec le clinicien

- **Hyponatrémie** · **Anémie** · **Dyspnée inexpliquée**
- 17 causes racines, résolues en concepts UMLS
- 101 liens *signe clinique vers cause*, pondérés et curés à la main

> Profondeur avant largeur : élargir sans clinicien donnerait des poids qui ne veulent rien dire.

---

# Comment ça marche

## Le trajet d'un cas dans le moteur

- Le dossier patient entre — les hypothèses sont **bornées par l'ontologie**
- Pour chaque hypothèse, le moteur **cherche ses preuves** dans la base
- Il **pèse** ce qui soutient et ce qui contredit
- Il classe, calibre, puis décide : **s'engager ou escalader**

> Sept étapes, état conservé à chaque passage — la chaîne de raisonnement est relisible de bout en bout.

---

# Ce qui rend ce moteur différent

## La citation n'est pas une option

- Toute affirmation doit pointer un passage réellement récupéré
- Une preuve non traçable est **supprimée**
- La citation est **réécrite depuis le passage réel**, jamais reprise du modèle

> La baseline `single_prompt` produit un diagnostic **sans une seule citation vérifiable**. C'est le cœur de l'écart.

---

# Savoir se taire

## La partie sécurité

- **Quatre règles d'abstention**, seuils ajustés sur données
- Prédiction conforme **par présentation** — refuse celle sur laquelle elle n'est pas calibrée
- Confiance verbalisée **mélangée** au score de preuves, jamais substituée
- Une cause sans preuve ancrée **ne peut pas** être remontée par la confiance du modèle

---

# La démo

## Tout est calculé en direct

- **Analyse statique** — le dossier complet, avec la chaîne de preuves et la trace
- **Chat interactif** — vous interrogez le patient, le moteur suit
- **Consultation automatique** — le moteur mène seul l'interrogatoire
- **Comparaison aux baselines** — les trois approches côte à côte

> Rien n'est précalculé : vrai agent, vraie base de connaissances, vrai modèle.

---

# Comment c'est évalué

## Le protocole compte plus que le chiffre

- **12 case reports publiés**, en accès ouvert, jamais vus par le moteur
- Split **conscient des doublons** ; seuils ajustés sur la calibration **seule**
- Deux baselines imposées : sans ancrage, et sans agent
- Mesures : top-k, ECE, Brier, courbe couverture-risque

> Le harness estampille lui-même chaque rapport : modèle utilisé, et alerte si l'échantillon est trop petit.

---

# Résultats

## 12 cas — 5 en calibration, 7 en test

| Métrique | RCA | single_prompt | retrieval_only |
|---|---|---|---|
| Top-1 accuracy | 1,000 | 1,000 | 0,857 |
| ECE | 0,634 | 0,597 | 0,587 |
| Couverture (répond) | 1,000 | 0,571 | 0,429 |
| Lift d'abstention | 0,000 | 0,000 | +0,250 |

- Les trois approches ont tourné **sans une seule exception**

---

# Ce que ces chiffres disent

## Et ce qu'ils ne disent pas

- **Ils n'établissent aucune supériorité.** À 7 cas, un seul cas déplace le top-1 de 14 points
- **L'ECE élevé n'est pas une erreur de diagnostic** — c'est une sous-confiance assumée par conception
- **Ils valident la plomberie** — trois approches, 12 cas jamais vus, zéro exception

> Comparer des précisions à couvertures différentes n'a pas de sens : 100 % contre 57 %.

---

# Ce que l'exécution réelle a rattrapé

## Aucun de ces défauts ne levait d'erreur

| Défaut | Ce qu'il aurait produit |
|---|---|
| Seuil ajusté sur **un seul cas** | Un risque annoncé parfait, faux d'un facteur deux |
| **69 fuites** entre calibration et test | Des métriques gonflées |
| Requête de recherche polluée | Le passage clé du SIADH **jamais récupéré** |

> D'où deux principes : **jamais de repli silencieux**, et chaque garantie testée en cassant le code exprès.

---

# Limites et suite

## Ce qui manque, et ce qui le débloque

- **Le modèle imposé n'a pas été exécuté** — aucun crédit API. La couche LLM est interchangeable : un seul paramètre à changer
- **Pas de cas co-curés clinicien** — repli sur case reports publiés, biais documenté
- **Pas de session de revue clinicien** — donc 2 des 4 critères du brief restent sans donnée

> L'instrument de revue est prêt : critères ancrés, formulaires générés, mesure d'accord. Il manque la séance, pas l'outil.
