# Moteur d'analyse de cause racine pour la médecine interne

- Du problème aux résultats
- Mohamed Khalil Kouki — INSAT
- DeepShift AI — Projet 1 (Healthcare) — Stage d'été 2026

---

@section
# Le problème
## Pourquoi un différentiel produit par un LLM ne peut pas être utilisé en clinique

---

# Trois défauts, pas un seul

## Ils ne se corrigent pas en améliorant le modèle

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

@section
# Le moteur
## Le périmètre, la difficulté réelle, et l'architecture

---

# Le périmètre

## Trois présentations, arrêtées avec le clinicien

- **Hyponatrémie** · **Anémie** · **Dyspnée inexpliquée**
- Elles partagent un trait : le discriminant décisif est un **résultat de laboratoire**, pas un symptôme
- 17 causes racines résolues en concepts UMLS, 101 liens *signe vers cause* pondérés à la main

> Profondeur avant largeur : élargir sans clinicien donnerait des poids qui ne veulent rien dire.

---

# La difficulté réelle

## Lister des causes est facile ; séparer les voisines ne l'est pas

- SIADH et hyponatrémie hypovolémique donnent **le même tableau** : sodium bas, patient sans œdème
- Le discriminant est le **sodium urinaire** — bas si le rein retient le sel, haut sinon
- L'ontologie encode ces paires explicitement, et l'évaluation les utilise comme **négatifs difficiles**

> Proposer « SIADH » sans avoir regardé le sodium urinaire, c'est deviner, pas raisonner.

---

# Le trajet d'un cas

## Sept étapes, état conservé — la chaîne de raisonnement se relit de bout en bout

@diagram pipeline

---

# Ce qui distingue ce moteur

## La citation n'est pas une option

- Toute affirmation doit pointer un passage réellement récupéré
- Une preuve non traçable est **supprimée**
- La citation est **réécrite depuis le passage réel** — le modèle ne peut pas l'inventer

> La baseline `single_prompt` produit un diagnostic **sans une seule citation vérifiable**.

---

@section
# Ce que ça donne
## Un cas réel, de l'entrée à la décision

---

# Le cas

## Ce que le moteur reçoit

- Femme de 68 ans — trois semaines de nausées, léthargie, confusion intermittente
- Examen : **cliniquement euvolémique**, pas d'œdème, pas d'hypotension orthostatique
- Antécédent : **cancer bronchique à petites cellules**, diagnostiqué il y a 4 mois
- Biologie : sodium **122**, osmolalité sanguine **258**, osmolalité urinaire **420**, sodium urinaire **55**

> Le sodium urinaire à 55 écarte l'hypovolémie ; l'urine concentrée alors que le sang est dilué est le critère du SIADH.

---

# Ce que le moteur produit

## Extrait d'un run réel — décision : s'engager sur SIADH

- **0,95** — euvolémie avec hyponatrémie hypotonique et urine inappropriément concentrée
  - StatPearls — SIADH, *Differential Diagnosis*
- **0,90** — antécédent de cancer à petites cellules, cause paranéoplasique classique
  - StatPearls — SIADH, *Evaluation*
- **0,85** — cortisol et TSH normaux : insuffisance surrénale et hypothyroïdie écartées
  - Wikipedia — SIADH, *Diagnosis*

> Score de preuves **0,78**, confiance annoncée **0,44**. L'écart est voulu : une chaîne courte ne doit pas produire une confiance haute.

---

# Savoir se taire

## La partie sécurité

- **Quatre règles d'abstention**, seuils ajustés sur données puis vérifiés hors échantillon
- Prédiction conforme **par présentation** — refuse celle sur laquelle elle n'est pas calibrée
- Une cause sans preuve ancrée **ne peut pas** être remontée par la confiance du modèle

> Corriger une hyponatrémie trop vite provoque une lésion cérébrale irréversible. Ici, s'abstenir vaut mieux que se tromper.

---

# La consultation séquentielle

## Le moteur sait-il quoi demander ?

- Le patient n'ouvre qu'avec sa plainte — **les résultats biologiques sont cachés**
- Le moteur pose la question qui lèverait son incertitude, puis réévalue

| Avant correctif | Après correctif |
|---|---|
| 4 tours sur une question inrépondable par un patient | 1 question |
| Aucun diagnostic | **SIADH** — la cause de référence |

> C'est ce que l'évaluation statique ne peut pas voir : savoir quoi demander, et savoir s'arrêter.

---

@section
# Les résultats
## Le protocole, les chiffres, et ce qu'ils permettent de conclure

---

# Comment c'est évalué

## Le protocole compte plus que le chiffre

- **12 case reports publiés**, en accès ouvert, jamais vus par le moteur
- Deux baselines imposées : **`single_prompt`** — le modèle seul, sans base ; **`retrieval_only`** — la base, sans agent
- Split **conscient des doublons** ; seuils ajustés sur la calibration **seule**
- Mesures : top-k, ECE, Brier, courbe couverture-risque

> Le harness estampille lui-même chaque rapport : modèle utilisé, et alerte si l'échantillon est trop petit.

---

# Résultats

## 12 cas — 5 en calibration, 7 en test

@chart results

> Les précisions sont au coude à coude, les couvertures non. Comparer les premières sans les secondes n'a pas de sens.

---

# Ce que ces chiffres disent

## Et ce qu'ils ne disent pas

- **Ils n'établissent aucune supériorité** — à 7 cas, un seul cas déplace le top-1 de 14 points
- **L'ECE élevé n'est pas une erreur de diagnostic** — c'est une sous-confiance assumée par conception
- **Ils valident la plomberie** — trois approches, 12 cas jamais vus, **zéro exception**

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
