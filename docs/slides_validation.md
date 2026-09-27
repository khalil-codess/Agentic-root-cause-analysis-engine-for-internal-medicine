# Moteur d'analyse de cause racine pour la médecine interne

- Réunion de validation — ce qui est construit, ce qui tourne, ce qui manque
- Mohamed Khalil Kouki — INSAT
- DeepShift AI — Projet 1 (Healthcare) — Stage d'été 2026

---

# Le problème

## Pourquoi un différentiel produit par un LLM n'est pas utilisable en clinique

- On ne sait pas **d'où vient** une affirmation — aucune source vérifiable
- On ne sait pas **à quel point** le système y croit — un rang n'est pas une confiance
- Il **répond toujours** — même quand les données ne permettent pas de trancher

> Un système qui ne sait pas se taire est plus dangereux qu'un système qui se trompe.

---

# Ce que le moteur produit

## Une réponse à chacun des trois défauts

- Un **différentiel classé** de causes racines, à partir d'une image clinique structurée
- Chaque hypothèse porte sa **chaîne de preuves** — supportantes **et** contradictoires
- Chaque preuve **cite un passage** réellement récupéré dans une base vérifiée
- Une **confiance calibrée**, distincte du rang
- Une **porte d'abstention** capable de refuser de répondre et d'escalader

> Principe directeur : toute affirmation doit citer un passage récupéré. Une affirmation non ancrable est **rejetée**, pas atténuée.

---

# Périmètre clinique

## Arrêté avec le clinicien — profondeur avant largeur

| Élément | État |
|---|---|
| Présentations | Hyponatrémie, anémie, dyspnée inexpliquée |
| Causes racines | 17, toutes résolues en concepts UMLS |
| Liens finding vers cause | 101, pondérés et curés à la main |
| Validation clinicien | Les 17 correspondances UMLS validées |

- Élargir sans clinicien produirait une ontologie non validée — donc des poids qui ne veulent rien dire

---

# Architecture

## Sept nœuds, état persisté, trace auditable

- **hypothesis_generation** — candidats bornés par l'ontologie de la présentation
- **evidence_retrieval** — BGE-M3 hybride dense + sparse sur Qdrant
- **evidence_weighting** — classement supports / contradicts, citation obligatoire
- **refinement** — boucle bornée si les preuves sont trop minces
- **ranking** — agrégation des scores
- **calibration** — confiance verbalisée mélangée au score dérivé, puis conformal
- **abstain_gate** — 4 règles, décision de s'engager ou d'escalader

> Chaque nœud est une fonction pure `RCAState -> dict`, sans dépendance au framework — donc testable isolément.

---

# Les fondations

## Ce sur quoi le raisonnement s'appuie

| Brique | État mesuré |
|---|---|
| Base de connaissances | 1 645 passages indexés dans Qdrant, recherchables |
| Ontologie causale | 109 nœuds / 118 arêtes (networkx), sérialisée |
| Embeddings | BGE-M3 dense 1024-d + sparse, fusion RRF |
| Garde-fou de citation | Supprime la preuve non traçable, **réécrit** la citation depuis le passage réel |

---

# Ce qui tourne aujourd'hui

## Vérifié par exécution, pas par relecture

| Composant | État |
|---|---|
| Agent LangGraph 7 nœuds | Tourne de bout en bout, état checkpointé inspectable |
| Base + ontologie | Indexées, recherchables, requêtes réelles validées |
| Calibration + abstention | Implémentées, seuils fittés sur données |
| Harness d'évaluation | 3 runners sur 12 cas, **0 exception** |
| Démo de transparence | 3 modes, en direct contre le vrai LLM et Qdrant |
| Suite de tests | **274 tests**, hors-ligne, ~23 s, sans clé API |

---

# La démo — trois modes

## Le même moteur, trois façons de lui donner l'information

- **Analyse statique** — tout le dossier d'un coup ; montre la chaîne de preuves citée et la trace complète
- **Chat interactif** — le patient s'ouvre, le moteur interroge pas à pas ; vous pouvez intervenir
- **Consultation automatique** — le moteur mène seul l'interrogatoire, façon OSCE
- La comparaison aux deux baselines tourne côte à côte, en direct

> `single_prompt` produit un diagnostic **sans une seule citation vérifiable**. C'est visible à l'écran.

---

# La consultation séquentielle

## Ce que l'évaluation statique ne peut pas mesurer

- Le patient ouvre avec sa **plainte seule** — les résultats biologiques sont cachés
- Le moteur pose la question dont il a besoin pour lever son incertitude
- Il réévalue après chaque réponse, jusqu'à s'engager ou escalader

| Avant correctif | Après correctif |
|---|---|
| 4 tours sur une question inrépondable | 1 question |
| Aucune réponse exploitable | Valeurs biologiques réelles |
| Aucun diagnostic | **SIADH** — la cause de référence |

---

# Protocole d'évaluation

## Le protocole est le livrable — avant les chiffres

- Corpus : **12 case reports PMC** en accès ouvert, jamais vus par le moteur
- Split **conscient des doublons** : composantes connexes, pas cas par cas
- Seuils fittés **sur la calibration uniquement**, évalués sur le test
- Comparaison aux deux baselines imposées : `single_prompt` et `retrieval_only`
- Métriques : top-k, DDx recall, ECE, Brier, coverage-risk, lift d'abstention

> Le harness estampille lui-même chaque rapport : modèle utilisé, et avertissement de sous-puissance sous 30 cas de test.

---

# Résultats

## 12 cas, split 5 calibration / 7 test, seed 42

| Métrique | RCA | single_prompt | retrieval_only |
|---|---|---|---|
| Top-1 accuracy | 1,000 | 1,000 | 0,857 |
| ECE | 0,634 | 0,597 | 0,587 |
| Couverture (répond) | 1,000 | 0,571 | 0,429 |
| Lift d'abstention | 0,000 | 0,000 | +0,250 |

- Les trois runners ont tourné **sans une seule exception** sur les 12 cas

---

# Lecture honnête de ces chiffres

## Ce qu'ils établissent, et ce qu'ils n'établissent pas

- **Aucune supériorité ne peut être revendiquée.** À 7 cas de test, un seul cas déplace le top-1 de 14 points — l'écart 100 % / 85,7 % représente **exactement un cas**
- **L'ECE élevé n'est pas une erreur de diagnostic** — c'est une sous-confiance systématique, conséquence assumée de la masse réservée qui empêche la sur-confiance
- **Le top-1 ne mesure pas tout** — deux systèmes de même top-1 n'ont pas la même valeur si l'un est auditable et l'autre non

> Ce que ce run établit : la plomberie tient de bout en bout, contre un vrai modèle et de vrais patients.

---

# Ce que l'exécution réelle a rattrapé

## Aucun de ces défauts ne levait d'erreur — chacun aurait produit un chiffre faux

| Défaut | Ce qu'il aurait produit |
|---|---|
| Seuil d'abstention fitté sur **un seul cas** | Un risque annoncé de 0,000, ratant la cible d'un facteur deux |
| **69 fuites** entre calibration et test | Seuils évalués sur les copies des cas ayant servi à les fitter |
| ECE calculée via `max()` | La justesse d'une cause comparée à la confiance d'une autre |
| Requête de récupération polluée | Le passage diagnostique du SIADH **jamais récupéré** |

> Deux principes en découlent : **jamais de repli silencieux**, et **mutation testing** de chaque garantie annoncée.

---

# Limites assumées

## Énoncées ici plutôt que découvertes par vous

- **Le modèle imposé n'a pas été exécuté** — aucun crédit API obtenable. Couche LLM conçue interchangeable dès la S1 : `agent/nodes.py` n'a pas changé d'une ligne
- **Aucun cas co-curé clinicien** — le clinicien a validé les 17 correspondances UMLS mais n'était pas disponible pour la curation
- **Base de connaissances substituée** — MSD/Merck sous copyright ; StatPearls + Wikipedia, substitution validée par l'encadrant
- **Paramètres non ajustés** — trois poids sont des placeholders explicites, nommés comme tels dans le code
- **Quota** — **500 requêtes par jour et par modèle** (chiffre renvoyé par l'API dans le 429), soit ~100 cas/jour pour le moteur : l'évaluation du §6.2 en a consommé l'essentiel

---

# Décisions attendues de vous

## Ce qui débloque la suite

- **Accès Opus** — le harness est prêt, seul le fournisseur change dans la configuration. C'est la seule chose qui rend les chiffres publiables
- **Cas co-curés clinicien** — 30 à 50 cas. À défaut, valider le repli sur les case reports en accès ouvert, avec le biais de publication documenté
- **Substitution de base de connaissances** — confirmer par écrit l'accord sur StatPearls + Wikipedia, à joindre au rapport
- **Règle d'escalade** — trancher si une seule cause ancrable doit déclencher une escalade

> Sans accès Opus, le projet reste complet en méthode et en code, mais aucun chiffre ne pourra être présenté comme résultat principal.
