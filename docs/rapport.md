# Moteur d'analyse de cause racine assisté par IA pour la médecine interne

**Projet 1 — Healthcare · DeepShift AI · Stage d'été 2026**  
Mohamed Khalil Kouki · INSAT

---

## 1. Problème et positionnement

Un différentiel diagnostique produit par un modèle de langage souffre de trois défauts
qui le rendent inutilisable en clinique : on ne sait pas **d'où vient** une affirmation,
on ne sait pas **à quel point** le système y croit, et il **répond toujours**, même quand
les données ne permettent pas de trancher.

Ce projet construit un moteur qui transforme une image clinique structurée en un
**différentiel classé de causes racines**, où chaque hypothèse porte :

- sa **chaîne de preuves** — supportantes *et* contradictoires — chacune citant un passage
  d'une base de connaissances vétée ;
- une **confiance calibrée**, assortie d'un ensemble de prédiction à couverture garantie ;
- et une **porte d'abstention** capable de refuser de répondre et d'escalader.

**Périmètre clinique**, arrêté avec un clinicien : hyponatrémie, anémie, dyspnée
inexpliquée — **17 causes racines**, **101 liens** `finding → cause` pondérés.

Le principe directeur est la **génération contrainte par citation** : toute affirmation
sur une cause doit pointer un passage réellement récupéré. Une affirmation non ancrable
est **rejetée**, pas atténuée.

---

## 2. Architecture

```
   PatientCase (pydantic)
        │
        ▼
┌───────────────────────────────────────────────────────────────┐
│  Machine à états LangGraph                                    │
│  hypothesis_generation → evidence_retrieval →                 │
│  evidence_weighting → refinement ⟲ (boucle bornée) →          │
│  ranking → calibration → abstain_gate                         │
│  État persisté (checkpointer) → trace auditable               │
└───────────────────────────────────────────────────────────────┘
        │                        │
  Base de connaissances    Ontologie causale
  BGE-M3 → Qdrant          networkx : 109 nœuds, 118 arêtes
  1 645 passages           17 causes, CUI UMLS résolus
        └────────┬───────────────┘
                 ▼
       RankedDifferential
```

Sept nœuds, chacun une fonction pure `RCAState → dict` sans dépendance au framework,
donc testable isolément. Le détail complet figure dans `docs/architecture.md`.

**Composants clés :**

| Composant | Rôle |
|---|---|
| `agent/citations.py` | Supprime toute preuve non traçable et **réécrit** la citation depuis le passage réel |
| `calibration/scoring.py` | Score borné dans [0,1) à partir de deux canaux : preuves récupérées **et** arêtes d'ontologie |
| `calibration/conformal.py` | Prédiction conforme split (LAC), fittée **par présentation** |
| `calibration/abstain.py` | 4 règles d'abstention, seuils ajustés sur données |
| `ontology/findings.py` | Le chaînon entre les données structurées et l'ontologie |

---

## 3. Décisions de conception

Les décisions ci-dessous ont toutes été prises après qu'une exécution réelle a montré
que l'alternative évidente échouait. Les quatorze sont documentées dans
`docs/architecture.md` §4 ; voici les plus structurantes.

### 3.1 Une cause réfutée reste dans le différentiel

La règle d'élagage ne supprime qu'une cause **sans aucune preuve ancrée**. Une cause
portant uniquement des preuves contradictoires est conservée, score 0, en bas de liste.

*Motif* : « on a envisagé X et voici pourquoi on l'écarte » est un livrable de premier
ordre — c'est précisément ce qu'un clinicien doit pouvoir auditer.

### 3.2 Somme saturante plutôt que noisy-OR

`score = saturate(support) × (1 − saturate(contradiction))`, avec `saturate(m) = m/(m+k)`.

Le noisy-OR, pourtant le choix classique pour combiner des preuves indépendantes, **sature
trop vite** : trois preuves de poids 0,85 donnent 0,997, ce qui aplatit toutes les
hypothèses bien étayées et détruit la discrimination du classement — la raison d'être
d'un différentiel. La somme saturante donne 0,56.

La forme **multiplicative** est délibérée : une contradiction forte tire le score vers
zéro proportionnellement et ne peut pas être annulée en empilant du support.

### 3.3 Les flags biologiques sont aveugles au contexte

Une osmolalité urinaire à 420 mOsm/kg est dans la plage physiologique 50-1200 — donc
« normale ». Chez un hyponatrémique, elle est **inappropriément concentrée**, ce qui *est*
le critère du SIADH.

Avant `ontology/findings.py`, la correspondance mesurée entre les labos des cas et les
findings de l'ontologie était **nulle** : les forces d'arêtes curées par le clinicien ne
servaient à rien. Les seuils de Schwartz-Bartter, tirés de la base de connaissances,
font le lien.

### 3.4 Le conformal est calibré par présentation

La garantie de couverture ne tient que si calibration et test sont **échangeables**. Les
cas de dyspnée issus de DDXPlus ne le sont pas avec des cas d'hyponatrémie : autres
causes, autre présentation, et **aucune donnée biologique**. Le calibrateur **refuse** une
présentation sur laquelle il n'a pas été fitté, plutôt que de rendre un nombre sans
garantie derrière.

### 3.5 La confiance verbalisée est mélangée, jamais substituée

La confiance verbalisée des modèles de langage est notoirement sur-estimée. Elle est
donc **mélangée** au score dérivé (poids 0,35, sous 0,5 délibérément : le score dérivé est
traçable jusqu'aux passages cités, l'élicité ne l'est pas), chaque cause est notée
**indépendamment**, et le modèle doit énoncer **ce qui le ferait changer d'avis**.

Garde-fou : une cause sans preuve supportante ancrée **ne peut pas** être remontée par la
confiance élicitée — cela réintroduirait exactement la croyance non ancrée que le moteur
combat.

---

## 4. Données

DDXPlus et AgentClinic ont tous deux été **audités avant usage**, et ces audits ont
changé la conception.

### 4.1 DDXPlus — audité, puis restreint

1 025 602 cas, 49 conditions, 223 evidences, **aucune valeur biologique** (recherche
explicite sodium / hémoglobine / ferritine / MCV / BNP / créatinine / osmolalité → zéro
résultat).

| Présentation | Couverture |
|---|---|
| Dyspnée | 5 causes sur 6 ✅ |
| Anémie | label plat et indifférencié — inutilisable comme cause racine |
| Hyponatrémie | **0 %** — aucune condition électrolytique |

L'adaptateur est donc **restreint à la dyspnée** : émettre des cas dégradés pour les deux
autres présentations aurait empoisonné le set de calibration. **300 cas** générés,
équilibrés à 60 par cause.

### 4.2 AgentClinic — le protocole retenu, pas le jeu de cas

Sur 107 scénarios MedQA, **2 tombent dans le périmètre**. Un troisième match apparent,
« Intraventricular Hemorrhage », est une hémorragie cérébrale néonatale et non une cause
d'anémie par spoliation.

Ce qui est adopté est le **protocole** : une consultation OSCE où le médecin doit
*demander* l'information. Le moteur y est particulièrement adapté sans rien
réimplémenter — la porte d'abstention dit « je ne peux pas trancher », et la confiance
verbalisée fournit déjà **la question suivante**.

### 4.3 Vignettes synthétiques

**14 vignettes vétées** (8 anémie, 6 hyponatrémie), dont 3 hard negatives, produites par
une fabrique à trois passes : génération seedée sur l'ontologie, **auto-critique** aveugle
à l'étiquette cible, et hard negatives tirés des paires near-miss.

**0 quasi-doublon** à Jaccard 0,75 — contre 188/300 pour DDXPlus à 0,80.

> ⚠️ Une vignette générée *depuis* l'ontologie et jugée par un moteur qui raisonne *avec*
> la même ontologie est **circulaire**. Ces cas servent à la couverture, au volume de
> calibration et au stress — **jamais** aux métriques headline.

### 4.4 Contamination du split — une correction méthodologique

188 des 300 cas DDXPlus appartiennent à des grappes de quasi-doublons au seuil de Jaccard
0,80, certaines paires étant **textuellement identiques**. Un split naïf laissait
**69 paires à cheval** entre calibration et test : les seuils fittés d'un côté étaient
évalués sur les copies de l'autre, et **toutes les métriques en sortaient gonflées sans
qu'aucune erreur ne le signale**.

Le split se fait désormais par composantes connexes du graphe de similarité, donc
transitif. **Fuites : 69 → 0.** La taille d'échantillon effective des 300 cas est de
**211 groupes**, pas 300.

---

## 5. Protocole d'évaluation

Le harness **sépare d'abord**, fitte les paramètres (seuil de marge, quantile conformal)
sur la moitié calibration **uniquement**, et mesure sur la moitié test. Fitter sur les cas
dont sortent les chiffres les gonflerait tous. Le manifeste du split est enregistré dans
le rapport JSON, pour qu'un relecteur vérifie qu'il n'a pas été choisi après coup.

**Les trois runners comparés :**

| | Retrieval | Pondération par cause | Citation vérifiée | Boucle |
|---|---|---|---|---|
| `single_prompt` | non | non | non | non |
| `retrieval_only` | 1 requête partagée | non | **non** | non |
| **Moteur RCA** | par cause | oui | **oui** | oui |

`single_prompt` isole l'apport de **l'ancrage** ; `retrieval_only` isole l'apport de **la
boucle agentique** par-dessus du RAG simple.

**Équité de la comparaison** : les baselines reçoivent la **même liste fermée de causes** et
la **même masse réservée** pour normaliser les confiances. Sans cela, leur top-1 mesurerait
le formatage plutôt que le diagnostic, et une baseline rendant une cause à 1,0 paraîtrait
parfaitement calibrée par construction.

**Métriques** : top-k, DDx recall, ECE, Brier, courbe risque-couverture, AURC, et
`abstention_lift` — la différence de taux d'erreur entre les cas déférés et les cas
traités. Cette dernière est la métrique de sécurité : un moteur qui défère sur tout a un
risque nul et une valeur nulle ; seul un lift franchement positif justifie la porte.

---

## 6. Résultats

**Corpus** : 12 cas issus de case reports publiés en accès ouvert (PMC), couvrant les
trois présentations, split 5 cas de calibration / 7 cas de test (seed 42, fitté sur la
calibration uniquement — voir §5). **Modèle** : `google:gemini-3.5-flash-lite` — le rapport
généré par le harness porte lui-même les deux bannières suivantes, reproduites telles
quelles :

> `*** DEVELOPMENT RUN — not the mandated model (Claude Opus 4.x). These numbers must
> not be reported as headline results. ***`
>
> `*** UNDERPOWERED — 7 test cases. Differences between runners are not interpretable
> below ~30; top-1 alone moves in steps of 0.14. ***`

Les trois runners ont tourné **sans échec** sur les 12 cas (0 exception, 0 abandon).

| Métrique | RCA | single_prompt | retrieval_only |
|---|---:|---:|---:|
| Cas de test | 7 | 7 | 7 |
| Top-1 accuracy | 1,000 | 1,000 | 0,857 |
| Top-3 / Top-5 accuracy | 1,000 | 1,000 | 1,000 |
| ECE | 0,634 | 0,597 | 0,587 |
| Brier | 0,419 | 0,376 | 0,470 |
| AURC | 0,000 | — | 0,012 |
| Couverture (répond) | 1,000 | 0,571 | 0,429 |
| Risque si répond | 0,000 | 0,000 | 0,000 |
| Risque si défère | 0,000 | 0,000 | 0,250 |
| Lift d'abstention | 0,000 | 0,000 | **+0,250** |

### Lecture honnête de ces chiffres

**La taille d'échantillon domine tout.** Avec 7 cas de test, une seule différence de
classement déplace le top-1 de 14 points. L'écart 100 % / 85,7 % entre RCA et
`retrieval_only` représente **exactement un cas** — ni plus, ni moins. Aucune conclusion
de supériorité ne peut en être tirée à ce stade.

**`DDx recall` est à 0,000 pour les trois runners, et ce n'est pas un résultat de
performance.** Contrairement aux cas DDXPlus, qui portent un différentiel de référence
(`gold_differential`), les case reports n'en fournissent pas : la métrique n'a rien à
noter et retourne sa valeur par défaut. Elle est rapportée ici par souci d'exhaustivité,
mais ne doit pas être lue comme « le moteur ne recouvre jamais le différentiel de
référence ».

**ECE et Brier restent élevés malgré une précision quasi parfaite.** Les trois runners
diagnostiquent juste dans l'immense majorité des cas, mais leurs confiances ne collent
pas à cette justesse — signe d'une **sous-confiance systématique** plutôt que d'erreurs de
diagnostic. C'est cohérent avec la conception : la masse réservée `UNEXPLAINED_MASS`
(`calibration/scoring.py`, `baselines/common.py`) empêche délibérément la sur-confiance
d'une hypothèse unique, au prix d'une confiance rapportée plus basse quand la chaîne de
preuves est courte — ce qui est structurellement le cas sur des case reports, plus
concis qu'un dossier clinique complet.

**Le moteur RCA n'a jamais déféré (couverture 1,0), contrairement aux deux baselines.**
Une lecture plausible, cohérente avec l'architecture mais **non confirmée par une
instrumentation par cas** : le calibrateur conforme est dégénéré sur cet échantillon
(`qhat=None` pour les trois présentations — le set de calibration de 5 cas est trop petit
pour la garantie visée), donc l'ensemble de prédiction retourné à la règle R4 correspond
directement au différentiel produit par chaque runner. Le nœud `evidence_weighting` du
moteur RCA **élague** les causes sans preuve citée (`agent/citations.py`) avant le
classement, tandis que les baselines renvoient plus souvent la liste complète des causes
plausibles — ce qui, avec `conformal_max_set_size=4`, peut déclencher R4 plus fréquemment
pour elles. Cette lecture reste une hypothèse d'architecture, pas un résultat mesuré.

**`retrieval_only` obtient le seul lift d'abstention positif (+0,250).** Sur les 4 cas où
il a déféré, celui qui aurait été mal répondu s'y trouvait précisément — la porte a
« attrapé » l'unique erreur du runner. Un signal encourageant sur le principe, mais tiré
d'un seul cas parmi quatre déférés : anecdotique, pas statistique.

### Ce que ce run établit malgré tout

Indépendamment de l'interprétation des chiffres, ce run **valide la plomberie** de bout en
bout, contre un vrai modèle et de vrais patients : la comparaison à trois tourne sans
exception sur un corpus jamais vu ; le split conscient des doublons, le fitting sur
calibration séparé du test, l'estampillage du modèle et l'avertissement de sous-puissance
se déclenchent tous correctement en conditions réelles, pas seulement sous mock.

**Reproductibilité** — manifeste du split (seed 42) :
- Calibration : `pmc13463310_bone_marrow_failure_infi_3`, `pmc13427671_siadh_0`,
  `pmc13084370_pseudohyponatraemia_tran_0`, `pmc13530274_haemolytic_anaemia_1`,
  `pmc13530497_pulmonary_embolism_1`
- Test : `pmc13451634_endocrine_hypothyroidism_1`, `pmc13536906_haemolytic_anaemia_0`,
  `pmc13282070_hypovolaemic_hyponatraem_4`, `pmc13404000_siadh_1`,
  `pmc11700704_pseudohyponatraemia_tran_2`, `pmc12863219_endocrine_hypothyroidism_2`,
  `pmc13531334_pneumonia_infection_1`

Rapport complet : `outputs/eval_final.json`.

---

## 7. Limites

Elles sont énoncées ici plutôt que découvertes par le lecteur.

**Le modèle imposé n'a pas été exécuté.** Le brief impose Claude Opus 4.x. Aucun crédit
API n'a pu être obtenu — ni par l'entreprise, ni autrement. Les cinq modules dépendant
d'un LLM ont donc été écrits et validés sur un fournisseur gratuit. La couche LLM ayant
été conçue interchangeable dès la première semaine, `agent/nodes.py` n'a pas changé d'une
ligne. **Tout rapport produit dans ces conditions est estampillé
`DEVELOPMENT RUN — must not be reported as headline results` par le code lui-même.**

**Aucun cas co-curé clinicien.** Le brief réserve les métriques headline à des cas
co-curés ; un seul cas de démonstration existe. Les chiffres présentés portent donc sur
des cas DDXPlus, qui sont synthétiques et dépourvus de biologie. Le clinicien a validé
les 17 correspondances UMLS mais n'a pas été disponible pour la curation de cas.

**Base de connaissances substituée.** MSD/Merck étant sous copyright, la base repose sur
StatPearls (relu par des cliniciens) et Wikipedia. Substitution **validée par
l'encadrant** pour un usage non commercial. StatPearls étant en CC BY-NC-ND, la base
combinée relève de la licence la plus restrictive : si le moteur devait être
industrialisé, StatPearls devrait en être retiré.

**Paramètres non ajustés.** `EVIDENCE_SCALE` (2,0), `ONTOLOGY_WEIGHT` (0,6) et
`ELICITED_WEIGHT` (0,35) sont des **placeholders** explicites. Les seuils d'abstention,
eux, sont fittés sur données avec vérification de généralisation.

**Seuils cliniques à valider.** Chaque cut-off de `CONTEXTUAL_RULES` est une assertion
clinique. Ceux de l'hyponatrémie viennent des critères de Schwartz-Bartter cités dans la
base ; les autres sont conventionnels.

**Contrainte de quota.** Le tier gratuit plafonne à 20 requêtes par jour et par modèle,
soit environ 4 cas/jour pour le moteur. C'est une contrainte de dimensionnement de
l'évaluation, et elle explique la taille des runs présentés.

---

## 8. Ce que la démarche a produit

Les défauts les plus graves de ce projet n'ont pas été trouvés par relecture mais par
**exécution réelle**, et **aucun ne levait d'erreur**. Chacun aurait produit un chiffre faux
dans ce rapport.

| Défaut | Ce qu'il aurait produit |
|---|---|
| Seuil d'abstention fitté sur **un seul cas** | Un risque annoncé de 0,000, lu comme un ajustement parfait, ratant la cible d'un facteur deux sur held-out |
| **69 fuites** entre calibration et test | Des métriques gonflées, seuils évalués sur les copies des cas ayant servi à les fitter |
| ECE calculée via `max()` au lieu du top-1 | La justesse d'une cause comparée à la confiance d'une autre |
| Requête de récupération polluée | Le passage diagnostique du SIADH **jamais récupéré** ; corrigé, il passe au rang 1 |
| Ontologie déconnectée des données | Les forces d'arêtes curées par le clinicien inutilisées |
| Cause normalisée vers un **signe** | « Insuffisance médullaire » → *Pancytopénie* ; corrigé en aplasie + myélophtise |

Deux principes en ont découlé et sont appliqués partout :

**Jamais de repli silencieux.** Un composant qui ne peut pas faire son travail le **dit**.
La résolution UMLS s'arrête sur une clé rejetée ; le conformal refuse une présentation
non calibrée ; la déidentification refuse de tourner sans moteur NER ; une règle
d'abstention non évaluable est signalée au lieu d'être considérée comme passée.

**Mutation testing systématique.** Chaque garantie annoncée est vérifiée en **cassant
délibérément le code**. Une suite verte ne prouve rien si elle ne peut pas échouer. La
pratique a révélé plusieurs de mes propres tests **vides** — assertions portant sur un cas
qui n'arrive jamais — et un test qui traversait un chemin nouveau **sans rien tester**.
Tous ont été réécrits.

---

## 9. Suite

**Immédiat** — obtenir un accès Opus et rejouer l'évaluation : le harness est prêt, seul
le fournisseur change dans la configuration. Obtenir 30 à 50 cas co-curés ; si le
clinicien reste indisponible, les case reports en accès ouvert offrent une vérité terrain
établie par des cliniciens (409 sur l'hyponatrémie, 1 397 sur l'anémie, en licence
ouverte), au prix d'un biais de publication à documenter.

**Court terme** — ajuster `EVIDENCE_SCALE`, `ONTOLOGY_WEIGHT` et `ELICITED_WEIGHT` sur le
set de calibration ; faire valider les seuils de `CONTEXTUAL_RULES` ; trancher avec le
clinicien si « une seule cause ancrable » doit déclencher une escalade.

**Plus loin** — étendre le périmètre au-delà des trois présentations, et faire tourner le
protocole de consultation séquentielle à l'échelle, qui mesure ce que l'évaluation
statique ne peut pas : si le moteur sait **quoi demander**, et s'il sait **s'arrêter**.

---

## Annexes

- `docs/architecture.md` — architecture détaillée, 14 décisions de conception justifiées
- `docs/journal_de_bord.md` — journal de construction, 18 composants
- `docs/sota_note.md` — note d'état de l'art
- `docs/scope_reasoning_schema.md` — périmètre et schéma de raisonnement clinicien
- `outputs/eval_ddxplus.json` — rapport d'évaluation brut, avec manifeste de split
- **À joindre** : trace écrite de l'accord de l'encadrant sur la substitution de base de
  connaissances

**Reproductibilité** : seeds fixés, identifiants dérivés du contenu, manifeste de split
enregistré, **296 tests** hors-ligne exécutés en 30 s à 2 min selon le cache d'imports (spaCy/Presidio dominent le démarrage) sans clé API ni service externe.
