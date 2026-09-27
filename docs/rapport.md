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

Deux exécutions sont rapportées, sur **deux corpus qui ne mesurent pas la même chose**.
La seconde ne remplace pas la première : elle achète de la puissance statistique en
perdant les deux tiers du périmètre clinique et la totalité de la biologie.

| | §6.1 — Case reports | §6.2 — DDXPlus |
|---|---|---|
| Cas (calibration / test) | 12 (5 / 7) | 64 (32 / 32) |
| Présentations | les 3 | dyspnée seule |
| Valeurs biologiques | oui, réelles | **aucune** |
| Différentiel de référence | non | oui |
| Puissance | sous-puissant | au-dessus du seuil |

### 6.1 Case reports publiés — réaliste, sous-puissant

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

### 6.2 DDXPlus — puissant, mais dyspnée seule et sans biologie

**Corpus** : 64 cas DDXPlus, split **32 calibration / 32 test** (seed 42), même modèle
`google:gemini-3.5-flash-lite`. 192 exécutions de cas, 107 minutes, **0 échec**.
Rapport complet : `outputs/eval_powered_ddxplus.json`.

Ce run a été lancé pour une raison précise : franchir le seuil d'interprétabilité que le
harness lui-même impose. Les deux changements structurels qui en découlent comptent
davantage que les chiffres d'exactitude.

**La bannière `UNDERPOWERED` ne se déclenche plus.** 32 cas de test contre un seuil de 30.

**La prédiction conforme produit une garantie, pour la première fois du projet.**

| Runner | qhat (dyspnée) | présentations dégénérées | n calibration |
|---|---:|---|---:|
| RCA | 0,833 | *(aucune)* | 32 |
| `single_prompt` | 0,855 | *(aucune)* | 32 |
| `retrieval_only` | 0,815 | *(aucune)* | 32 |

Tous les rapports précédents portaient `qhat: null` sur les trois présentations. Le
calibrateur n'était pas cassé : il **refusait** de garantir une couverture sur 2 cas quand
le minimum est de 9 (`ceil(1/alpha) − 1`, §3.4). Avec 32, il fonctionne comme conçu. Un
composant imposé par le brief passe donc de « ne produit rien » à « produit une garantie ».

| Métrique | RCA | single_prompt | retrieval_only |
|---|---:|---:|---:|
| Cas de test | 32 | 32 | 32 |
| Top-1 accuracy | 0,844 | **0,875** | 0,781 |
| Top-3 accuracy | 0,906 | 1,000 | 1,000 |
| DDx recall | 0,668 | 0,881 | **0,964** |
| ECE | 0,570 | 0,547 | 0,485 |
| Brier | 0,560 | 0,530 | 0,565 |
| AURC | 0,020 | 0,096 | 0,114 |
| Couverture (répond) | 0,938 | 1,000 | 1,000 |
| Risque si répond | 0,100 | 0,125 | 0,219 |
| Risque si défère | **1,000** | — | — |
| Lift d'abstention | **+0,900** | −0,125 | −0,219 |

#### Le résultat de sécurité

Le moteur a déféré sur **2 cas sur 32**, et **les deux auraient été mal répondus** : risque
0,100 quand il s'engage, 1,000 quand il défère, soit un lift de **+0,900**. Aucune des deux
baselines n'a jamais déféré, et toutes deux affichent un lift négatif.

C'est la porte d'abstention faisant exactement ce pour quoi elle est construite, sur un
corpus jamais vu. La réserve à énoncer avec le chiffre : il repose sur **2 cas déférés**.
La direction est celle qu'on espérait ; l'ampleur n'est pas estimable.

#### Les deux résultats qui ne favorisent pas le moteur

Ils sont ici, pas en note de bas de page.

**Top-1 : le moteur perd, et cela ne veut rien dire.** 0,844 contre 0,875 pour
`single_prompt`. Or 1/32 = 0,031, et l'écart *est* de 0,031 : **exactement un cas**.
Franchir n = 30 a supprimé la bannière, cela n'a pas rendu interprétable une différence
d'un cas. Ni victoire ni défaite ne doit être revendiquée ici.

**DDx recall : le moteur perd nettement, et cela veut dire quelque chose.** 0,668 contre
0,964 pour `retrieval_only` — 0,3 d'écart, bien trop pour un cas isolé. Le mécanisme le
plus plausible est la conception elle-même : `evidence_weighting` **élague les causes sans
preuve ancrée** (§3.1), or DDXPlus ne contient **aucune valeur biologique** (§4.1) et la
base de connaissances s'indexe précisément sur des seuils biologiques. Le moteur rend donc
des différentiels plus courts, et le recall en souffre.

Autrement dit : l'ancrage se comporte comme spécifié, sur un corpus incapable de
l'alimenter. Ce n'est pas un contre-argument à la conception, mais c'est une **limite réelle
du périmètre où elle s'applique**, et elle doit être présentée comme telle.

**ECE et Brier restent médiocres** pour les trois runners (0,485–0,570 / 0,530–0,565). La
calibration n'est pas résolue par la puissance statistique. Les trois paramètres
`EVIDENCE_SCALE`, `ONTOLOGY_WEIGHT` et `ELICITED_WEIGHT` restent des placeholders (§7) —
mais pour la première fois, les 32 cas de calibration permettraient de les ajuster.

#### Protocole de consultation AgentClinic — premiers chiffres

Le protocole séquentiel, jusqu'ici implémenté et testé mais branché à aucun harness,
produit enfin une mesure (`--sequential`, 3 cas, budget 4 questions) :

| Métrique | Valeur |
|---|---:|
| Convergence (le moteur s'engage) | 1,000 |
| Exactitude | 0,667 |
| Exactitude quand engagé | 0,667 |
| Questions posées en moyenne | 1,33 |

Sur 3 cas, c'est anecdotique. Ce qui change n'est pas le chiffre mais le fait qu'il
existe : un composant imposé par le brief ne mesurait rien.

#### Portée de ce run

DDXPlus est **restreint à la dyspnée** et dépourvu de biologie (§4.1). L'hyponatrémie et
l'anémie restent donc à **n = 7**, avec les calibrateurs dégénérés du §6.1. La puissance
gagnée couvre **une présentation sur trois**.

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
co-curés ; un seul cas de démonstration existe. Les chiffres présentés reposent donc sur
deux replis, chacun avec son défaut : les case reports du §6.1 sont de vrais patients avec
de vraies valeurs biologiques, mais publiés **parce qu'ils sont inhabituels** — biais de
publication à reporter avec toute métrique ; les cas DDXPlus du §6.2 sont synthétiques,
dépourvus de biologie et limités à la dyspnée. Le clinicien a validé les 17
correspondances UMLS mais n'a pas été disponible pour la curation de cas.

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

**Seuils médicamenteux à valider.** La liste de classes de `MEDICATION_FINDINGS`
(thiazidiques, diurétiques de l'anse, épargneurs potassiques, acétazolamide) est une
assertion clinique au même titre que les seuils ci-dessus. L'appariement est par
sous-chaîne et **ne lit pas la négation** : « furosémide arrêté le mois dernier »
déclenche `diuretic_use`, donc 0,6 de support pour l'hyponatrémie hypovolémique.
Acceptable sur des listes de médicaments, fragile sur du texte libre.

**Le quota est de 500 requêtes par jour et par modèle.** Ce chiffre n'est pas déduit : il
est renvoyé par l'API elle-même, dans le corps du 429 qui a fini par arriver.

```
Quota exceeded for metric: generate_content_free_tier_requests
limit: 500, model: gemini-3.5-flash-lite
quotaId: GenerateRequestsPerDayPerProjectPerModel-FreeTier
```

Deux affirmations successives de ce document étaient fausses, et il vaut mieux les
énoncer que les effacer :

| Affirmation | Statut |
|---|---|
| « 20 requêtes par jour, soit ~4 cas/jour » | **Faux** — le plafond réel est 25 fois plus haut |
| « une limite par minute, pas par jour » | **Faux aussi** — corrigé sur la base d'un 429 partiel, sans voir le budget journalier |

Les throttlings intermittents observés pendant le run du §6.2 étaient un **lissage par
minute à l'intérieur d'un budget journalier invisible**. Le run a consommé ~500-600
appels : il a donc épuisé le quota du jour, ce qu'une consultation lancée le soir même a
révélé en échouant immédiatement.

Conséquence de dimensionnement, désormais chiffrable : le moteur consomme ~5 appels par
cas, soit **~100 cas par jour et par modèle** tous runners confondus — et une évaluation à
64 cas sur trois runners en consomme l'essentiel. C'est ce qui a dimensionné les runs
présentés, et c'est la contrainte à opposer à toute demande d'évaluation plus large sans
accès payant.

**Ce qui n'atteint toujours pas l'ontologie.** `ontology/findings.py` lit désormais les
labos *et* les médicaments, mais ni `pmh`, ni `comorbidities`, ni `hpi`. Une vingtaine de
findings curés — `cardiac_history`, `oedema`, `smoking_history`, `orthopnoea`, `fever` —
restent donc inatteignables, et leurs arêtes pondérées inutilisées, exactement comme
`diuretic_use` avant sa correction.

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
| Arête `diuretic_use` **morte** : `medications` partait dans le prompt sans jamais atteindre l'ontologie | Un patient sous hydrochlorothiazide — cause médicamenteuse manuelle de l'hyponatrémie — ne contribuait rien par le chemin pondéré ; l'arête curée à 0,6 n'avait jamais servi |
| `is_mandated` testait le **fournisseur**, pas le modèle | Un run sur Haiku estampillé « modèle imposé », ses chiffres admis comme résultats principaux sous une garantie réservée à Opus |
| La porte `require_mandated_model` et l'estampille du rapport **se contredisaient** | Le même run passait la porte comme « reportable » et était enregistré `is_mandated: false` : l'un des deux mentait au lecteur |
| Aucun timeout sur les appels au modèle | Un appel suspendu bloquait un run entier indéfiniment — la politique de retry réagit aux erreurs, et une socket muette n'en lève aucune |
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

**Court terme** — trois chantiers que le run du §6.2 vient de rendre possibles ou urgents :

1. **Ajuster les trois placeholders.** `EVIDENCE_SCALE`, `ONTOLOGY_WEIGHT` et
   `ELICITED_WEIGHT` n'ont jamais pu être ajustés faute de set de calibration : il en
   comptait 2. Il en compte désormais 32 sur la dyspnée. C'est la piste la plus directe
   vers les ECE de 0,5 qui persistent partout.
2. **Connecter `pmh`, `comorbidities` et `hpi` à l'ontologie**, comme viennent de l'être
   les médicaments. Une vingtaine d'arêtes curées restent mortes ; le correctif est de
   même nature que celui de `diuretic_use`, sur une surface plus large.
3. **Reproduire le §6.2 sur les case reports** une fois le corpus élargi, pour que la
   puissance statistique et la biologie réelle coexistent enfin dans le même run — les
   deux runs actuels achètent l'une au prix de l'autre.

Puis faire valider les seuils de `CONTEXTUAL_RULES` **et la liste de classes
médicamenteuses** ; trancher avec le clinicien si « une seule cause ancrable » doit
déclencher une escalade.

**Plus loin** — étendre le périmètre au-delà des trois présentations, et faire tourner le
protocole de consultation séquentielle **à l'échelle** : il produit désormais des chiffres
(§6.2), mais sur 3 cas. C'est lui qui mesure ce que l'évaluation statique ne peut pas —
si le moteur sait **quoi demander**, et s'il sait **s'arrêter**.

---

## Annexes

- `docs/architecture.md` — architecture détaillée, 14 décisions de conception justifiées
- `docs/journal_de_bord.md` — journal de construction, 18 composants
- `docs/sota_note.md` — note d'état de l'art
- `docs/scope_reasoning_schema.md` — périmètre et schéma de raisonnement clinicien
- `outputs/eval_final.json` — run §6.1 (case reports, 12 cas), avec manifeste de split
- `outputs/eval_powered_ddxplus.json` — run §6.2 (DDXPlus, 64 cas), avec manifeste de
  split, qhat par présentation et métriques de consultation
- **À joindre** : trace écrite de l'accord de l'encadrant sur la substitution de base de
  connaissances

**Reproductibilité** : seeds fixés, identifiants dérivés du contenu, manifeste de split
enregistré, **296 tests** hors-ligne exécutés en 30 s à 2 min selon le cache d'imports (spaCy/Presidio dominent le démarrage) sans clé API ni service externe.
