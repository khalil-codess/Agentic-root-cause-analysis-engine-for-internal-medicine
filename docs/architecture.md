# Architecture — Moteur RCA agentique pour la médecine interne

**DeepShift AI · Projet 1 Healthcare** · document versionné, à jour au 3 septembre 2026

Ce document décrit **comment** le système est construit et **pourquoi** ces choix
ont été faits. Il complète le journal de bord (chronologique) et le rapport
d'évaluation (résultats). Il est versionné avec le code : toute modification
d'architecture doit s'y refléter.

---

## 1. Ce que fait le système

Le moteur transforme une **image clinique structurée** (symptômes, antécédents,
biologie, traitements) en un **différentiel classé de causes racines**. Chaque
hypothèse porte :

- sa **chaîne de preuves**, supportantes et contradictoires, chacune **citant** un
  passage de la base de connaissances ;
- une **confiance calibrée** ;
- et le système est traversé par une **porte d'abstention** qui peut refuser de
  répondre et escalader.

**Périmètre clinique** (3 présentations, arrêté avec le clinicien en Semaine 1) :
hyponatrémie, anémie, dyspnée inexpliquée — **17 causes racines**, **101 liens**
`finding → cause` pondérés.

Le principe directeur est la **génération contrainte par citation** : toute
affirmation sur une cause doit pointer un passage réellement récupéré. Une
affirmation non ancrable est rejetée, pas atténuée.

---

## 2. Vue d'ensemble

```
   PatientCase (pydantic)
        │
        ▼
┌───────────────────────────────────────────────────────────────┐
│  Machine à états LangGraph  (rca/agent/graph.py)              │
│                                                               │
│  hypothesis_generation ──▶ evidence_retrieval ──▶             │
│  evidence_weighting ──▶ refinement ──┐                        │
│         ▲                            │ (boucle bornée)        │
│         └────────────────────────────┘                        │
│                    │                                          │
│                    ▼                                          │
│  ranking ──▶ calibration ──▶ abstain_gate                     │
│                                                               │
│  État RCAState persisté (checkpointer) → trace auditable      │
└───────────────────────────────────────────────────────────────┘
        │                        │
        ▼                        ▼
  Base de connaissances    Ontologie causale
  BGE-M3 → Qdrant          networkx (109 nœuds, 118 arêtes)
  1 645 passages           17 causes, CUI UMLS résolus
        │                        │
        └────────┬───────────────┘
                 ▼
       RankedDifferential
       { hypothèses classées, preuves citées,
         confiance calibrée, set conformal,
         décision d'abstention, trace }
```

---

## 3. Modules

### 3.1 Contrats de données — `rca/schemas.py`

Source unique de vérité, en pydantic v2. Tous les modules échangent ces types
plutôt que des dictionnaires libres, ce qui maintient la chaîne de raisonnement
**typée et auditable**.

| Type | Rôle |
|---|---|
| `PatientCase` | entrée structurée ; `gold_root_cause`, `gold_differential`, `provenance` pour l'évaluation |
| `LabValue` | valeur biologique + plage de référence, avec un `flag` low/normal/high |
| `Evidence` | une preuve, sa polarité, son **passage source obligatoire**, sa citation, son poids |
| `Hypothesis` | une cause candidate, ses preuves pour/contre, son score, sa confiance |
| `RankedDifferential` | la sortie : hypothèses triées, abstention, set conformal, trace |

### 3.2 Base de connaissances — `rca/kb/`

| Fichier | Rôle |
|---|---|
| `ingest.py` | découpage des sources en passages citables (front-matter → source + URL) |
| `embed.py` | BGE-M3 : vecteur dense 1024-d **et** poids lexicaux creux, en une passe |
| `qdrant_store.py` | index hybride, fusion **RRF** dense + creux, filtré par présentation |
| `retriever.py` | `retrieve(query, presentation, k)` → passages citables |

**1 645 passages** : 667 StatPearls (relu par des cliniciens, sections *Etiology /
Pathophysiology / Evaluation / Differential Diagnosis*) et 978 Wikipedia.

Le hybride dense + creux est retenu parce que la recherche purement sémantique
rate les termes médicaux exacts (`ferritine`, `BNP`) qu'un appariement lexical
capte immédiatement.

### 3.3 Ontologie causale — `rca/ontology/`

Graphe orienté networkx : nœuds `presentation` / `cause` / `finding`, arêtes
`supports` / `contradicts` pondérées dans [0,1], dérivées de
`config/presentations.yaml` (co-curé clinicien).

- `graph.py` — construction et interrogation
- `umls.py` — résolution UMLS/SNOMED via l'API UTS
- `findings.py` — **le chaînon entre les cas et l'ontologie** (voir §4.3)
- `build.py` — sérialisation

Les **17 causes portent leur CUI UMLS**, validés par le clinicien et persistés
dans `presentations.yaml` (et non seulement dans le pickle, qui est un artefact de
build reconstruit à chaque fois).

### 3.4 Boucle agentique — `rca/agent/`

Sept nœuds, chacun une fonction pure `RCAState → dict` sans dépendance LangGraph,
donc testables isolément ; le câblage vit dans `graph.py`.

| Nœud | Rôle |
|---|---|
| `hypothesis_generation` | le modèle propose des causes, **bornées par l'ontologie** |
| `evidence_retrieval` | récupération hybride par cause |
| `evidence_weighting` | classement supports/contradicts + poids, **citation obligatoire** |
| `refinement` | arête conditionnelle : repasser avec un `k` élargi, ou continuer |
| `ranking` | agrégation bornée (`calibration/scoring.py`) |
| `calibration` | scores → confiances |
| `abstain_gate` | commit vs defer/escalate (`calibration/abstain.py`) |

`citations.py` est le garde-fou : il **supprime** toute preuve dont l'identifiant
de passage n'a pas été récupéré, et **réécrit** la citation depuis le passage réel
— le modèle ne peut donc pas inventer une source plausible.

### 3.5 Calibration et sécurité — `rca/calibration/`

| Fichier | Rôle |
|---|---|
| `scoring.py` | score borné dans [0,1) à partir de deux canaux : preuves récupérées + arêtes d'ontologie |
| `conformal.py` | prédiction conforme split (LAC), **par présentation** |
| `abstain.py` | 4 règles d'abstention + fitting des seuils sur données |
| `verbalized.py` | confiance élicitée du modèle, **mélangée** au score dérivé (§4.10) |

### 3.6 Données — `rca/data/`

- `ddxplus.py` — adaptateur DDXPlus, **restreint à la dyspnée** (voir §5.1)
- `case_reports.py` — corpus issu de **case reports publiés** en accès ouvert (§5.2)
- `synthetic.py` — fabrique de vignettes : génération, **auto-critique**, hard negatives
- `deidentify.py` — PHI (Presidio) + détection de quasi-doublons

### 3.7 Baselines — `rca/baselines/`

Les deux baselines que le brief impose de battre. Elles renvoient le même
`RankedDifferential` que le moteur, donc le harness les note sans cas particulier.

| | Retrieval | Pondération par cause | Citation vérifiée | Boucle |
|---|---|---|---|---|
| `single_prompt` | non | non | non | non |
| `retrieval_only` | 1 requête partagée | non | **non** | non |
| Moteur RCA | par cause | oui | **oui** | oui |

`single_prompt` isole donc l'apport de **l'ancrage** ; `retrieval_only` isole
l'apport de **la boucle agentique** par-dessus du RAG simple.

### 3.8 Couche LLM — `rca/llm/`

- `client.py` — surface publique stable (`complete`, `complete_json`)
- `providers.py` — trois backends interchangeables : **anthropic** (imposé),
  **google** (tier gratuit, développement), **ollama** (local)

### 3.9 Évaluation — `eval/`

- `metrics.py` — top-k, DDx recall, ECE, Brier, courbe risque-couverture, AURC,
  qualité d'abstention
- `run_eval.py` — harness : split, fitting sur calibration, mesure sur test
- `rubric.py` — grille clinicien, verdicts d'abstention, kappa pondéré
- `agentclinic_adapter.py` — protocole de consultation séquentielle (§4.12)

---

## 4. Décisions de conception

Chacune a été prise pour une raison précise, souvent après qu'une exécution réelle
a montré que l'alternative évidente échouait.

### 4.1 Une cause réfutée reste dans le différentiel

La règle d'élagage ne supprime qu'une cause **sans aucune preuve ancrée** (ni pour,
ni contre). Une cause portant uniquement des preuves *contradictoires* est
conservée, score 0, en bas de liste.

*Pourquoi :* « on a envisagé X et voici pourquoi on l'écarte » est un livrable de
premier ordre du moteur. C'est précisément ce que le clinicien doit pouvoir
auditer ; la supprimer détruirait la transparence.

### 4.2 Somme saturante plutôt que noisy-OR

`score = saturate(support) × (1 − saturate(contradiction))`, avec
`saturate(m) = m / (m + k)`.

*Pourquoi pas le noisy-OR*, pourtant le choix classique pour combiner des preuves
indépendantes : il sature trop vite. Trois preuves de poids 0,85 donnent 0,997, ce
qui aplatit toutes les hypothèses bien étayées et **détruit la discrimination du
classement** — la raison d'être d'un différentiel. La somme saturante donne 0,56.

*Pourquoi la forme multiplicative :* une contradiction forte tire le score vers
zéro **proportionnellement** ; elle ne peut pas être annulée en empilant du
support. C'est le comportement qu'exige un différentiel critique.

### 4.3 Les flags biologiques sont aveugles au contexte

`LabValue.flag` compare une valeur à sa plage de référence. Mais la signification
clinique est contextuelle : une osmolalité urinaire à 420 mOsm/kg est dans la plage
physiologique 50-1200 — donc « normale » — alors que chez un hyponatrémique elle
est **inappropriément concentrée**, ce qui est le critère du SIADH.

`ontology/findings.py` encode donc les seuils cliniquement signifiants
(`CONTEXTUAL_RULES`), et réconcilie les vocabulaires divergents entre le schéma des
cas et l'ontologie (`ALIASES` : `serum_osmolality` ↔ `plasma_osmolality`).

Sans ce module, la correspondance mesurée entre les labos d'un cas et les findings
de l'ontologie était **nulle**, et les forces d'arêtes curées par le clinicien ne
servaient à rien.

> ⚠️ Chaque seuil de `CONTEXTUAL_RULES` est une **assertion clinique**. Ceux de
> l'hyponatrémie viennent des critères de Schwartz-Bartter cités dans la KB ; les
> autres sont conventionnels. **Tous doivent être validés par le clinicien.**

### 4.4 Le conformal est calibré par présentation

La garantie de couverture de la prédiction conforme ne tient que si calibration et
test sont **échangeables**. Les cas de dyspnée issus de DDXPlus ne le sont pas avec
des cas d'hyponatrémie : autres causes, autre présentation, et surtout **aucune
donnée biologique**.

`threshold()` **refuse** une présentation sur laquelle il n'a pas été calibré,
plutôt que de rendre un nombre sans garantie derrière.

### 4.5 La requête de récupération n'est pas le libellé de la cause

Trois corrections, toutes révélées par une exécution réelle contre l'index :

1. Les findings **contradictoires** de la cause sont exclus — les inclure tire la
   recherche vers les causes rivales.
2. Les identifiants snake_case sont écrits en toutes lettres — la KB est de la
   prose, pas des identifiants.
3. Le **nom de la présentation** est retiré : Qdrant filtre déjà dessus, donc il
   n'apporte aucun signal, mais sa masse lexicale fait gagner l'article générique.

*Mesure :* le passage « SIADH / Diagnosis » est passé de **non récupéré** (k=4) au
**rang 1**.

### 4.6 Le repli PHI est explicite, jamais automatique

Presidio (NER) est le moteur réel. Un repli par expressions régulières existe, mais
il faut le demander explicitement : les regex attrapent les identifiants
*structurés* et **ne peuvent pas attraper les noms**, qui sont le PHI le plus
courant. Un repli silencieux rendrait un texte qui *paraît* nettoyé et ne l'est
pas — pire que refuser de le nettoyer.

### 4.7 Le split d'évaluation est conscient des quasi-doublons

Les cas DDXPlus sont générés par templates : **188 des 300 cas** appartiennent à des
grappes de quasi-doublons au seuil de Jaccard 0,80, certaines paires étant
textuellement identiques.

Un split naïf par cas laissait **69 paires à cheval** entre calibration et test :
les seuils fittés d'un côté étaient évalués sur les copies de l'autre, et toutes
les métriques en sortaient gonflées. Le split se fait donc par **composantes
connexes** du graphe de similarité (donc transitif). Fuites : **69 → 0**.

> La taille d'échantillon effective des 300 cas est de **211 groupes**, pas 300.
> Ce chiffre doit figurer dans le rapport.

### 4.8 Un seuil d'abstention doit être mesurable

`fit_margin_threshold` refuse tout seuil retenant moins de `min_kept` cas.

*Pourquoi :* sans ce plancher, le fitting pouvait retourner un seuil ne gardant
**qu'un seul cas** et annoncer un risque de **0,000** — ce qui se lit comme un
ajustement parfait alors que c'est du bruit, et qui ratait la cible d'un facteur
deux sur les données de test.

### 4.9 Les règles non évaluables sont signalées, pas ignorées

Sans calibrateur conformal, la règle R4 n'est pas silencieusement considérée comme
passée : elle est reportée dans les notes de la décision. « La garantie de
couverture n'a jamais été vérifiée » est une information dont le lecteur a besoin.

Elle ne force pas l'abstention pour autant : défèrer sur tous les cas parce que la
calibration n'existe pas encore rendrait le moteur inutile, ce qui n'est pas la
même chose qu'être sûr.


### 4.10 La confiance verbalisée est mélangée, jamais substituée

Le score dérivé dit combien de preuves ont été trouvées ; il ne dit pas à quel
point le raisonneur y croit. Les deux divergent précisément là où ça compte : un
différentiel bâti sur des preuves abondantes mais **non discriminantes** obtient un
score élevé et ne le mérite pas.

Le modèle est donc interrogé directement, mais son avis n'est pas cru sur parole —
la confiance verbalisée des LLM est notoirement sur-estimée :

- chaque cause est notée **indépendamment** (demander une somme à 1 pousse à
  répartir la masse plutôt qu'à exprimer une croyance) ;
- le modèle doit dire **ce qui le ferait changer d'avis** — une confiance sans
  condition d'infirmation est un nombre sans rien derrière, et la réponse remonte
  dans la trace ;
- la valeur est **mélangée** au score dérivé, pas substituée. `ELICITED_WEIGHT = 0.35`,
  sous 0,5 délibérément : le score dérivé est traçable jusqu'aux passages cités,
  l'élicité ne l'est pas.

**Garde-fou** : une cause sans preuve supportante ancrée ne peut pas être remontée
par la confiance élicitée. `scoring.py` rend la contradiction multiplicative
précisément pour qu'elle ne puisse pas être annulée ; laisser un nombre non
vérifiable relever une cause réfutée réintroduirait exactement la croyance non
ancrée que le moteur combat.

### 4.11 Les baselines reçoivent la même liste de causes

Une baseline libre d'inventer ses libellés produirait du texte qui ne correspond
presque jamais à une étiquette gold. Son top-1 mesurerait alors le **formatage**,
pas le diagnostic, et le moteur paraîtrait gagner pour une mauvaise raison.

Elles utilisent aussi la **même masse réservée** pour normaliser les confiances :
une baseline rendant une cause à 1,0 semblerait parfaitement calibrée par
construction et battrait le moteur sur l'ECE gratuitement.

### 4.12 D'AgentClinic, on retient le protocole et non les cas

Audit du jeu MedQA (2026-09-03) : **2 scénarios sur 107** tombent dans le périmètre
clinique du moteur — un asthme et une pneumonie, tous deux dyspnée. Un troisième
match apparent, « Intraventricular Hemorrhage », est une hémorragie cérébrale
néonatale et non une cause d'anémie par spoliation.

Le jeu de scénarios ne peut donc pas servir de corpus d'évaluation, pour la même
raison que DDXPlus : un benchmark généraliste face à un moteur volontairement
étroit.

Ce qui est adopté, c'est le **protocole** : une consultation de type OSCE où le
médecin doit *demander* l'information. Ce protocole s'applique à n'importe quel
corpus, et le moteur y est particulièrement adapté sans rien réimplémenter :

- la **porte d'abstention** décide si l'image actuelle suffit ;
- la **confiance verbalisée** élicite déjà « ce qui changerait mon évaluation », et
  cette réponse devient la question suivante.

Le mode séquentiel mesure ce que le mode statique ne peut pas : le nombre de
questions, la convergence, et surtout si le moteur a **cessé** de demander quand il
en savait assez. `converged=False` est enregistré tel quel — une consultation qui
n'aboutit pas est un échec, même si le classement final est juste.

**Branchement dans le harness.** Le protocole était longtemps implémenté et testé
sans produire le moindre chiffre : un composant imposé par le brief qui ne
mesurait rien. Il est désormais câblé dans `eval/run_eval.py` derrière
`--sequential N` :

```bash
python eval/run_eval.py --sequential 5     # protocole sur 5 cas du split test
```

Trois choix de conception dans ce branchement :

- **Opt-in et plafonné.** Une consultation coûte jusqu'à `max_turns + 1`
  exécutions complètes du moteur. Sur un split test de 30 cas, la brancher par
  défaut multiplierait le coût d'une évaluation par cinq sans prévenir. `N`
  borne explicitement la dépense.
- **Moteur seulement.** Les baselines n'ont pas de boucle de questions pilotée
  par l'abstention ; les y soumettre mesurerait le même différentiel statique
  quatre fois plus cher.
- **Le saut est déclaré.** À `--sequential 0` le rapport imprime
  « not run », au lieu d'omettre la section — une section absente se lit comme un
  protocole exécuté et noté zéro.

Les métriques de consultation sont rapportées **à part** des métriques statiques :
atteindre la bonne réponse quand on vous a tout donné n'est pas la même chose que
savoir quoi demander, et fusionner les deux effacerait précisément cette différence.

**Déviation à documenter dans le rapport.**

### 4.13 Le backend LLM est interchangeable, et le rapport dit lequel a tourné

Le brief impose Claude Opus 4.x. Aucun crédit API n'ayant pu être obtenu, cinq
modules (les deux baselines, la confiance verbalisée, la fabrique de vignettes,
l'adaptateur AgentClinic) ont été écrits et déboggués contre un fournisseur
gratuit. `agent/nodes.py` n'a pas changé d'une ligne : la couche LLM avait été
conçue interchangeable dès la Semaine 1.

Rien ne distingue naturellement un rapport produit sur un backend de
développement d'un rapport produit sur le modèle imposé — mêmes colonnes, mêmes
nombres. Trois garde-fous :

- chaque rapport d'évaluation est **estampillé** avec le fournisseur et le modèle ;
- si ce n'est pas Opus, le rapport affiche
  `*** DEVELOPMENT RUN — must not be reported as headline results ***` ;
- `require_mandated_model()` permet à tout script publiable de **refuser** de
  tourner sur un backend de développement.

**Contrainte mesurée — corrigée le 2026-09-27.** Ce paragraphe annonçait « 20 requêtes
par jour et par modèle, soit 4 cas/jour ». Les mesures ne le confirment pas : le facteur
limitant est un **quota journalier de 500 requêtes par modèle**, renvoyé par l'API
elle-même dans le corps du 429
(`GenerateRequestsPerDayPerProjectPerModel-FreeTier`). Les throttlings
intermittents observés en cours de run sont un lissage par minute **à l'intérieur
de ce budget journalier**, et non la contrainte elle-même — une lecture qui a
d'abord été retenue à tort, faute d'avoir vu le plafond du jour.

Le moteur consomme ~5 appels par cas, soit **~100 cas par jour et par modèle**.

| Modèle | Charge réelle | Throttling |
|---|---|---|
| `gemini-3.5-flash-lite` | ~96 appels / 24 min | **0** |
| `gemini-3.5-flash-lite` | ~500-600 appels / 107 min | **5**, absorbés par les retries |
| `gemini-3.6-flash` | 1er cas d'une évaluation | **2 immédiats**, ~60 s demandés chacun |

Conséquence opérationnelle : `flash-lite` est le palier permissif et c'est lui qui doit
porter les runs de volume, même si `3.6-flash` raisonne mieux. Le choix de modèle est ici
une décision de débit autant que de qualité.

### 4.14 Un hard negative trompe par le contexte, jamais par l'incohérence

Première version du prompt : « inclure des éléments superficiellement trompeurs ».
Résultat — le générateur produisait des **signes physiques contradictoires**
(muqueuses humides avec une urée et une créatinine de déshydratation), que
l'auto-critique a rejetés à juste titre. Ce n'était pas un piège subtil, c'était une
vignette incohérente.

La ressemblance trompeuse doit venir du **contexte** — plainte d'entrée,
antécédent, comorbidité, traitement — tandis que l'examen et les valeurs
biologiques restent cohérents avec la vraie cause. Un lecteur pressé se trompe, un
lecteur attentif non.

*Exemple produit après correction :* 68 ans, fatigue et troubles du transit (oriente
vers une carence martiale par saignement digestif) — mais ferritine 285, CRP 48 :
anémie inflammatoire.

## 5. Stratégie de données

| Présentation | Source | État |
|---|---|---|
| Dyspnée | DDXPlus (ouvert, gratuit, sans LLM) | 300 cas |
| Anémie | vignettes synthétiques vétées | 8 vignettes |
| Hyponatrémie | vignettes synthétiques vétées | 6 vignettes |
| **Toutes** | **cas co-curés clinicien** | **1 cas — bloquant** |

**14 vignettes synthétiques**, dont 3 hard negatives, toutes passées par
l'auto-critique. **0 quasi-doublon** à Jaccard 0,75 — à comparer aux 188/300 cas
DDXPlus regroupés à 0,80.

> ⚠️ Une vignette générée *depuis* l'ontologie puis jugée par un moteur qui raisonne
> *avec* la même ontologie est **circulaire**. Ces cas servent à la couverture, au
> volume de calibration et au stress — **jamais** aux métriques headline, que le
> brief réserve aux cas co-curés clinicien. Chaque cas porte
> `provenance="synthetic:..."` pour rendre la séparation mécanique.

### 5.1 Pourquoi DDXPlus est restreint à la dyspnée

Audit des fichiers de release (2026-08-20) : 1 025 602 cas, 49 conditions,
223 evidences, **aucune valeur biologique** (recherche explicite sodium,
hémoglobine, ferritine, MCV, BNP, créatinine, osmolalité → zéro résultat).

- **Dyspnée** : 5 causes sur 6 correspondent à des pathologies DDXPlus.
- **Anémie** : le label `Anemia` existe mais est **plat et indifférencié**. Sans MCV
  ni ferritine, rien ne peut séparer les 6 causes racines de l'ontologie.
- **Hyponatrémie** : **0 %**. Aucune condition électrolytique parmi les 49 — c'est
  structurel, l'hyponatrémie se définit par une valeur de laboratoire.

Émettre des cas dégradés pour les deux autres présentations aurait empoisonné le
set de calibration.

Conséquence assumée : les cas DDXPlus portent `labs=[]`. Ce n'est pas un défaut
masqué mais un régime de **robustesse** (raisonnement purement symptomatique), sur
lequel la porte d'abstention doit logiquement défèrer plus souvent.

---

### 5.2 Case reports publiés — vérité terrain établie par des cliniciens

Le clinicien du projet a validé les 17 correspondances UMLS mais n'a pas été
disponible pour la curation de cas. Les autres corpus échouent chacun sur un point :
DDXPlus n'a **aucune valeur biologique** et ne couvre qu'une présentation sur trois ;
les vignettes synthétiques sont générées *depuis* l'ontologie et ne peuvent donc pas
valider un raisonnement *avec* elle.

Les case reports publiés comblent ce vide sur l'axe qui compte le plus : le
diagnostic est celui qu'ont retenu les cliniciens ayant **réellement traité le
patient**, et il est passé par une relecture par les pairs. Ce n'est pas *le*
clinicien du projet, mais c'est une vérité terrain établie par des cliniciens — et,
contrairement à tout autre corpus disponible ici, les cas portent **de vraies valeurs
biologiques sur les trois présentations**.

**Disponibilité mesurée** (PMC Open Access, case reports) : 127 articles candidats sur
les 16 causes cartographiées, aucune cause sans matière.

**Deux signaux indépendants pour l'étiquette.** La cause gold vient de la **requête** —
un article retrouvé par une requête SIADH *est* un cas de SIADH — puis est confirmée
par une **critique aveugle** qui lit le cas extrait sans connaître l'étiquette.
L'extraction a pour consigne de ne jamais nommer le diagnostic, et un contrôle
automatique vérifie qu'aucun mot distinctif de la cause n'a survécu dans le texte :
une consigne est une instruction, pas une garantie. Un dossier qui énonce sa propre
réponse rendrait la critique *et* l'évaluation vides de sens.

> ⚠️ **Biais de publication — à rapporter avec toute métrique.** Un case report est
> publié *parce qu'il est inhabituel*. Ce corpus sur-représente donc les présentations
> atypiques et sous-représente celles qu'un clinicien rencontre en routine. C'est un
> jeu de test exigeant et un mauvais jeu pondéré par la prévalence ; toute conclusion
> sur l'exactitude doit porter cette réserve.

**Licence** : seul le sous-ensemble Open Access est utilisé, et l'URL de licence de
chaque article est enregistrée dans `provenance`.

## 6. Reproductibilité

- Seeds fixés (`RCA_SEED`), propagés au split et au tirage des cas.
- Identifiants de passages **dérivés du contenu** → l'indexation est idempotente.
- Manifeste de split enregistré dans le rapport d'évaluation, pour qu'un relecteur
  vérifie qu'il n'a pas été choisi après avoir vu les résultats.
- Le modèle lui-même n'est pas déterministe : les seeds rendent *notre*
  échantillonnage reproductible, pas la sortie du LLM. Chaque run est journalisé
  avec sa seed.
- **296 tests**, hors-ligne, sans clé API ni Qdrant, exécutés en 30 s à 2 min selon le cache d'imports (spaCy/Presidio dominent le démarrage).
  Chaque garantie a été **mutation-testée** : le code est délibérément cassé pour
  vérifier que la suite le détecte.

---

## 7. Écarts au cahier des charges

| Exigence | État | Justification / action |
|---|---|---|
| Claude Opus 4.x | **jamais exécuté** | aucun crédit API obtenu. Les 5 modules LLM ont été écrits et validés sur un backend gratuit ; tout rapport produit ainsi est estampillé `DEVELOPMENT RUN` (§4.13) |
| Texte narratif MSD/Merck | ✅ StatPearls + Wikipedia, **déviation validée** | MSD sous copyright, non récupérable automatiquement. StatPearls est relu par des cliniciens et fournit les seuils numériques absents de Wikipedia. Substitution **approuvée par l'encadrant**, usage **recherche / stage non commercial** (voir §7.1) |
| UMLS / SNOMED | ✅ 17/17 CUI résolus | validés par le clinicien, persistés dans `presentations.yaml` |
| Baselines | ✅ écrites et exécutées | `single_prompt` et `retrieval_only`, comparaison à trois validée bout-en-bout |
| Confiance verbalisée | ✅ câblée dans le graphe | mélangée au score dérivé, jamais substituée (§4.10) |
| Fabrique de vignettes | ✅ + auto-critique + hard negatives | 14 vignettes vétées |
| Déidentification PHI | ✅ Presidio + quasi-doublons | repli regex explicite, jamais automatique (§4.6) |
| AgentClinic | 🟨 protocole adopté, jeu de cas inutilisable | **2 scénarios sur 107** dans le périmètre (§4.12) — déviation à documenter |
| Cas co-curés clinicien | ❌ 1 cas démo | **risque principal du projet** — seule source des métriques headline |

---

### 7.1 Licence de la base de connaissances — contrainte à respecter

L'encadrant a **validé** la substitution MSD → StatPearls + Wikipedia, pour un usage
**recherche / stage, non commercial**.

> À annexer au rapport : la trace écrite de cet accord (date, auteur, formulation
> exacte sur l'usage commercial). Le brief demande une déviation *documentée*, pas
> seulement acceptée — un accord oral ne s'annexe pas.

**Ce que cet accord autorise et ce qu'il n'autorise pas :**

| Source | Licence | Commercial | Dérivés |
|---|---|---|---|
| StatPearls (667 passages) | CC BY-NC-ND 4.0 | ❌ interdit | ❌ interdit |
| Wikipedia (978 passages) | CC BY-SA 4.0 | ✅ autorisé | ✅ autorisé |

Les deux sources coexistant dans le même index, **la KB combinée relève de la
licence la plus restrictive** : non commerciale, sans dérivés redistribuables.

**Conséquence si le périmètre change.** Si ce moteur devait un jour être
industrialisé ou distribué avec sa base, StatPearls devrait en être **retiré** et
l'index reconstruit sur les seuls passages Wikipedia (ou sur une licence MSD
acquise). Ce n'est pas une formalité : l'attribution seule ne suffit pas à lever le
« NC ».

**Mesure en vigueur** : `data/kb_sources/` reste hors VCS (`.gitignore`), donc les
passages ne sont ni versionnés ni redistribués — seul le code qui les récupère
l'est.

## 8. Dettes assumées

À traiter avec des données ou avec le clinicien, **jamais par réglage manuel**.

1. `EVIDENCE_SCALE` (2,0) et `ONTOLOGY_WEIGHT` (0,6) sont des **placeholders** à
   fitter sur le set de calibration.
2. Les seuils de `CONTEXTUAL_RULES` sont des assertions cliniques à faire valider.
3. Le conformal n'est calibrable que sur la **dyspnée** tant que les cas d'anémie et
   d'hyponatrémie manquent.
4. Avec une **hypothèse unique**, la règle de marge top-1/top-2 est inapplicable
   (la marge est indéfinie, pas nulle). Décision de politique clinique ouverte :
   « une seule cause ancrable » doit-elle escalader ?
5. La confiance produite par le nœud `calibration` est une **part relative**
   corrigée d'une masse inexpliquée, pas une probabilité calibrée. Le conformal
   fournit la garantie ; la confiance verbalisée y ajoute un signal.
6. `ELICITED_WEIGHT` (0,35) est un **placeholder** : mesurer l'ECE du mélange contre
   celui de chaque signal seul avant de retenir une valeur.
7. Le tier gratuit plafonne à **500 requêtes par jour et par modèle** (§4.13), soit
   ~100 cas pour le moteur à ~5 appels par cas. Une
   évaluation de 64 cas × 3 runners — ~500-600 appels — a tourné en 107 min sur
   `flash-lite` avec 5 throttlings absorbés par les retries. Le même travail sur
   `gemini-3.6-flash` s'est arrêté dès le premier cas. Dimensionner sur le modèle, pas
   sur un quota journalier supposé.

---

## 9. Comment vérifier le système

```bash
pytest tests/                                   # 296 tests, hors-ligne
python scripts/build_ontology.py                # ontologie
python scripts/fetch_kb_statpearls.py           # sources KB
python scripts/build_kb.py --recreate           # index Qdrant
python scripts/resolve_umls.py                  # aperçu des CUI (n'écrit rien)
python scripts/ingest_ddxplus.py --balanced     # cas dyspnée
python scripts/deidentify.py --cases <dir> --check-only
python scripts/run_rca.py data/eval_cases/demo_hyponatremia.json --trace
python scripts/generate_synthetic.py --presentation anaemia   # vignettes vétées
python scripts/check_llm.py                     # vérifie le backend LLM configuré
python eval/run_eval.py --cases data/ddxplus/cases --runners rca,single_prompt,retrieval_only
```
