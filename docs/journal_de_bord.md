# Journal de bord — Moteur RCA agentique pour la médecine interne

**Projet 1 (Healthcare) · DeepShift AI · AI Summer Internship 2026**
Document de suivi détaillé : toutes les démarches, les choix de conception et les explications, étape par étape.

---

## 1. Objet du projet (rappel)

Construire un **moteur de Root-Cause Analysis (RCA) agentique** qui transforme une image clinique
structurée (symptômes, labos, antécédents, comorbidités) en un **différentiel classé de causes
racines**, où chaque hypothèse est reliée à ses **preuves supportantes / contradictoires** avec
**citations** vers une base de connaissances vérifiée, une **confiance calibrée**, et une **porte
d'abstention/escalade**.

**Différenciateur imposé** : transparence + grounding — génération *citation-constrained* sur une KB
vétée, ontologie causale disciplinée, ranking calibré, revue *physician-in-the-loop*.

**Scope** (fixé avec le clinicien) : 3 présentations — **hyponatrémie, anémie, dyspnée inexpliquée**.

---

## 2. Où on en est vs le brief

*Mis à jour le 3 septembre 2026.*

| Étape du brief | Semaine | Statut |
|---|---|---|
| §3 Note SOTA (obligatoire avant code) | S1-2 | ✅ Faite (`docs/sota_note.md`) |
| Step 1 — Périmètre + schéma de raisonnement | S1 | ✅ Faite — 🟨 reste signature clinicien |
| Step 2 — KB vétée + ontologie causale | S2 | ✅ **Faite et exécutée** : 1 645 passages indexés dans Qdrant, recherchabilité prouvée, **17/17 CUI UMLS résolus** |
| Step 3 — Boucle agentique LangGraph | S3 | ✅ **Faite et testée** (LLM mocké) — 🟨 jamais exécutée contre Opus |
| Step 4 — Pondération + calibration + safety gate | S4-6 | ✅ **complet** : scoring, conformal, porte d'abstention, confiance verbalisée |
| Step 5 — Évaluation physician-in-the-loop | S7-8 | ✅ métriques, harness, rubrique, **baselines**, **AgentClinic** — ❌ cas co-curés (bloquant) |

**Position réelle : tous les modules du cahier des charges sont écrits et testés.**
296 tests hors-ligne. Les 5 modules dépendant d'un LLM ont été développés sur un
backend gratuit ; ce qui reste dépend d'un accès Opus (pour des chiffres publiables)
et du clinicien (pour des cas à mesurer).

**Bloqueur principal** : 1 seul cas co-curé. Le brief impose que les métriques
headline n'en sortent que de là — sans eux, aucun chiffre publiable.

---

## 3. Décisions transverses (valables pour tout le projet)

- **Modèle de raisonnement** : Claude Opus 4.x via API, ID exact **`claude-opus-4-8`** (le plus capable,
  1M contexte). Pensée **adaptative** (`thinking={"type":"adaptive"}`) + **effort `high`**. Sortie
  structurée via `output_config.format` (JSON schema) — **pas de prefill** (rejeté sur Opus 4.x).
- **Stack imposée respectée**, à une déviation déclarée près : LangGraph · BGE-M3 + Qdrant ·
  UMLS/SNOMED (**RxNorm retiré** — aucun des 17 concepts curés n'est un médicament ;
  les médicaments sont exploités par classe, cf. `ontology/findings.py`) · conformal prediction
  + confiance verbalisée · AgentClinic + rubrique clinicien.
- **Convention de nommage des présentations** : `hyponatremia`, `anaemia`, `dyspnea` — **strictement
  identiques** entre `schemas.py` (Literal), `presentations.yaml` (clés) et l'ontologie. (Vérifié par
  test automatique.)
- **Offline-safe / import-safe** : les dépendances lourdes ou externes (Anthropic SDK, FlagEmbedding,
  qdrant_client, requests/UTS) sont importées **en lazy**. Conséquence : tous les modules s'importent
  et se testent **sans** clé API, sans Qdrant, sans téléchargement de modèle.
- **Idempotence** : les identifiants (passages, points Qdrant, ontologie) sont **déterministes**
  (dérivés du contenu) → ré-exécuter un build ne duplique rien.
- **Reproductibilité** : seed fixe (`RCA_SEED=42`), environnement épinglé dans `pyproject.toml`.
- **Séparation données** : les données sous licence / PHI (`data/kb_sources`, `eval_cases`,
  `synthetic`, `ddxplus`) sont **hors VCS** (`.gitignore`). Les métriques *headline* ne sortiront que
  des cas co-curés clinicien.
- **Sécurité clinique** : seuils (Na, Hb, osmolalité…) traités comme **paramétrables**, jamais figés ;
  ce sont des repères d'ingénierie de l'ontologie, pas des règles de décision.
- **Jamais de repli silencieux** (principe adopté en cours de route, après plusieurs incidents).
  Quand un composant ne peut pas faire son travail, il le **dit** au lieu de dégrader discrètement :
  la résolution UMLS s'arrête net sur une clé rejetée ; le conformal **refuse** une présentation sur
  laquelle il n'a pas été calibré ; la déidentification **refuse** de tourner sans moteur NER ; la
  règle d'abstention R4 non évaluable est **signalée** au lieu d'être considérée comme passée.
  Motif : un composant qui renvoie « rien à signaler » alors qu'il n'a rien vérifié produit un
  chiffre faux qui n'alerte personne.
- **Mutation testing systématique**. Chaque garantie annoncée est vérifiée en **cassant
  délibérément le code** pour contrôler que la suite le détecte. Une suite verte ne prouve rien si
  elle ne peut pas échouer. Cette pratique a révélé que plusieurs de mes tests étaient vides
  (assertions portant sur un cas qui n'arrive jamais) — ils ont été réécrits.
- **Les seuils s'ajustent sur données, jamais à la main.** Un seuil réglé pour faire passer un test
  jouet est un seuil truqué. Ceux de l'abstention sont fittés par `fit_margin_threshold` sur un set
  de calibration, avec vérification de généralisation sur held-out.

---

## 4. Détail par composant (dans l'ordre de construction)

### 4.1 Fichiers meta du repo
- `pyproject.toml` — dépendances couvrant la stack imposée (langgraph, anthropic, FlagEmbedding,
  qdrant-client, networkx, pydantic, pydantic-settings, pyyaml, presidio-analyzer), config ruff/pytest,
  packages = `src/rca`.
- `README.md` — setup, build/run, repro ; rappelle que les métriques headline viennent uniquement des
  cas cliniciens.
- `.gitignore` — ignore `.env`, données licenciées/PHI, caches modèles, Qdrant storage.
- `.env.example` — variables : `ANTHROPIC_API_KEY`, `QDRANT_URL/API_KEY`, `UMLS_API_KEY`,
  `PHYSIONET_USER`, `RCA_SEED`.

### 4.2 Configuration
- `config/settings.py` — **point de config unique** (pydantic-settings), importé partout via
  `from config.settings import settings`. Contient : modèle/effort/thinking, config Qdrant/BGE-M3,
  **seuils d'abstention** (`abstain_top_margin=0.10`, `abstain_min_evidence=0.15`,
  `conformal_alpha=0.10`, `conformal_max_set_size=4`), seed, chemins. Secrets via alias `.env`.
  *Testé : compile + valeurs correctes.*
- `config/presentations.yaml` — **sérialisation machine du schéma de raisonnement clinicien**
  (source de vérité `docs/scope_reasoning_schema.md`). Structure : pour chaque présentation,
  `key_axes`, `causes[]` avec `links[] = {finding, polarity(supports|contradicts), strength[0..1]}`,
  et `near_miss_pairs`. **Contenu** : hyponatrémie 5 causes / anémie 6 / dyspnée 6 (17 causes, ~100
  liens, 89 findings distincts).
  *Testé : YAML valide, toutes polarités/strengths conformes.*
  **Choix** : les `strength` et seuils sont des valeurs de départ à ajuster avec le clinicien ; les
  `cui` (UMLS/SNOMED) sont `null` jusqu'à l'accès UTS.

### 4.3 Livrables Semaine 1 (docs)
- `docs/sota_note.md` — **note SOTA** : analyse MAI-DxO (5 rôles → nœuds LangGraph, limite = pas de
  chaîne auditable), AMIE (le gain vient du raisonnement → justifie l'entrée déjà structurée),
  MedAgents (77 % des erreurs = ancrage insuffisant → justifie la citation obligatoire), MedAgent-Pro
  (pattern le plus proche), abstention/conformal (Wen et al.), AgentClinic (QA statique surestime),
  DDXPlus (backbone). Inclut la **matrice de traçabilité** (chaque semaine → insight justificatif) et
  le tableau comparatif.
- `docs/scope_reasoning_schema.md` — **livrable Step 1** : périmètre 3 présentations, tableaux
  cause × (augmente/diminue) avec colonne « Validation clinicien », **4 règles d'abstention**, tableau
  de signature. *À rester synchronisé avec `presentations.yaml`.*

**Écarts détectés et corrigés** (après réception de tes deux docs) : `presentations.yaml` était
incomplet (4/5/5 causes) → aligné sur le livrable (5/6/6) en ajoutant *Endocrinienne* (hyponatrémie),
*Insuffisance médullaire* (anémie), *Métabolique* (dyspnée) + preuves discriminantes manquantes.

### 4.4 Schémas de données — `src/rca/schemas.py`
Contrats pydantic v2 partagés (source unique de vérité, pas de dicts baladeurs) :
- `LabValue` (avec `.flag` low/normal/high/unknown), `PatientCase` (`presentation` typée,
  `gold_root_cause` jamais montré à l'agent, helper `.lab()`).
- `Evidence` (`polarity`, `source_passage_id`, `citation`, `weight`, `is_grounded`).
- `Hypothesis` (`supporting`/`contradicting`, `raw_score`, `calibrated_confidence`, `all_grounded`).
- `RankedDifferential` (`hypotheses` triées, `abstained`, `prediction_set` conformal, `reasoning_trace`).
  *Testé : instanciation réelle, flags corrects, cohérence Literal↔YAML.*

### 4.5 Client LLM — `src/rca/llm/client.py`
Wrapper **unique** de l'API Anthropic utilisé par tous les nœuds :
- `complete(system, user)` → texte ; `complete_json(system, user, schema)` → dict validé.
- **Prompt caching** : préfixe système stable marqué `cache_control: ephemeral` (réutilisé entre
  appels de nœuds).
- Thinking adaptatif + effort lus depuis `settings` ; client Anthropic construit en lazy.
  *Testé : fonctions pures (thinking config, blocs système cache), import sans SDK appelé.*

### 4.6 Ontologie causale — `src/rca/ontology/`
- `graph.py` — construit un **DiGraph networkx** depuis `presentations.yaml` : nœuds
  `presentation`/`cause`/`finding`, arêtes `has_cause` et `supports`/`contradicts` (avec `strength`).
  Findings **partagés** entre causes (ex. `mcv_low` relie iron-deficiency en *supports* et B12 en
  *contradicts*) → exprime les near-miss. API : `causes_for`, `edges_for_cause`, `findings_for_cause`.
- `umls.py` — résolution CUI via l'API UTS. **Réécrit en S6** quand l'accès a été obtenu : la
  première version faisait `except Exception: return None`, ce qui aurait fait passer une clé
  invalide pour « aucun concept trouvé » sur les 17 causes, build « réussi » à l'appui. Les modes
  d'échec sont désormais distincts (pas de clé / clé rejetée / réseau / terme absent).
  Deuxième problème découvert : seuls **4 libellés sur 17** étaient des termes de recherche valides
  (les autres sont composés `A / B`, parenthésés, ou en orthographe britannique — UMLS indexe
  `anemia`, pas `anaemia`). D'où la table `QUERY_TERMS`, où une cause composée résout vers
  **plusieurs** CUI parce qu'elle désigne réellement plusieurs concepts.
- `build.py` — build + sérialisation **via `pickle`** (networkx ≥3 a retiré `write_gpickle`), avec
  `load_ontology`.
- `scripts/build_ontology.py` — CLI (`--resolve` pour les CUIs).
  *Testé (run réel) : 109 nœuds / 118 arêtes, roundtrip pickle, requêtes SIADH (5 supports + 4
  contradicts), cause inconnue → vide.*

### 4.7 Base de connaissances — `src/rca/kb/`
- `ingest.py` — `Passage` (id déterministe + citation), chunker par section Markdown, ingestion
  `data/kb_sources/<présentation>/`, **seed de dev** dérivé du schéma (marqué `vetted=False`, exclu de
  l'éval) pour débloquer le retriever avant les textes MSD. *Testé : chunker, seed 17 passages,
  fallback.*
- `embed.py` — **BGE-M3** dense+sparse (modèle lazy ~2 Go), conversion des poids lexicaux → format
  sparse Qdrant. *Testé : import, conversion sparse.*
- `qdrant_store.py` — collection dense (cosinus) + sparse, upsert avec payload citable, **recherche
  hybride RRF** filtrée par présentation, UUID de point déterministe. *Testé : import, id
  déterministe.*
- `retriever.py` — API `retrieve(query, presentation, k)` + `format_context` (balises `[passage_id]`
  pour la citation). *Testé : format_context.*
- `scripts/build_kb.py` — pipeline `ingest → embed → upsert`, idempotent (`--recreate/--no-seed/
  --batch`). *Testé : compile + CLI.*

**Choix clé KB** : recherche **hybride** (sémantique + lexicale) car en médecine les termes exacts
(« ferritine », « BNP ») comptent autant que le sens ; tout passage porte `passage_id` + `citation`
dans le payload → support direct du citation-constrained.

**Contenu réel (S2, puis enrichi en S6)** — parcours du choix de source :
1. MSD/Merck, imposé par le brief, est **sous copyright** : impossible à récupérer automatiquement.
2. DDXPlus a été envisagé, puis écarté : ce sont des **cas structurés**, pas du texte narratif.
3. **Wikipedia** (CC BY-SA) a débloqué la situation : 978 passages couvrant les 17 causes.
4. **StatPearls** (NCBI Bookshelf) a été ajouté ensuite : 667 passages, **relu par des cliniciens**,
   structuré en *Etiology / Pathophysiology / Evaluation / Differential Diagnosis*. Apport décisif :
   les **seuils numériques** (critères de Schwartz-Bartter du SIADH), absents de Wikipedia, et que le
   moteur peut désormais citer.

✅ **Déviation validée par l'encadrant** (septembre 2026) : substitution MSD → StatPearls +
Wikipedia acceptée, pour un usage **recherche / stage, non commercial**.

⚠️ La contrainte qui en découle reste active. StatPearls est **CC BY-NC-ND** — plus restrictif que
Wikipedia (usage commercial et dérivés interdits). Les deux sources coexistant dans le même index,
la KB combinée relève de la **licence la plus restrictive** : garder Wikipedia « au cas où » ne
préserve donc **aucune** option commerciale. Si le moteur devait un jour être industrialisé,
StatPearls devrait être retiré et l'index reconstruit sur Wikipedia seul (ou sur une licence MSD
acquise). Voir `docs/architecture.md` §7.1.

**À faire** : annexer au rapport la trace écrite de l'accord (date, auteur, formulation exacte sur
l'usage commercial). Le brief demande une déviation *documentée*, pas seulement acceptée.

**Sélection des articles curée à la main.** L'auto-sélection par recherche NCBI remontait
« Pediatric Asthma » pour des cas adultes et « Right Heart Failure » pour l'insuffisance cardiaque.
Les 22 identifiants NBK sont donc vérifiés un par un, et le fetcher **contrôle le titre de la page**
récupérée : un identifiant erroné est refusé plutôt qu'indexé.

### 4.8 Boucle agentique — `src/rca/agent/` *(Step 3)*
- `state.py` — `RCAState` en `TypedDict` pur (aucun import LangGraph, donc testable hors-ligne).
  `reasoning_trace` porte un **reducer** `operator.add` : les nœuds y **accumulent** leurs lignes au
  lieu de les écraser → trace complète et auditable.
- `citations.py` — le garde-fou. Supprime toute preuve dont l'identifiant de passage n'a pas été
  récupéré, et **réécrit la citation depuis le passage réel** : le modèle ne peut pas inventer une
  source plausible.
- `nodes.py` — les 7 nœuds, fonctions pures `RCAState → dict`.
- `graph.py` — `StateGraph` compilé, arête conditionnelle de raffinement bornée, checkpointer.

**Décision de conception (corrigée en cours de route)** : la règle d'élagage supprimait les causes
sans preuve *supportante*. Elle jetait donc les causes **réfutées** — or « on a envisagé X et voici
pourquoi on l'écarte » est un livrable de premier ordre. La règle ne supprime plus qu'une cause sans
**aucune** preuve ancrée ; une cause réfutée reste, score 0, en bas de liste.

**Trois bugs de récupération, révélés par un run réel contre l'index** (invisibles avec des mocks,
qui renvoyaient des passages pré-écrits) : la requête d'une cause contenait ses propres findings
*contradictoires*, les identifiants snake_case ne matchaient pas la prose de la KB, et le nom de la
présentation — redondant puisque Qdrant filtre déjà dessus — écrasait les passages spécifiques.
*Mesure : « SIADH / Diagnosis » est passé de **non récupéré** (k=4) au **rang 1**.*

### 4.9 Données patients — `src/rca/data/ddxplus.py` *(Step 4)*
**Audit avant écriture d'une ligne de code** : 1 025 602 cas, 49 conditions, 223 evidences,
**aucune valeur biologique** (recherche explicite sodium / hémoglobine / ferritine / MCV / BNP /
créatinine / osmolalité → zéro résultat). Couverture réelle :
- **dyspnée** : 5 causes sur 6 ✅
- **anémie** : le label `Anemia` existe mais est **plat** — sans MCV ni ferritine, rien ne sépare les
  6 causes racines de l'ontologie
- **hyponatrémie** : **0 %** — aucune condition électrolytique, et c'est structurel

→ L'adaptateur est **restreint à la dyspnée**. Émettre des cas dégradés pour les deux autres
présentations aurait empoisonné le set de calibration. **300 cas** générés, équilibrés 60/cause.

Deux détails qui comptent : les questions multi-valuées sont **regroupées** (DDXPlus émet un token
par valeur cochée ; sans regroupement le prompt répète cinq fois la même question — ~274 tokens/cas
après correction, donc moins cher à chaque appel Opus), et `validate_mapping()` fait **échouer le
script** si un libellé de cause dérive de l'ontologie. Une faute d'un caractère produirait des cas
dont la réponse gold est impossible à proposer — évaluation silencieusement détruite.

### 4.10 Calibration — `src/rca/calibration/` *(Steps 4-5)*
- `scoring.py` — score **borné dans [0,1)**, à partir de deux canaux : les poids de preuves du
  modèle **et** les arêtes d'ontologie dont le finding est présent chez le patient. Le second ne
  nécessite aucun LLM : une hypothèse garde un score défendable même si le modèle ne dit rien.
- `conformal.py` — prédiction conforme split (méthode LAC), **fittée par présentation**.
- `abstain.py` — les 4 règles + `fit_margin_threshold`.

**`ontology/findings.py` — le chaînon manquant.** Les forces d'arêtes curées par le clinicien ne
servaient à rien depuis la S2 : la correspondance mesurée entre les labos des cas et les findings de
l'ontologie était **nulle**. Deux causes : vocabulaires divergents (`serum_osmolality` vs
`plasma_osmolality`), et surtout des **flags aveugles au contexte** — une osmolalité urinaire à
420 mOsm/kg est « normale » sur la plage 50-1200, alors que chez un hyponatrémique elle est
*inappropriément concentrée*, ce qui **est** le critère du SIADH. Les seuils de Schwartz-Bartter
(tirés de StatPearls) font le lien.

**Pourquoi le noisy-OR a été écarté** malgré son statut de choix classique : il sature à 0,997 avec
trois preuves de poids 0,85, ce qui aplatit toutes les hypothèses bien étayées et détruit la
discrimination du classement — la raison d'être d'un différentiel. La somme saturante donne 0,56.
La forme **multiplicative** (`support × (1 − contradiction)`) est délibérée : une contradiction forte
ne peut pas être annulée en empilant du support.

**Échangeabilité** : la garantie de couverture conformal ne vaut que si calibration et test sont
échangeables. Les cas dyspnée DDXPlus (sans aucun labo) ne le sont pas avec des cas d'hyponatrémie.
`threshold()` **refuse** une présentation non calibrée. Couverture vérifiée empiriquement sur
held-out : 0,903 pour 0,900 visé, 0,953 pour 0,950.

**Un bug de sécurité corrigé** : `fit_margin_threshold` pouvait retourner un seuil ne retenant
**qu'un seul cas** et annoncer un risque de **0,000** — lu comme un ajustement parfait, en réalité du
bruit, qui ratait la cible d'un facteur deux sur held-out. Un plancher `min_kept` rend inéligible
tout seuil non mesurable.

### 4.11 Évaluation — `eval/` *(Step 5)*
- `metrics.py` — top-k, DDx recall, **ECE**, **Brier**, courbe risque-couverture, **AURC**, et
  `abstention_quality` (le *lift* : la porte défère-t-elle sur les cas qu'elle aurait ratés ?).
- `run_eval.py` — harness : split, fitting sur la moitié calibration, mesure sur la moitié test.
- `rubric.py` — grille clinicien.

Métriques validées contre des **valeurs prédites analytiquement** : ECE ≈ 0 sur un modèle
parfaitement calibré, 0,450 pour un modèle annonçant 0,95 et juste 50 % du temps, Brier 0 / 2 sur
prédiction parfaite / inversée.

**Un bug trouvé là** : `top_confidence` lisait `max(confidences)` au lieu de la confiance du top-1.
Dès que le classement n'est pas trié par confiance, l'ECE comparait la justesse d'une cause à la
confiance d'une autre.

**Contamination du split — découverte importante.** Les cas DDXPlus étant générés par templates,
**188 des 300** appartiennent à des grappes de quasi-doublons (seuil Jaccard 0,80), certaines paires
étant textuellement identiques. Un split naïf laissait **69 paires à cheval** entre calibration et
test : seuils fittés d'un côté, évalués sur les copies de l'autre, **métriques gonflées sans qu'aucune
erreur ne le signale**. Le split se fait désormais par composantes connexes du graphe de similarité
(donc transitif) → **69 fuites → 0**.
*La taille d'échantillon effective des 300 cas est de **211 groupes**, pas 300 — à citer dans le rapport.*

**Deux métriques qui n'apprennent rien ici, et pourquoi c'est utile de le savoir** : la DDx recall
non bornée vaut 1,000 pour un moteur compétent **comme** pour un moteur faible (quand toutes les
causes candidates sont proposées, la recall est trivialement parfaite) ; et le top-1 seul ne
discrimine pas non plus. Ce sont top-3, ECE, AURC et le lift d'abstention qui séparent. Bonne
illustration de pourquoi le brief exige **plusieurs** métriques.

### 4.12 Déidentification — `src/rca/data/deidentify.py`
PHI via Presidio (NER), **plus** détection de quasi-doublons par k-grammes et similarité de Jaccard.

**Le repli regex est explicite, jamais automatique.** Les regex attrapent les identifiants
*structurés* (dates, téléphones, emails, numéros de dossier) et **ne peuvent pas attraper les noms**,
qui sont le PHI le plus courant. Un repli silencieux rendrait un texte qui *paraît* nettoyé et ne
l'est pas — pire que refuser de le nettoyer. La limite est testée explicitement.

Labos, démographie et étiquette gold sont préservés : les caviarder laisserait un cas sur lequel le
moteur ne peut plus raisonner.

### 4.13 Rubrique clinicien — `eval/rubric.py`
Six critères notés 1-5, **avec ancres** (les descriptions qui font que le « 4 » de deux relecteurs
veut dire la même chose ; sans elles une rubrique ne collecte que des impressions), plus un verdict
d'abstention et un accord inter-juges.

**L'abstention n'est pas notée sur une échelle.** La porte a déféré ou s'est engagée, et c'était juste
ou faux → quatre verdicts, dont un seul est une **défaillance de sécurité** (`overconfident_commit`).
L'écraser en un score moyen noierait la seule cellule qui compte parmi trois bénignes.
Le clinicien juge **contre les preuves que le moteur avait**, pas contre le gold : un moteur qui
devine juste n'est pas un moteur qui a raisonné.

**Le formulaire ne montre jamais le diagnostic réel** — le biais rétrospectif est le principal moyen
par lequel une rubrique cesse de mesurer ce qu'elle prétend.

**Kappa de Cohen pondéré quadratiquement** : deux relecteurs divergeant de 4 vs 5 ne commettent pas
la même erreur que 1 vs 5, et un kappa non pondéré les traite identiquement. Avec un seul relecteur,
`agreement()` ne renvoie **rien** plutôt qu'un chiffre : une rubrique notée par une personne n'a pas
de fiabilité mesurable.

### 4.14 Couche LLM interchangeable — `src/rca/llm/providers.py`
Aucun crédit Anthropic n'ayant pu être obtenu (ni par l'entreprise, ni autrement),
les 5 modules restants ont été écrits contre un **fournisseur gratuit**. Le point
qui compte : **`agent/nodes.py` n'a pas changé d'une ligne** — la couche LLM avait
été conçue interchangeable en S1, et c'est ici que ça paie.

Trois backends : `anthropic` (imposé), `google` (gratuit, développement), `ollama`
(local). La sortie structurée est ce qui diffère réellement — Gemini n'accepte
qu'un **sous-ensemble OpenAPI** de JSON Schema et rejette `additionalProperties`
avec un 400 qui ne nomme pas la clé fautive, d'où une traduction dédiée.

**Garde-fou d'intégrité.** Rien ne distingue naturellement un rapport produit sur
Gemini d'un rapport produit sur Opus : mêmes colonnes, mêmes nombres. Chaque
rapport est donc **estampillé**, affiche `*** DEVELOPMENT RUN ***` si ce n'est pas
le modèle imposé, et `require_mandated_model()` permet à tout script publiable de
refuser de tourner sur un backend de développement.

**Trois incidents rencontrés, tous instructifs** :
1. `genai.Client(...).models.generate_content(...)` en une expression — la référence
   au client est perdue dès la fin de la recherche d'attribut, le ramasse-miettes
   ferme son transport **pendant** la requête. J'avais reproduit le même motif dans
   mon propre script de diagnostic.
2. Le modèle par défaut n'existait plus (404). D'où `--list-models` plutôt qu'une
   valeur devinée — et un modèle **épinglé**, pas l'alias `latest`, qui changerait
   sous les pieds et casserait la reproductibilité.
3. **Quota : 500 requêtes par jour et par modèle** — chiffre renvoyé par l'API,
   pas une déduction. Noté « 20/jour » pendant des semaines, puis corrigé à tort
   en « limite par minute » sur la foi d'un 429 partiel ; le plafond journalier
   n'est apparu qu'en l'épuisant. Le moteur consomme ~5 appels par cas, soit
   ~100 cas/jour.
   Noté ici « 20 requêtes/jour » pendant des semaines ; la mesure du 27/09 dit
   autre chose : ~500-600 appels en 107 min sur `flash-lite` avec 5 throttlings
   absorbés, contre un arrêt dès le premier cas sur `gemini-3.6-flash`. Le
   dimensionnement dépend du modèle choisi. Une coupure DNS a par ailleurs révélé que ma
   politique de réessai ne couvrait que les **statuts HTTP** : une panne réseau ne
   porte aucun statut, et 39 « échecs » ont été enregistrés pour un incident d'un
   instant.

### 4.15 Baselines — `src/rca/baselines/`
`single_prompt` (aucun ancrage) et `retrieval_only` (RAG sans agent). Sans elles,
impossible de démontrer que l'architecture agentique apporte quoi que ce soit.

**Ce qui rend la comparaison honnête** : les baselines reçoivent la **même liste
fermée de causes**. Libres d'inventer leurs libellés, elles produiraient du texte
qui ne correspond presque jamais à une étiquette gold — leur top-1 mesurerait le
*formatage*, pas le diagnostic. Même raisonnement pour la masse réservée : une
baseline rendant une cause à 1,0 paraîtrait parfaitement calibrée par construction.

`retrieval_only` conserve délibérément ses citations **non vérifiées** et les
marque `UNVERIFIED` — c'est précisément la différence testée, et compter ce que le
garde-fou aurait attrapé est informatif en soi.

*Comparaison à trois validée bout-en-bout, 0 échec.* Les chiffres ne veulent
toutefois rien dire à n=4 : le rapport affiche désormais aussi
`*** UNDERPOWERED — differences not interpretable below ~30 ***`. Des métriques à
trois décimales sur 4 cas **paraissent précises** et ne le sont pas.

### 4.16 Confiance verbalisée — `src/rca/calibration/verbalized.py`
Le score dérivé dit combien de preuves ont été trouvées, pas à quel point le
raisonneur y croit. Les deux divergent là où ça compte : des preuves abondantes
mais **non discriminantes** produisent un score élevé qui ne le mérite pas.

La confiance verbalisée des LLM étant notoirement sur-estimée, elle est **mélangée**
(poids 0,35, sous 0,5 délibérément : le score dérivé est traçable, l'élicité non),
chaque cause est notée **indépendamment**, et le modèle doit dire **ce qui le ferait
changer d'avis** — remonté dans la trace pour le clinicien.

**Un garde-fou que les tests ont forcé à écrire** : l'hypothèse *réfutée* remontait
à 0,035 parce que le modèle s'y disait confiant à 10 %. Incohérent avec
`scoring.py`, où la contradiction est multiplicative précisément pour ne pas
pouvoir être annulée. Règle ajoutée : **sans preuve supportante ancrée, aucun
mélange**.

**Le piège que j'ai failli manquer** : après câblage, les 226 tests passaient — et
c'était trompeur. Le mock ne reconnaissait pas le nouveau prompt, `elicit()`
recevait une liste vide, et **le chemin était traversé sans rien tester**. Une suite
verte et vide est le mode de défaillance le plus dangereux qui soit.

### 4.17 Fabrique de vignettes — `src/rca/data/synthetic.py`
Génération seedée sur l'ontologie, **auto-critique**, et **hard negatives** tirés des
`near_miss_pairs`. **14 vignettes vétées** : 8 anémie, 6 hyponatrémie, dont 3 hard
negatives. **0 quasi-doublon** à Jaccard 0,75 — contre 188/300 pour DDXPlus à 0,80.

Le critique **ne voit jamais l'étiquette cible** : il lit la vignette et nomme la
cause qu'il y voit. S'il en nomme une autre, la vignette est rejetée — une
étiquette fausse dans un set de calibration est pire qu'un cas manquant.

**La porte rejette réellement** : 2 vignettes sur 7 au premier run d'hyponatrémie,
et le critique avait raison contre **mon prompt**. « Inclure des éléments trompeurs »
poussait le générateur à écrire des signes physiques contradictoires — pas un piège
subtil, une vignette incohérente. Après correction (la ressemblance vient du
*contexte*, l'examen et les labos restent cohérents), **8/8 acceptées** pour l'anémie.

*Exemple :* 68 ans, fatigue et troubles du transit → oriente vers une carence
martiale ; mais ferritine 285 et CRP 48 → anémie inflammatoire.

> ⚠️ Une vignette générée *depuis* l'ontologie et jugée par un moteur qui raisonne
> *avec* la même ontologie est **circulaire**. Ces cas servent à la couverture, au
> volume et au stress — jamais aux métriques headline.

### 4.18 AgentClinic — `eval/agentclinic_adapter.py`
**Audit d'abord, comme pour DDXPlus** : sur les 107 scénarios MedQA, **2 tombent dans
le périmètre** (un asthme, une pneumonie). Un troisième match apparent,
« Intraventricular Hemorrhage », est une hémorragie cérébrale néonatale et non une
cause d'anémie par spoliation — un motif trop large aurait admis des scénarios
insolubles et fait chuter toutes les métriques pour une raison sans rapport avec le
moteur.

Le jeu de cas est donc inutilisable. Ce qui est adopté, c'est le **protocole** : une
consultation OSCE où le médecin doit *demander* l'information. Le moteur y est
particulièrement adapté sans rien réimplémenter — la porte d'abstention dit « je ne
peux pas trancher », et la confiance verbalisée fournit déjà **la question
suivante**.

Le mode séquentiel mesure ce que le statique ne peut pas : nombre de questions,
convergence, et si le moteur a **cessé** de demander quand il en savait assez.
`converged=False` est enregistré tel quel — une consultation qui n'aboutit pas est
un échec même si le classement final est juste.

---
### 4.19 Case reports publiés — `src/rca/data/case_reports.py`
Le clinicien étant indisponible pour la curation, les case reports publiés en accès
ouvert fournissent une vérité terrain **établie par les cliniciens qui ont traité les
patients**, relue par les pairs, et — seul corpus dans ce cas — avec de **vraies valeurs
biologiques sur les trois présentations**. 127 articles candidats sur 16 causes.

Trois requêtes étaient d'abord **trop restrictives** : j'exigeais « dyspnea » dans le
titre, or un case report de pneumonie n'a aucune raison de nommer le symptôme.
C'est la **cause** que la requête doit définir, pas la présentation.

**Deux signaux indépendants** valident chaque étiquette : la requête (un article
retrouvé par « SIADH » *est* un cas de SIADH) et une **critique aveugle** du cas extrait.
S'y ajoute un contrôle automatique de fuite : l'extraction a pour consigne de ne jamais
nommer le diagnostic, mais une consigne n'est pas une garantie — un dossier qui énonce
sa propre réponse rendrait critique et évaluation vides de sens.

⚠️ **Biais de publication** : un case report est publié *parce qu'il est inhabituel*. Le
corpus sur-représente l'atypique. À rapporter avec toute métrique.

---

## 5. Stratégie de données (décidée en S4)

DDXPlus ne couvrant qu'une présentation sur trois, chaque présentation a sa propre source :

| Présentation | Source | État |
|---|---|---|
| Dyspnée | DDXPlus (ouvert, gratuit, sans LLM) | ✅ 300 cas |
| Anémie | vignettes synthétiques + cas co-curés | ⬜ nécessite le LLM |
| Hyponatrémie | vignettes synthétiques + cas co-curés | ⬜ nécessite le LLM |

**Contrainte budgétaire assumée.** Aucun accès API n'a pu être obtenu (ni par l'entreprise, ni
autrement). D'où l'ordre de construction retenu : **écrire d'abord tout ce qui ne demande aucun LLM**,
le tester avec des mocks, et ne dépenser qu'à la fin, en une salve concentrée, sur un pipeline
complet. Chaque itération de débogage sur une chaîne inachevée brûlerait des crédits pour rien.
C'est ce qui explique que les Semaines 5, 6 et 7 aient été construites **en avance** sur la 4.

---

## 6. Ce qui reste à faire

**Nécessite un accès Opus** (5 modules) :
1. `baselines/single_prompt.py` et `baselines/retrieval_only.py` — sans elles, impossible de
   démontrer que l'architecture agentique apporte quoi que ce soit.
2. `calibration/verbalized.py` — confiance verbalisée.
3. `scripts/generate_synthetic.py` — vignettes + auto-critique + hard negatives, qui comblera
   l'absence de cas anémie et hyponatrémie.
4. `eval/agentclinic_adapter.py` — imposé par le brief.
5. Les **runs finaux** sur les cas co-curés.

**Nécessite le clinicien** :
- **30 à 50 cas co-curés** — risque principal du projet, seule source des métriques headline.
- Validation des seuils de `CONTEXTUAL_RULES` (assertions cliniques).
- Décision ouverte : « une seule cause ancrable » doit-elle déclencher une escalade ?

**Nécessite le mentor** :
- ✅ Accord obtenu sur la déviation KB, usage non commercial confirmé.
  Reste à **annexer la trace écrite** au rapport.

**Puis** : le rapport 6-10 pages et la démo de transparence.

---

## 7. Dépendances externes

| Dépendance | Pour quoi | Statut |
|---|---|---|
| **Accès UMLS (UTS)** | CUIs dans l'ontologie | ✅ **obtenu** — 17/17 causes résolues et validées |
| Qdrant (Docker) | index vectoriel | ✅ opérationnel, 1 645 passages |
| BGE-M3 (~2 Go) | embeddings | ✅ téléchargé et utilisé |
| Clé Anthropic | appels LLM réels | ❌ **non résolu** — bloque 5 modules |
| Cas co-curés clinicien | métriques headline | ❌ 1 cas démo seulement |
| Accès MIMIC-IV (PhysioNet + CITI) | labos réels | 🟨 CITI en cours — *optionnel* : MIMIC ne contient pas d'étiquette de cause racine, son exploitation exigerait une revue de dossier |
| Textes MSD/Merck | KB vétée | ✅ remplacé par StatPearls + Wikipedia, **déviation validée** (non commercial) |
| presidio-analyzer + spaCy | déidentification PHI (NER) | 🟨 non installé — le code est prêt et refuse de tourner sans |

---

## 8. Comment tester ce qui existe

```bash
pip install -e ".[dev]"
pytest tests/                                   # 296 tests, 30 s-2 min, sans clé API ni Qdrant

# Reconstruction complète (Docker + téléchargement du modèle)
docker run -p 6333:6333 -v qdrant_data:/qdrant/storage qdrant/qdrant
python scripts/build_ontology.py                # ontologie
python scripts/fetch_kb_statpearls.py           # 22 articles StatPearls
python scripts/build_kb.py --recreate           # ingest -> BGE-M3 -> Qdrant
python scripts/resolve_umls.py                  # aperçu des CUI (n'écrit rien)
python scripts/ingest_ddxplus.py --balanced     # 300 cas dyspnée
python scripts/deidentify.py --cases data/ddxplus/cases --check-only --allow-regex
python eval/run_eval.py --cases data/ddxplus/cases --runners rca
```

---

## 9. Bilan à date

**Ce qui fonctionne** : le moteur complet (ontologie, KB indexée, boucle agentique, calibration,
abstention, métriques, harness, rubrique), **296 tests** hors-ligne mutation-testés, **17/17 CUI**
UMLS, **300 cas** réels, **1 645 passages** indexés.

**Ce qui ne l'est pas** : le pipeline n'a **jamais rencontré Opus**. Prompts, sorties structurées et
discipline de citation du vrai modèle sont validés contre des mocks uniquement. C'est le principal
risque technique restant.

**Ce que j'en retiens, méthodologiquement.** Les bugs les plus graves de ce projet n'ont pas été
trouvés par relecture mais par **exécution réelle**, et aucun ne levait d'erreur :

- un seuil d'abstention fitté sur **un seul cas**, annonçant un risque de 0,000 ;
- une ECE calculée sur la confiance d'une **autre** cause que celle évaluée ;
- **69 paires de quasi-doublons** à cheval entre calibration et test ;
- le passage diagnostique clé du SIADH **jamais récupéré** ;
- une cause normalisée vers un **signe** (« Pancytopénie ») au lieu d'une cause ;
- les forces d'arêtes de l'ontologie **inutilisées** faute de chaînon avec les données.

Chacun aurait produit un chiffre faux dans le rapport final sans jamais alerter. D'où les deux
principes adoptés en cours de route et appliqués partout : **jamais de repli silencieux**, et
**mutation testing systématique** — une suite verte ne prouve rien si elle ne peut pas échouer.
