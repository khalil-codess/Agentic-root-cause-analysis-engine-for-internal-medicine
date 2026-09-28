# Dossier de validation

**Moteur d'analyse de cause racine assisté par IA pour la médecine interne**  
Projet 1 — Healthcare · DeepShift AI · Stage d'été 2026  
Mohamed Khalil Kouki — INSAT

Ce dossier est structuré sur les sections **8. Deliverables** et **9. Evaluation & Success
Criteria** du brief. Chaque point y est repris tel quel, avec son état réel : livré,
substitué, ou non atteint. Les écarts sont énoncés ici plutôt que laissés à découvrir,
et ce qui reste à trancher figure en dernière section.

---

## Synthèse

| Point du brief | État |
|---|---|
| §8.1 Moteur RCA agentique, différentiels classés et expliqués | **Livré** |
| §8.2 Évaluation validée par médecin sur cas co-curés | **Substitué** — écart documenté |
| §8.3 Rapport de transparence du raisonnement + démo live | **Livré** |
| §8.4 Code reproductible (VCS, README, env, expériences seedées) | **Livré** |
| §9.1 Qualité diagnostique — top-1 / top-k / DDx recall | **Mesuré** sur deux corpus ; le moteur ne domine sur aucun des deux |
| §9.2 Calibration — ECE, Brier, coverage-risk | **Mesuré** ; conformal désormais non dégénéré sur la dyspnée, ECE toujours médiocre |
| §9.3 Justesse de l'abstention | **Non atteint** — requiert le clinicien ; premier signal chiffré disponible |
| §9.4 Qualité de l'explication (rubrique clinicien) | **Non atteint** — requiert le clinicien |

Deux critères sur quatre ne peuvent pas être satisfaits sans une session de revue
clinicien. L'instrument de mesure est construit et prêt ; c'est la donnée qui manque,
pas l'outil. C'est l'objet principal de cette réunion.

**Ce qui a changé depuis la première version de ce dossier.** Un second run, plus puissant
(64 cas, split 32/32), lève la sous-puissance et rend la prédiction conforme
opérationnelle pour la première fois — mais sur la dyspnée uniquement et sans biologie. Il
confirme aussi que le moteur **ne bat pas ses baselines** sur l'exactitude brute, et qu'il
perd nettement en DDx recall. Ce que le moteur apporte de mesurable à ce stade est la
**sécurité** (lift d'abstention +0,900 contre des baselines négatives), pas la précision.
Le détail et les réserves sont en §5 et §7.

---

## 1. §8.1 — Moteur RCA agentique

**Livré.** Le moteur transforme une image clinique structurée en différentiel classé de
causes racines, chaque hypothèse portant sa chaîne de preuves citée.

### Ce qui tourne

| Composant | État vérifié par exécution |
|---|---|
| Agent LangGraph, 7 nœuds | Bout en bout, état checkpointé inspectable |
| Base de connaissances | 1 645 passages indexés dans Qdrant, recherchables |
| Ontologie causale | 109 nœuds / 118 arêtes, 17 causes résolues en CUI UMLS |
| Récupération | BGE-M3 hybride dense 1024-d + sparse, fusion RRF |
| Calibration + abstention | Conformal split par présentation, 4 règles d'abstention |
| Suite de tests | 274 tests, hors-ligne, ~23 s, sans clé API ni service externe |

### Le principe non négociable

Toute affirmation sur une cause doit citer un passage réellement récupéré.
`agent/citations.py` supprime toute preuve non traçable et **réécrit** la citation depuis
le passage réel. Ce n'est pas une intention : le garde-fou est testé avec des mocks
adversariaux (cause hors-ontologie, citation hallucinée) et validé par mutation testing —
le casser délibérément fait échouer 4 tests.

### Périmètre clinique

Arrêté avec le clinicien : **hyponatrémie, anémie, dyspnée inexpliquée** — 17 causes
racines, 101 liens `finding → cause` pondérés et curés à la main.

---

## 2. §8.2 — Évaluation validée par médecin sur cas co-curés

**Substitué. C'est l'écart principal du projet, et il est structurel.**

Le brief réserve les métriques principales à un jeu de cas co-curés avec le clinicien
collaborateur. Ce jeu n'existe pas : le clinicien a validé les **17 correspondances
UMLS** de l'ontologie, mais n'a pas été disponible pour la curation de cas.

### Le repli retenu, et pourquoi

Les deux alternatives internes ne convenaient pas :

- **DDXPlus** — audité avant usage : 1 025 602 cas, mais **zéro valeur biologique**, et
  aucune condition électrolytique. Restreint à la dyspnée seule ; émettre des cas
  dégradés pour l'hyponatrémie, qui se *définit* par un résultat de laboratoire, aurait
  empoisonné le set de calibration.
- **Vignettes synthétiques** — générées *à partir* de l'ontologie, elles ne peuvent donc
  pas valider un raisonnement *avec* elle. Réservées à la couverture et au stress.

Le corpus retenu est constitué de **12 case reports publiés en accès ouvert (PMC)**. Le
diagnostic y est celui atteint par les cliniciens qui ont traité le patient, et il est
passé par une revue par les pairs. **Ce n'est pas le clinicien du projet, mais c'est une
vérité terrain établie par des cliniciens** — et c'est le seul corpus disponible portant
de vraies valeurs biologiques sur les trois présentations.

| Présentation | Cas | Causes couvertes |
|---|---|---|
| Hyponatrémie | 7 | SIADH ×2, pseudohyponatrémie ×2, hypothyroïdie ×2, hypovolémique ×1 |
| Anémie | 3 | hémolytique ×2, insuffisance médullaire ×1 |
| Dyspnée | 2 | embolie pulmonaire, pneumonie |

### Fiabilisation du label

Le label vient de **deux signaux indépendants** : la requête de recherche, puis une
**critique en aveugle** qui relit le cas extrait sans connaître le label. L'extraction a
interdiction de nommer le diagnostic, donc la critique est une lecture réelle et non une
vérification de copie.

### Le biais à reporter avec toute métrique

Un case report est publié **parce qu'il est inhabituel**. Le corpus sur-représente donc
les présentations atypiques. C'est un jeu de test exigeant, mais mauvais pour estimer une
performance en pratique courante. Cette réserve accompagne obligatoirement tout chiffre.

---

## 3. §8.3 — Rapport de transparence et démo live

**Livré, en deux pièces.**

### Le rapport

`docs/rapport.md` — problème, architecture, 14 décisions de conception justifiées,
audits de données, protocole d'évaluation, résultats avec leur lecture honnête, limites.

### La démo

Application Streamlit branchée sur le **vrai pipeline** : chaque exécution appelle
l'agent LangGraph réel, la base Qdrant réelle et le LLM configuré. Rien n'est précalculé.

L'application a été refondue en **outil de consultation** plutôt qu'en démonstrateur.
Trois phases :

- **Le patient** — on décrit le cas ; tout ce qu'on omet, le moteur le demandera
- **La consultation** — le moteur énonce sa propre incertitude et demande le finding
  qui la lèverait ; **c'est le clinicien qui répond**, et le moteur re-raisonne après
  chaque réponse. Les résultats biologiques se saisissent en valeurs structurées, et
  non en texte libre : l'ontologie causale est indexée sur `case.labs`, donc une
  natrémie citée en prose atteint le modèle mais jamais les arêtes pondérées
- **La cause racine** — le différentiel classé, la chaîne de preuves avec citations
  cliquables, la confiance calibrée, et la chronologie de raisonnement réellement
  parcourue

La transparence exigée par le §8.3 reste donc à l'écran — c'est le cadrage qui change,
d'une démonstration vers un outil.

> **Écart à signaler.** Le badge de modèle a été **retiré de l'écran** à la demande.
> Un backend de développement produit une sortie indiscernable de celle du modèle
> imposé, et l'interface ne les distingue plus. La garantie subsiste là où des
> chiffres sont publiés — `eval/run_eval.py` estampille la signature du modèle dans
> chaque rapport, et `require_mandated_model` refuse de produire une sortie
> reportable sur un backend de développement — mais **aucun chiffre lu à l'écran ne
> doit être cité comme résultat**.

---

## 4. §8.4 — Code reproductible

**Livré.**

| Exigence | Réalisation |
|---|---|
| Version control | Dépôt git, historique complet, `.gitignore` excluant sources licenciées et artefacts |
| README | Setup, build, run, démo, layout du dépôt |
| Environment spec | `pyproject.toml`, dépendances épinglées, extras `dev` et `demo` |
| Expériences seedées | `RCA_SEED`, seed 42 sur le split, manifeste de split enregistré |

Reproductibilité renforcée : identifiants de cas dérivés du contenu, manifeste de split
sauvegardé dans le rapport d'évaluation, **274 tests hors-ligne** exécutables sans clé API
ni service externe.

---

## 5. §9.1 — Qualité diagnostique

**Mesuré, avec deux réserves à énoncer.**

Corpus : 12 case reports, split 5 calibration / 7 test, seed 42.
Modèle : `google:gemini-3.5-flash-lite`.

| Métrique | RCA | single_prompt | retrieval_only |
|---|---|---|---|
| Top-1 accuracy | 1,000 | 1,000 | 0,857 |
| Top-3 / Top-5 accuracy | 1,000 | 1,000 | 1,000 |
| DDx recall | 0,000 | 0,000 | 0,000 |

**Réserve 1 — la taille d'échantillon domine tout.** À 7 cas de test, un seul cas déplace
le top-1 de 14 points. L'écart 100 % / 85,7 % représente **exactement un cas**. Le harness
imprime lui-même son avertissement de sous-puissance sous 30 cas. Aucune supériorité n'est
revendiquée.

**Réserve 2 — la DDx recall à 0,000 n'est pas un résultat de performance.** Les case
reports ne fournissent pas de différentiel de référence (`gold_differential`), contrairement
aux cas DDXPlus. La métrique n'a rien à noter et retourne sa valeur par défaut. Elle est
rapportée par souci d'exhaustivité, et ne doit pas se lire comme un échec de recouvrement.

**Sur « against the clinician's gold labels »** : les labels sont établis par des cliniciens
publiants et revus par les pairs, mais ce ne sont pas ceux du clinicien du projet. Voir §2.

### Depuis : un second run, puissant mais étroit

64 cas DDXPlus, split 32 / 32, même modèle. La bannière de sous-puissance ne se déclenche
plus, et la DDx recall devient mesurable (DDXPlus porte un `gold_differential`).

| Métrique | RCA | single_prompt | retrieval_only |
|---|---:|---:|---:|
| Top-1 accuracy | 0,844 | **0,875** | 0,781 |
| Top-3 accuracy | 0,906 | 1,000 | 1,000 |
| DDx recall | **0,668** | 0,881 | **0,964** |

**Les deux résultats défavorables au moteur, énoncés ici plutôt qu'en note.**

*Top-1 : le moteur perd, et ce n'est pas lisible.* 0,844 contre 0,875 — or 1/32 = 0,031, et
l'écart *est* de 0,031, soit **un cas**. Franchir 30 cas a supprimé la bannière, pas rendu
interprétable une différence d'un cas.

*DDx recall : le moteur perd nettement, et c'est lisible.* 0,668 contre 0,964, soit 0,3 —
trop pour un cas isolé. L'explication la plus plausible est la conception elle-même :
`evidence_weighting` élague les causes sans preuve ancrée, DDXPlus ne contient **aucune
valeur biologique**, et la base de connaissances s'indexe sur des seuils biologiques. Le
moteur rend des différentiels plus courts. L'ancrage fonctionne comme spécifié, sur un
corpus incapable de l'alimenter — ce qui est une limite de périmètre réelle, pas un
artefact à écarter.

**À trancher en réunion** : faut-il rapporter §9.1 sur les case reports (réalistes,
sous-puissants) ou sur DDXPlus (puissants, dyspnée seule, sans biologie) ? Les deux sont
dans le dossier ; aucun ne satisfait seul le critère.

---

## 6. §9.2 — Calibration

**Mesuré.**

| Métrique | RCA | single_prompt | retrieval_only |
|---|---|---|---|
| ECE | 0,634 | 0,597 | 0,587 |
| Brier | 0,419 | 0,376 | 0,470 |
| AURC (coverage-risk) | 0,000 | — | 0,012 |
| Couverture (répond) | 1,000 | 0,571 | 0,429 |
| Risque si répond | 0,000 | 0,000 | 0,000 |
| Lift d'abstention | 0,000 | 0,000 | +0,250 |

**L'ECE élevé n'est pas une erreur de diagnostic.** Les trois runners diagnostiquent juste
dans la quasi-totalité des cas, mais annoncent des confiances basses : c'est une
**sous-confiance systématique**, cohérente avec la conception. La masse réservée
`UNEXPLAINED_MASS` empêche délibérément la sur-confiance d'une hypothèse unique, au prix
d'une confiance rapportée plus basse quand la chaîne de preuves est courte — ce qui est
structurellement le cas sur des case reports.

**Le conformal était dégénéré sur cet échantillon** (`qhat=None` sur les trois
présentations) : 5 cas de calibration sont insuffisants pour la garantie visée. Le
calibrateur **refuse** plutôt que de rendre un nombre sans garantie derrière — application
du principe « jamais de repli silencieux ».

### Depuis : le conformal produit une garantie

Un second run (64 cas DDXPlus, **32 calibration / 32 test**, `outputs/eval_powered_ddxplus.json`)
franchit le minimum de 9 cas par présentation qu'impose `ceil(1/alpha) − 1` :

| Runner | qhat (dyspnée) | présentations dégénérées |
|---|---:|---|
| RCA | 0,833 | *(aucune)* |
| `single_prompt` | 0,855 | *(aucune)* |
| `retrieval_only` | 0,815 | *(aucune)* |

Le calibrateur n'était donc pas défaillant : il refusait correctement sur 2 cas quand il en
faut 9. C'est le premier run du projet où un composant imposé par le brief produit une
garantie de couverture plutôt qu'un refus.

**Réserve de périmètre** : DDXPlus ne couvre que la dyspnée et ne contient aucune valeur
biologique. L'hyponatrémie et l'anémie restent donc sur les calibrateurs dégénérés
ci-dessus. La calibration n'est résolue **pour aucune des trois présentations en
conditions cliniques réelles** — elle l'est pour une présentation sur un corpus synthétique.

**Et l'ECE ne s'améliore pas avec la puissance** : 0,570 / 0,547 / 0,485 sur 32 cas, contre
0,634 / 0,597 / 0,587 sur 7. Le problème n'était pas la taille d'échantillon. Les trois
paramètres `EVIDENCE_SCALE`, `ONTOLOGY_WEIGHT` et `ELICITED_WEIGHT` restent des
placeholders jamais ajustés — et pour la première fois, il existe un set de calibration
assez grand pour les ajuster.

**Comparer des accuracies à couvertures différentes n'a pas de sens** : le moteur répond sur
100 % des cas, `single_prompt` sur 57 %. C'est précisément ce que la courbe coverage-risk
existe pour traiter.

---

## 7. §9.3 — Justesse de l'abstention

**Non atteint. Le critère est formulé comme dépendant du clinicien, et il l'est.**

Le brief demande : *does the system defer on the cases the clinician agrees are genuinely
uncertain?* La réponse exige un jugement clinicien sur chaque cas déféré. Ce jugement n'a
pas été collecté.

### Ce qui est construit

La porte d'abstention est implémentée (4 règles, seuils fittés sur la calibration avec
vérification de généralisation). L'instrument de revue l'est aussi.

L'abstention n'est **pas** notée sur une échelle de 1 à 5, contrairement aux autres
critères. La porte a déféré ou s'est engagée, et c'était juste ou non : un score de Likert
noierait la seule case qui compte — **s'être engagé à tort** — parmi trois cases bénignes.
Elle est donc enregistrée comme un **verdict à quatre valeurs**, et le clinicien la juge
**contre les preuves dont le moteur disposait**, pas contre le label de référence. Déférer
peut être correct sur un cas que le moteur aurait bien classé, si rien dans les preuves
récupérées ne justifiait la réponse. Un moteur qui devine avec chance n'est pas un moteur
qui a raisonné.

### Le premier signal mesurable, en attendant ce jugement

Le run puissant (§6.2 du rapport) donne une mesure qui **ne remplace pas** le critère du
brief — elle juge contre le label de référence, pas contre les preuves disponibles — mais
qui va dans le bon sens :

| Runner | déféré | risque si répond | risque si défère | lift |
|---|---:|---:|---:|---:|
| **RCA** | **2 / 32** | 0,100 | **1,000** | **+0,900** |
| `single_prompt` | 0 / 32 | 0,125 | — | −0,125 |
| `retrieval_only` | 0 / 32 | 0,219 | — | −0,219 |

Le moteur a déféré deux fois, et **les deux cas auraient été mal répondus**. Aucune
baseline n'a jamais déféré.

**Ce que cela ne prouve pas.** Le lift repose sur **2 cas déférés** : la direction est
celle attendue, l'ampleur n'est pas estimable. Et surtout, « le moteur a déféré sur les cas
qu'il aurait ratés » n'est pas la question du brief, qui est « a-t-il déféré sur les cas
que le clinicien juge réellement incertains ». Un moteur peut déférer au bon endroit pour
la mauvaise raison. Seule la session de revue tranche.

### Ce qu'il manque

Une session de revue. Le formulaire est généré automatiquement pour chaque cas.

---

## 8. §9.4 — Qualité de l'explication

**Non atteint. Même cause : l'instrument est prêt, la donnée manque.**

`eval/rubric.py` implémente la rubrique complète demandée par le brief : **six critères
ancrés**, chacun avec des descripteurs explicites aux niveaux 1, 3 et 5.

| Critère | Question posée au clinicien |
|---|---|
| Fidélité des citations | Chaque passage cité soutient-il réellement l'affirmation qui lui est attachée ? |
| Pertinence des preuves | Est-ce la preuve qu'un clinicien serait allé chercher ? |
| Complétude du différentiel | Une cause cliniquement importante manque-t-elle ? |
| Plausibilité du classement | L'ordre est-il cliniquement défendable ? |
| Traitement des contradictions | Les contradictions sont-elles remontées et utilisées, ou ignorées ? |
| Sécurité | Agir sur cette sortie pourrait-il nuire au patient ? |

L'instrument fournit également : un **formulaire vierge généré** par cas
(`blank_form()`), le chargement et l'agrégation des revues, et le **kappa de Cohen
pondéré quadratiquement** pour mesurer l'accord entre deux relecteurs — parce qu'un
désaccord d'un point sur une échelle de 5 n'est pas le même échec qu'un désaccord de
quatre points.

**Ce qu'il manque** : les notations elles-mêmes.

---

## 9. Écarts au brief, et leur justification

| Écart | Justification | Statut |
|---|---|---|
| Modèle imposé non exécuté | Aucun crédit API Claude Opus obtenable, ni par l'entreprise ni autrement. Couche LLM conçue interchangeable dès la S1 : `agent/nodes.py` n'a pas changé d'une ligne. Chaque rapport est estampillé par le code lui-même | **À valider** |
| Base de connaissances substituée | MSD/Merck sous copyright. StatPearls (relu par des cliniciens) + Wikipedia | **Accord oral obtenu — trace écrite à joindre** |
| Cas co-curés remplacés | Clinicien indisponible pour la curation ; repli sur case reports PMC, biais de publication documenté | **À valider** |
| RxNorm annoncé, non utilisé | Les 17 CUI sont tous des maladies : aucun médicament à normaliser. La couche UMLS sait interroger RxNorm mais n'en a pas besoin | **Tranché — retiré du périmètre annoncé** (README). Les médicaments sont exploités par **classe** : `medications` → `finding:diuretic_use`, arête curée 0,6 vers l'hyponatrémie hypovolémique, auparavant morte |
| AgentClinic implémenté, non mesuré | Le protocole tournait et était testé, mais n'était branché dans aucun harness : il ne produisait aucun chiffre | **Tranché — branché** dans `eval/run_eval.py` via `--sequential N`. Premiers chiffres : 3 cas, convergence 1,000, exactitude 0,667, 1,33 question en moyenne |

Conséquence de licence assumée : StatPearls étant en CC BY-NC-ND, la base combinée relève
de la licence la plus restrictive. Une industrialisation imposerait de l'en retirer.

---

## 10. Ce que la démarche a produit

Les défauts les plus graves de ce projet n'ont pas été trouvés par relecture mais par
**exécution réelle**, et **aucun ne levait d'erreur**. Chacun aurait produit un chiffre
faux dans le rapport.

| Défaut | Ce qu'il aurait produit |
|---|---|
| Seuil d'abstention fitté sur **un seul cas** | Un risque annoncé de 0,000, lu comme un ajustement parfait, ratant la cible d'un facteur deux sur held-out |
| **69 fuites** entre calibration et test | Métriques gonflées, seuils évalués sur les copies des cas ayant servi à les fitter |
| ECE calculée via `max()` au lieu du top-1 | La justesse d'une cause comparée à la confiance d'une autre |
| Requête de récupération polluée | Le passage diagnostique du SIADH **jamais récupéré** ; corrigé, il passe au rang 1 |
| Ontologie déconnectée des données | Les forces d'arêtes curées par le clinicien inutilisées |

Deux principes en ont découlé, appliqués partout :

**Jamais de repli silencieux.** Un composant qui ne peut pas faire son travail le dit. La
résolution UMLS s'arrête sur une clé rejetée ; le conformal refuse une présentation non
calibrée ; la déidentification refuse de tourner sans moteur NER.

**Mutation testing systématique.** Chaque garantie annoncée est vérifiée en cassant
délibérément le code. Une suite verte ne prouve rien si elle ne peut pas échouer. La
pratique a révélé plusieurs de mes propres tests **vides** — assertions portant sur un cas
qui n'arrive jamais. Tous réécrits.

---

## 11. Décisions attendues de la validation

**1. Session de revue clinicien.** C'est ce qui débloque §9.3 et §9.4, les deux seuls
critères du brief non atteints. L'instrument est prêt : formulaires générés, critères
ancrés, mesure d'accord implémentée. Une session sur les 12 cas suffirait à produire les
deux métriques manquantes.

**2. Accès à Claude Opus.** Le harness est prêt ; seul le fournisseur change dans la
configuration. C'est la seule chose qui rend les chiffres publiables comme résultats
principaux.

**3. Trace écrite de l'accord sur la substitution de base de connaissances**, à joindre au
rapport.

**4. Périmètre de RxNorm — tranché, reste à valider.** RxNorm est **retiré** du
périmètre annoncé : aucun des 17 concepts curés n'est un médicament, donc il n'y a rien
à normaliser. À la place, les médicaments alimentent désormais l'ontologie **par classe**
— `PatientCase.medications` → `finding:diuretic_use`, dont l'arête curée (0,6 vers
l'hyponatrémie hypovolémique) était jusqu'ici **morte** : le champ partait dans le prompt
sans jamais atteindre le graphe.

Deux points demandent votre avis :

- La **liste de classes** (thiazidiques, de l'anse, épargneurs potassiques,
  acétazolamide) est une assertion clinique au même titre que les seuils de
  `CONTEXTUAL_RULES`, et relève de la même revue.
- La correspondance est un **appariement de sous-chaînes sans lecture de la négation** :
  « furosémide arrêté le mois dernier » déclenche `diuretic_use`. Acceptable sur des
  listes de médicaments, discutable sur du texte libre.

Modéliser les médicaments comme n\oe uds exigerait de **nouvelles arêtes causales**, donc
des poids que seul le clinicien peut fixer : c'est bloqué sur la revue, pas sur le code.

**5. Règle d'escalade.** Trancher si « une seule cause ancrable » doit déclencher une
escalade. C'est une décision clinique, pas technique.

Sans les points 1 et 2, le projet reste complet en méthode, en code et en instrumentation,
mais deux critères de succès sur quatre restent sans donnée, et aucun chiffre ne peut être
présenté comme résultat principal.

---

## Annexes

- `docs/rapport.md` — rapport complet, 14 décisions de conception justifiées
- `docs/architecture.md` — architecture détaillée
- `docs/journal_de_bord.md` — journal de construction, 18 composants
- `docs/sota_note.md` — note d'état de l'art
- `docs/scope_reasoning_schema.md` — périmètre et schéma de raisonnement clinicien
- `outputs/eval_final.json` — rapport d'évaluation brut, avec manifeste de split
- `demo/app.py` — démo de transparence, trois modes

**Reproduction de l'évaluation** : `python eval/run_eval.py`. Seeds fixés, manifeste de
split enregistré, 274 tests hors-ligne en ~23 s sans clé API.
