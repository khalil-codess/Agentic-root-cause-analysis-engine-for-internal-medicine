# État de l'art avancé et complet

**RCA agentique pour la médecine interne — DeepShift AI, AI Summer Internship 2026**
*Phase d'étude obligatoire (Semaines 1-2) · Ancré sur le cahier des charges et la roadmap 8 semaines · Paysage arrêté mi-2026.*

## 0. Mandat de cette note

Le cahier des charges est explicite : « Mandatory study phase. Before writing any code, survey the
current frontier and produce a state-of-the-art note that positions your project against the systems
below. **Every design choice you make later must reference this note.** » Cette note répond à une
double exigence : (a) analyser chaque système/méthode de la section 3 du cahier des charges, et (b)
établir une **correspondance explicite** entre chaque insight et une décision de conception des
semaines 2 à 8 (matrice de traçabilité, §6).

Différenciateur imposé : *« transparency and grounding: citation-constrained generation over a vetted
internal-medicine knowledge base, a disciplined symptom/causal ontology, and confidence-calibrated
ranking, all reviewed in a tight physician-in-the-loop cycle. »*

## 1. Raisonnement diagnostique agentique — la direction phare

### 1.1 MAI-DxO (Microsoft AI, 2025) — l'orchestrateur à imiter pour les rôles

Orchestrateur *model-agnostic* simulant un panel de médecins virtuels sur une **boucle de diagnostic
séquentiel**. Le benchmark **SDBench** transforme 304 cas NEJM-CPC difficiles en encounters pas-à-pas :
l'agent démarre avec un résumé bref et doit itérativement poser des questions, commander des tests, ou
s'engager sur un diagnostic. Un agent **Gatekeeper** ne révèle que l'information demandée (avec des
résultats synthétiques plausibles pour éviter qu'une absence de réponse devienne un indice). Un agent
**Judge** évalue chaque diagnostic (grille Likert 5 pts, κ = 0.70 vs cliniciens).

Les 5 rôles — **directement transposables en nœuds LangGraph (Step 3)** :
- **Dr. Hypothesis** — maintient un différentiel pondéré (top-3), mis à jour bayésiennement.
- **Dr. Test-Chooser** — sélectionne les tests qui discriminent le mieux entre hypothèses.
- **Dr. Challenger** — avocat du diable : repère le biais d'ancrage, cherche les preuves
  contradictoires, propose des tests pour falsifier l'hypothèse dominante.
- **Dr. Stewardship** — discipline coût sans rejeter d'emblée un test cher.
- **Dr. Checklist** — contrôle qualité silencieux (validité des tests, cohérence interne).

Résultats cités : généralistes 19.9 % ($2 963/cas) ; o3 seul 78.6 % ($7 850/cas) ; MAI-DxO
Pareto-dominant, jusqu'à **85.5 %** en ensemble — gain model-agnostic (+11 pts) reproduit sur GPT,
Gemini, Claude, Grok, DeepSeek, Llama.

**Limite structurante** : MAI-DxO **n'expose aucune chaîne de preuve documentaire vérifiable** — le
différentiel s'appuie sur le raisonnement interne du panel, jamais sur une citation traçable. C'est
exactement le vide que **Step 3 (« citation-constrained generation »)** comble.

### 1.2 AMIE (Google DeepMind, Nature, 2025)

Agent conversationnel optimisé pour l'anamnèse, entraîné par **self-play à deux boucles** (interne :
un critique raffine le comportement du médecin virtuel ; externe : réinjection dans le fine-tuning).
Inférence en **trois étapes** (analyse → réponse → raffinement).

Évaluation : étude randomisée double aveugle type **OSCE** (159 scénarios, 20 généralistes vs AMIE).
AMIE supérieur sur 30/32 axes cliniciens et 25/26 axes patients-acteurs. **Fait clé pour ce projet** :
même en fournissant à AMIE les transcriptions des généralistes, son extraction du différentiel reste
supérieure — **le gain vient du raisonnement, pas de la collecte d'information**. Cela valide le choix
du cahier des charges de **partir d'une image clinique déjà structurée** plutôt que de résoudre le
dialogue patient-médecin.

**Limites** : chat synchrone peu représentatif, verbosité confondue avec empathie, 149/159 scénarios
supposent un état pathologique déjà confirmé, et — comme MAI-DxO — **aucune chaîne d'évidence
auditable**.

## 2. Frameworks multi-agents médicaux — le pattern à adapter

### 2.1 MedAgents (Tang et al., 2023-2024)

Framework **zero-shot** (sans fine-tuning ni RAG) en 5 étapes : rassemblement d'experts, propositions
par persona, synthèse, consultation collaborative (vote itératif jusqu'au consensus), décision finale.

Enseignement contre-intuitif pertinent pour Step 3 : **le chain-of-thought seul peut dégrader la
performance en médecine zero-shot** (hallucination de raisonnement sur connaissance insuffisante).
Analyse d'erreur clé : **77 % des erreurs = manque/mauvaise récupération de connaissance de domaine**,
seulement 8 % de raisonnement CoT. → légitime directement la **contrainte de citation obligatoire** :
ce qui manque n'est pas plus de rôles mais un **ancrage documentaire fiable** (que MedAgents choisit
explicitement de ne pas faire).

### 2.2 MedAgent-Pro (Wang et al., 2025) — le pattern le plus proche de la cible

Raisonnement hiérarchique **à deux niveaux** : niveau *maladie* (agent RAG génère un plan diagnostique
aligné sur des guidelines récupérées) ; niveau *patient* (agents spécialisés par modalité + agent de
raisonnement forme les hypothèses, avec **vérification réflexive** à chaque étape). C'est le système
publié le plus proche de l'architecture visée — décomposition en rôles, plan avant raisonnement
patient-spécifique, ancrage RAG — **mais sans contrainte de citation stricte ni calibration formelle**.

## 3. Abstention et calibration sous incertitude clinique

Sous-domaine « distinct and active » ; avertissement : *« A diagnostic aid that never says 'I don't
know' is unsafe. »* Le survey de référence (**Wen et al., 2025, UW/AI2**) formalise une décision
d'abstention `r(x, y)` selon trois perspectives : **query answerability** (question ambiguë/incomplète/
hors champ ?), **model knowledge** (le modèle possède-t-il vraiment l'info, au-delà de sa confiance
apparente ?), **human values** (faut-il répondre ?).

Au stade **inférence** (le plus actionnable pour Step 4), trois familles convergent : traitement de
l'entrée (détection d'ambiguïté), traitement interne (incertitude par entropie/logits, **calibration
formelle par conformal prediction**, cohérence par échantillonnage), traitement de sortie
(auto-évaluation, collaboration générateur/juge). Le cahier des charges retient précisément
**conformal prediction + confiance verbalisée**.

**Métriques réutilisables (S7)** en complément d'ECE/Brier/coverage-risk : **Reliable Accuracy
(R-Acc)**, **Effective Reliability (ER)**, **Over-conservativeness Score (ARSP)** — elles capturent le
compromis coût-d'une-erreur vs coût-d'une-abstention qu'aucune accuracy seule ne révèle.

## 4. Benchmark d'évaluation et backbone de données

### 4.1 AgentClinic — benchmark agentique interactif
Évalue un agent *doctor* en interaction séquentielle avec des agents *patient* et *measurement*
simulés (cas dérivés de MedQA, NEJM, MIMIC-IV). Résultat clé : **les benchmarks QA statiques
surestiment fortement la compétence clinique réelle** — les mêmes questions MedQA en format séquentiel
font chuter la précision jusqu'à **1/10** de la précision statique. → justifie l'évaluation en
conditions réalistes plutôt que sur des QCM isolés.

### 4.2 DDXPlus — le backbone structuré imposé
~1.3 M patients synthétiques, 49 pathologies, 110 symptômes, 113 antécédents, avec différentiel
complet. « Your structured-input backbone » et « ungated fallback you can build on immediately »
pendant que les accès UMLS/MIMIC se valident — **la seule source mobilisable dès la Semaine 1**.

## 5. Architecture cible du projet

Le différenciateur (transparence & grounding) traduit en pipeline concret sur la stack imposée :
`Cas structuré → KB vétée (BGE-M3+Qdrant) → génération citation-contrainte ← rôle adversarial
(cherche les contre-preuves) → ontologie causale support/contredit → ranking calibré (conformal +
confiance verbalisée) → gate abstain/escalate`, le tout revu en **boucle clinicien** (R-Acc/ER/ARSP).

Le projet n'est pas un concurrent de frontière sur la précision brute — il **occupe l'espace vacant**
entre la performance de MAI-DxO/AMIE (élevée mais opaque) et l'exigence d'**auditabilité clinique** que
ni l'un ni l'autre ne satisfait.

## 6. Matrice de traçabilité — chaque choix de conception référencé

| Semaine / Étape | Choix de conception | Justifié par |
|---|---|---|
| **S1 — Step 1** | Périmètre restreint à 3-5 présentations | §1.1 (MAI-DxO validé sur cas ciblés) ; §4.2 (DDXPlus limite à 49 pathologies) |
| **S2 — Step 2** | KB vétée (Merck, UMLS/SNOMED) + ontologie causale support/contredit | §1.1/§2.1 (pas de chaîne auditable chez MAI-DxO/AMIE) ; §2.1 (77 % des erreurs = ancrage insuffisant) |
| **S3 — Step 3** | Boucle LangGraph : hypothèse → retrieval → pondération → raffinement → classement, citation obligatoire | §1.1 (rôles MAI-DxO) ; §2.2 (plan disease-level puis patient-level) ; §2.1 (CoT seul hallucine sans ancrage) |
| **S4 — Step 3/4** | Différentiel explicable bout-en-bout ; génération de cas synthétiques vétés | §4.2 (DDXPlus backbone) ; §2.2 (vérification réflexive) |
| **S5 — Step 4** | Pondération support/contredit + confiance calibrée par hypothèse | §1.1 (rôle Dr. Challenger = recherche active de contre-preuves) ; §3 (confiance verbalisée + calibration formelle) |
| **S6 — Step 4** | Gate abstain/escalate | §3 (cadre 3 perspectives ; ne pas se limiter à la confiance verbalisée) |
| **S7 — Step 5** | Éval : top-k, ECE/Brier, coverage-risk, qualité d'abstention | §4.1 (AgentClinic : QA statique vs réel) ; §3 (R-Acc/ER/ARSP) |
| **S8 — Livraison** | Baselines à battre : LLM simple-prompt et retrieval-only | §1.1/§1.2 (orchestration > prompt simple) ; §2.1 (collaboration seule ≠ grounding) |

## 7. Tableau de synthèse comparative

| Système | Décomposition de rôles | Grounding documentaire | Calibration / abstention |
|---|---|---|---|
| MAI-DxO | 5 rôles (Hypothesis/Test-Chooser/Challenger/Stewardship/Checklist) | Aucun — raisonnement interne, non traçable | Seuil de certitude interne, non calibré |
| AMIE | 4 rôles (patient/médecin/modérateur/critique) en self-play | Aucun — dialogue, pas de citation | Confiance interne, non exposée |
| MedAgents | 5 étapes, experts générés dynamiquement | Explicitement absent (choix assumé) | Aucune |
| MedAgent-Pro | 2 niveaux (disease/patient) + vérification réflexive | RAG sur guidelines, sans citation stricte | Aucune calibration formelle |
| AgentClinic | doctor / patient / measurement | N/A (benchmark) | N/A |
| **Projet (cible)** | Génération + rôle contradicteur + gate, sur LangGraph | **Citation obligatoire (BGE-M3+Qdrant) + ontologie causale UMLS/SNOMED** | **Conformal + confiance verbalisée + escalade clinicien** |

## 8. Références

1. Nori, Daswani, Kelly et al., *Sequential Diagnosis with Language Models* (MAI-DxO/SDBench), Microsoft AI, 2025 — arxiv.org/abs/2506.22405
2. Tu, Schaekermann, Palepu et al., *Towards conversational diagnostic AI* (AMIE), Nature 642, 2025 — doi.org/10.1038/s41586-025-08866-7
3. Tang, Zou, Zhang et al., *MedAgents*, 2024 — arxiv.org/abs/2311.10537
4. Wang, Wu, Low, Jin, *MedAgent-Pro*, 2025 — arxiv.org/html/2503.18968v1
5. Wen et al., *Know Your Limits: A Survey of Abstention in LLMs*, UW/AI2, 2025 — arxiv.org/abs/2407.18418
6. Schmidgall et al., *AgentClinic*, 2024 — agentclinic.github.io
7. Fansi Tchango et al., *DDXPlus*, NeurIPS 2022 — arxiv.org/abs/2205.09148
8. UMLS Metathesaurus — nlm.nih.gov/research/umls/index.html
9. LangGraph — github.com/langchain-ai/langgraph
10. BGE-M3 embeddings — huggingface.co/BAAI/bge-m3
