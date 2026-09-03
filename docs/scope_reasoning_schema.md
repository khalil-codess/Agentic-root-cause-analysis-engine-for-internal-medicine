# Étape 1 — Périmètre & schéma de raisonnement

**Projet RCA agentique — médecine interne · DeepShift AI · Semaine 1**
*Livrable : périmètre écrit + schéma de raisonnement, à valider et signer par le clinicien collaborateur.*

> Ce document est le livrable du **Step 1** de la méthodologie (« a written scope + reasoning
> schema signed off by the clinician »). Sa version machine est `config/presentations.yaml` —
> les deux doivent rester synchronisés.

## 0. Objet et statut de ce document

Ce document propose (a) un périmètre restreint à **3 présentations cibles** (« rather than all of
medicine »), et (b) pour chacune, l'espace des causes racines plausibles avec les preuves
discriminantes qui augmentent ou diminuent chaque cause.

Le contenu clinique est une **proposition de départ à réviser avec le clinicien**. Chaque tableau
comporte une colonne « Validation clinicien » destinée à recevoir ses corrections (ajouter/retirer
une cause, ajuster une preuve, corriger un seuil). Ce document n'est pas un référentiel de pratique :
il sert à cadrer le périmètre du système et à structurer son **ontologie causale** (nœuds =
constats/causes, arêtes = augmente/diminue).

> **Note de sécurité** — Les seuils et associations indiqués sont des repères de cadrage pour
> l'ingénierie de l'ontologie, **non des règles de décision clinique**. Toute valeur (ex. seuils de
> sodium, d'hémoglobine) doit être confirmée par le clinicien et traitée comme **paramétrable, jamais
> figée dans le code**.

## 1. Périmètre proposé — 3 présentations cibles

Critères de sélection : **multi-causalité** (vrai différentiel à classer), **preuves discriminantes
objectives** (labs + anamnèse structurés), **bonne couverture DDXPlus + UMLS/SNOMED** (amorçage S2).

| Présentation | Pourquoi elle est adaptée | Preuves discriminantes principales |
|---|---|---|
| **P1 — Hyponatrémie** | Algorithme diagnostique codifié et étagé ; différentiel dépendant presque entièrement des labs + statut volémique — cas d'école pour la pondération de preuves. | Osmolalité sérique et urinaire, sodium urinaire, statut volémique, médications (diurétiques), fonction thyroïdienne/surrénalienne. |
| **P2 — Anémie** | Classée par mécanisme (VGM) puis étiologie ; arbre causal riche mais discipliné, idéal pour tester l'ontologie support/contredit. | VGM, ferritine/CST, réticulocytes, B12/folates, hémolyse (LDH, haptoglobine, bilirubine), antécédents de saignement. |
| **P3 — Dyspnée inexpliquée** | Multi-systémique (cardiaque, pulmonaire, hématologique, métabolique) ; teste l'arbitrage entre systèmes d'organes et l'abstention quand les preuves manquent. | BNP/NT-proBNP, D-dimères, imagerie thoracique, gaz du sang/SpO2, ECG, EFR, contexte (effort, orthopnée, facteurs de risque MTEV). |

**Présentations de réserve** (si substitution souhaitée par le clinicien) : fièvre d'origine
indéterminée, douleur thoracique atypique, œdème des membres inférieurs, insuffisance rénale aiguë.
Le périmètre final doit rester à **3-5 présentations**.

## 2. Schéma de raisonnement — mode de lecture

Pour chaque présentation, l'espace des causes racines est un tableau. Chaque ligne = une cause
candidate. Les colonnes « Augmente / Diminue la probabilité » listent les preuves discriminantes —
elles deviennent les **arêtes support/contredit** de l'ontologie. Chaque cause = un nœud, chaque
preuve = une arête typée reliée à un concept UMLS/SNOMED.

### 2.1 P1 — Hyponatrémie

Raisonnement standard étagé : confirmer une hyponatrémie **hypotonique vraie** (osmolalité sérique
basse — écarter pseudo-hyponatrémie et causes translocationnelles comme l'hyperglycémie), puis
évaluer le **statut volémique**, puis s'appuyer sur **osmolalité et sodium urinaires**. L'évaluation
clinique du statut volémique étant peu fiable seule, pondérer fortement les preuves biochimiques.

| Cause racine | Augmente la probabilité | Diminue la probabilité | Validation clinicien |
|---|---|---|---|
| Pseudo-hyponatrémie / translocationnelle | Osmolalité sérique normale ou élevée ; hyperglycémie marquée ; hyperlipidémie / hyperprotéinémie | Osmolalité sérique basse (confirme hypotonique) | |
| Hypovolémie (pertes rénales ou extrarénales) | Signes de déshydratation ; Na urinaire bas (pertes extrarénales) ; Na urinaire élevé + diurétiques (pertes rénales) ; pertes digestives à l'anamnèse | Signes de surcharge ; statut euvolémique franc | |
| SIADH | Euvolémie clinique ; osmolalité urinaire élevée ; Na urinaire élevé ; uricémie basse ; contexte (néoplasie, pneumopathie, SNC, médicaments) | Hypo- ou hypervolémie ; osmolalité urinaire basse ; fonction thyroïdienne/surrénalienne anormale (à exclure d'abord) | |
| Hypervolémie (IC, cirrhose, syndrome néphrotique) | Œdèmes, ascite ; Na urinaire bas ; antécédents cardiaques/hépatiques/rénaux | Absence de surcharge ; Na urinaire élevé sans diurétique | |
| Endocrinienne (hypothyroïdie, insuffisance surrénale) | TSH élevée / cortisol bas ; euvolémie ; signes cliniques évocateurs | Fonction thyroïdienne/surrénalienne normale | |

### 2.2 P2 — Anémie

Raisonnement standard : le **VGM** oriente le mécanisme (micro/normo/macrocytaire) ; le compte de
**réticulocytes** distingue régénératif (pertes, hémolyse) d'arégénératif (défaut de production).

| Cause racine | Augmente la probabilité | Diminue la probabilité | Validation clinicien |
|---|---|---|---|
| Carence martiale (microcytaire) | VGM bas ; ferritine basse ; CST bas ; saignement chronique à l'anamnèse | Ferritine élevée ; VGM élevé | |
| Maladie chronique / inflammation (micro- ou normocytaire) | Ferritine normale ou élevée ; CST bas ; CRP élevée ; pathologie inflammatoire connue | Ferritine franchement basse ; contexte non inflammatoire | |
| Carence B12 / folates (macrocytaire) | VGM élevé ; B12 ou folates bas ; signes neurologiques (B12) ; contexte nutritionnel / malabsorption | VGM bas ; dosages vitaminiques normaux | |
| Hémolyse (régénérative) | Réticulocytes élevés ; LDH élevée ; haptoglobine basse ; bilirubine indirecte élevée | Réticulocytes bas ; haptoglobine normale | |
| Saignement aigu (régénérative) | Réticulocytes élevés ; chute rapide de l'hémoglobine ; source hémorragique identifiée ; instabilité hémodynamique | Anémie stable de longue date ; absence de source | |
| Insuffisance médullaire / envahissement | Réticulocytes bas ; autres lignées atteintes (cytopénies) ; anomalies au frottis | Lignées normales par ailleurs ; réticulocytes élevés | |

### 2.3 P3 — Dyspnée inexpliquée

Présentation la plus transversale : arbitrer entre systèmes d'organes (cardiaque, pulmonaire,
vasculaire, hématologique, métabolique). **La plus exigeante pour le gate abstain/escalate** — quand
les preuves ne discriminent pas nettement un système, déférer plutôt que trancher.

| Cause racine | Augmente la probabilité | Diminue la probabilité | Validation clinicien |
|---|---|---|---|
| Insuffisance cardiaque | BNP/NT-proBNP élevé ; orthopnée, œdèmes ; congestion à l'imagerie ; antécédents cardiaques | BNP bas ; absence de congestion | |
| Embolie pulmonaire | D-dimères élevés + probabilité clinique ; facteurs de risque MTEV ; hypoxémie, tachycardie ; angio-TDM positive | D-dimères négatifs + faible probabilité ; cause alternative claire | |
| BPCO / asthme (obstruction) | Obstruction aux EFR ; tabagisme / atopie ; sibilants ; dyspnée d'effort chronique | EFR normales ; absence de contexte respiratoire | |
| Pneumopathie / infection | Fièvre, foyer à l'imagerie ; CRP/leucocytose ; toux productive | Imagerie thoracique normale ; absence de syndrome infectieux | |
| Anémie (cause hématologique) | Hémoglobine basse ; pâleur, asthénie ; dyspnée d'effort sans cause cardio-pulmonaire | Hémoglobine normale | |
| Métabolique (acidose, etc.) | Acidose au gaz du sang ; contexte métabolique (diabète, IR) ; polypnée sans cause cardio-pulmonaire | Gaz du sang normal ; absence de trouble métabolique | |

## 3. Règles d'abstention à cadrer avec le clinicien

Le système doit préciser **quand il défère** plutôt que de trancher. Propositions initiales à valider :

1. **Écart faible entre les deux premières hypothèses** (probabilités calibrées trop proches) → escalade.
2. **Preuves discriminantes clés manquantes** (ex. osmolalité urinaire absente pour une hyponatrémie
   euvolémique) → demander l'examen ou déférer.
3. **Preuves contradictoires fortes sur l'hypothèse dominante** (une arête « diminue » majeure activée)
   → signaler et déférer.
4. **Présentation ou combinaison hors du périmètre des 3 cibles** → déférer d'emblée.

Le clinicien indique, pour chaque présentation, les situations où une abstention est **cliniquement
attendue** — ces cas serviront de **vérité terrain pour l'évaluation de la qualité d'abstention (S7)**.

## 4. Validation et signature du clinicien

| Élément à valider | Décision / annotation du clinicien |
|---|---|
| Périmètre : les 3 présentations conviennent (oui / à modifier) | |
| Substitution éventuelle d'une présentation | |
| Schéma P1 (hyponatrémie) validé | |
| Schéma P2 (anémie) validé | |
| Schéma P3 (dyspnée) validé | |
| Règles d'abstention validées | |

Nom du clinicien : ______________________  Date : ____________  Signature : ______________________
