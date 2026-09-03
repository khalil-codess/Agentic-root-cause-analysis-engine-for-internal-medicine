# Liens MSD Professional — par présentation et par cause

Pages **MSD Manual Professional** (accès libre en ligne) à ouvrir pour remplir la KB. Pour chaque
cause : la page à ouvrir + la (les) section(s) à copier dans le fichier correspondant.

**Méthode** : ouvre le lien → copie le texte narratif des sections **Étiologie / Évaluation** (et
« Symptoms and Signs » / « Diagnosis ») → colle-le dans le fichier `.md` de la présentation, sous le
titre correspondant → mets le lien dans le front-matter `url:`. Usage recherche ; **ne pas committer**
(copyright, déjà géré par `.gitignore`).

> Ces liens ne sont **pas** du contenu copyrighté — c'est le *texte* des pages qu'il ne faut pas
> redistribuer. Le copier-coller d'extraits pour ton projet de recherche est ta démarche.

---

## P1 — Hyponatrémie → `data/kb_sources/hyponatremia/`

| Cause (schéma) | Page MSD Professional | Sections à copier |
|---|---|---|
| Vue d'ensemble + pseudo/translocationnelle + hypo/hypervolémique | [Hyponatremia](https://www.msdmanuals.com/professional/endocrine-and-metabolic-disorders/electrolyte-disorders/hyponatremia) | Etiology, Evaluation (une seule page couvre ces 3 sous-types) |
| SIADH | [Syndrome of Inappropriate ADH Secretion (SIADH)](https://www.msdmanuals.com/professional/endocrine-and-metabolic-disorders/electrolyte-disorders/syndrome-of-inappropriate-adh-secretion-siadh) | Etiology, Diagnosis |
| Endocrinienne — hypothyroïdie | Section **Endocrine and Metabolic Disorders → Thyroid Disorders → Hypothyroidism** (chercher « Hypothyroidism » sur le site) | Symptoms, Diagnosis |
| Endocrinienne — insuffisance surrénale | Section **Endocrine → Adrenal Disorders → Addison Disease** (chercher « Adrenal Insufficiency ») | Symptoms, Diagnosis |

## P2 — Anémie → `data/kb_sources/anaemia/`

| Cause (schéma) | Page MSD Professional | Sections à copier |
|---|---|---|
| Approche / classification VGM / réticulocytes | [Evaluation of Anemia](https://www.msdmanuals.com/professional/hematology-and-oncology/approach-to-the-patient-with-anemia/evaluation-of-anemia) + [Etiology of Anemia](https://www.msdmanuals.com/professional/hematology-and-oncology/approach-to-the-patient-with-anemia/etiology-of-anemia) | Toute la page Evaluation (RBC indices, reticulocytes) |
| Carence martiale | [Iron Deficiency Anemia](https://www.msdmanuals.com/professional/hematology-and-oncology/anemias-caused-by-deficient-erythropoiesis/iron-deficiency-anemia) | Etiology, Diagnosis |
| Maladie chronique / inflammation | [Anemia of Chronic Disease](https://www.msdmanuals.com/professional/hematology-and-oncology/anemias-caused-by-deficient-erythropoiesis/anemia-of-chronic-disease) | Etiology, Diagnosis |
| Carence B12 / folates | [Megaloblastic Macrocytic Anemias](https://www.msdmanuals.com/professional/hematology-and-oncology/anemias-caused-by-deficient-erythropoiesis/megaloblastic-macrocytic-anemias) | Etiology, Symptoms, Diagnosis (couvre B12 **et** folates) |
| Hémolyse | [Overview of Hemolytic Anemia](https://www.msdmanuals.com/professional/hematology-and-oncology/anemias-caused-by-hemolysis/overview-of-hemolytic-anemia) | Etiology, Symptoms, Diagnosis |
| Saignement aigu | [Etiology of Anemia](https://www.msdmanuals.com/professional/hematology-and-oncology/approach-to-the-patient-with-anemia/etiology-of-anemia) (section « acute bleeding ») | Section pertes hémorragiques |
| Insuffisance médullaire / envahissement | [Aplastic Anemia](https://www.msdmanuals.com/professional/hematology-and-oncology/anemias-caused-by-deficient-erythropoiesis/aplastic-anemia) (+ [MDS](https://www.msdmanuals.com/professional/oncology/leukemias/myelodysplastic-syndromes-mds) pour l'envahissement) | Symptoms, Diagnosis |

## P3 — Dyspnée → `data/kb_sources/dyspnea/`

| Cause (schéma) | Page MSD Professional | Sections à copier |
|---|---|---|
| Approche / évaluation | [Dyspnea](https://www.msdmanuals.com/professional/pulmonary-disorders/symptoms-of-pulmonary-disorders/dyspnea) | Etiology, Evaluation |
| Insuffisance cardiaque | [Overview of Heart Failure](https://www.msdmanuals.com/professional/cardiovascular-disorders/heart-failure/overview-of-heart-failure) | Symptoms, Diagnosis |
| Embolie pulmonaire | [Pulmonary Embolism (PE)](https://www.msdmanuals.com/professional/pulmonary-disorders/pulmonary-embolism/pulmonary-embolism-pe) | Symptoms, Diagnosis |
| BPCO | [Chronic Obstructive Pulmonary Disease (COPD)](https://www.msdmanuals.com/professional/pulmonary-disorders/chronic-obstructive-pulmonary-disease-and-related-disorders/chronic-obstructive-pulmonary-disease-copd) | Symptoms, Diagnosis |
| Asthme | [Asthma](https://www.msdmanuals.com/professional/pulmonary-disorders/asthma-and-related-disorders/asthma) | Symptoms, Diagnosis |
| Pneumopathie | [Overview of Pneumonia](https://www.msdmanuals.com/professional/pulmonary-disorders/pneumonia/overview-of-pneumonia) | Symptoms, Diagnosis |
| Anémie (cause hématologique) | [Evaluation of Anemia](https://www.msdmanuals.com/professional/hematology-and-oncology/approach-to-the-patient-with-anemia/evaluation-of-anemia) | Symptoms (dyspnée d'effort) |
| Métabolique (acidose) | [Metabolic Acidosis](https://www.msdmanuals.com/professional/nephrology/acid-base-regulation-and-disorders/metabolic-acidosis) | Etiology, Symptoms, Diagnosis |

---

## Rappel du workflow

1. Copie `_TEMPLATE.md.example` → renomme en `.md` (ex. `msd_hyponatremia.md`).
2. Ouvre le lien MSD, copie les sections indiquées, colle sous le bon titre, renseigne `url:`.
3. `python scripts/check_kb_sources.py` → vérifie la couverture des causes.
4. `python scripts/build_kb.py` (avec Qdrant lancé) → indexe et rend la KB searchable.
