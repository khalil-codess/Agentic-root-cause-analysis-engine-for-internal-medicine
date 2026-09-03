# Guide de curation de la KB (MSD / Merck Manual)

Comment rassembler et structurer les textes vétés pour la base de connaissances du Step 2.
Le contenu réel est **sous copyright** → il vit dans `data/kb_sources/` qui est **hors Git**
(`.gitignore`). Ce guide, lui, est versionné.

## 1. Principe

Chaque présentation a un dossier ; chaque **sujet** est un fichier Markdown vétée. `build_kb.py`
les découpe en passages, les embarque (BGE-M3) et les indexe (Qdrant). Chaque passage garde sa
**provenance** (source + URL) pour la citation.

```
data/kb_sources/
├─ hyponatremia/
│  ├─ msd_hyponatremia.md
│  └─ merck_siadh.md
├─ anaemia/
│  ├─ msd_iron_deficiency.md
│  └─ ...
└─ dyspnea/
   └─ ...
```

Le **nom du dossier = clé de présentation** (`hyponatremia`, `anaemia`, `dyspnea`) — il doit
correspondre exactement aux clés de `config/presentations.yaml`.

## 2. Format d'un fichier source

Front-matter YAML (provenance) **puis** le texte en Markdown, structuré par titres (`#`, `##`).
Les titres deviennent les *sections* citées ; ils améliorent aussi le chunking.

```markdown
---
source: MSD Manual Professional — Hyponatremia
url: https://www.msdmanuals.com/professional/endocrine-and-metabolic-disorders/...
---
# Etiology
Texte vétée décrivant les causes...

# Evaluation
Texte vétée sur la démarche diagnostique (osmolalité, statut volémique, sodium urinaire)...

# Key discriminators
- Urine osmolality > 100 mOsm/kg suggests SIADH...
- Urine sodium < 20 mmol/L suggests extrarenal loss...
```

- **`source`** (obligatoire recommandé) : nom lisible affiché dans la citation.
- **`url`** (recommandé) : lien de provenance (mis entre crochets dans la citation).
- Sans front-matter, la source = nom du fichier et la citation n'a pas d'URL.

Citation produite (exemple) :
`MSD Manual Professional — Hyponatremia — Evaluation [https://...]`

## 3. Quoi récupérer, par présentation

Vise le texte **narratif** (étiologie, évaluation, discriminants), pas les images. Couvre au
minimum chaque cause listée dans `config/presentations.yaml`.

| Présentation | Sujets MSD/Merck à couvrir (causes de presentations.yaml) |
|---|---|
| **hyponatremia** | Hyponatrémie (vue d'ensemble, évaluation) ; SIADH ; hypovolémie ; états œdémateux (IC/cirrhose/néphrotique) ; hypothyroïdie & insuffisance surrénale |
| **anaemia** | Anémie (approche/VGM) ; carence martiale ; anémie inflammatoire/maladie chronique ; carence B12/folates ; anémies hémolytiques ; hémorragie aiguë ; insuffisance médullaire/envahissement |
| **dyspnea** | Dyspnée (approche) ; insuffisance cardiaque ; embolie pulmonaire ; BPCO/asthme ; pneumopathie ; anémie ; acidose métabolique |

Source de référence : **MSD Manual Professional** (msdmanuals.com/professional) — version
professionnelle, la plus adaptée. Merck Manual = même contenu, autre marque régionale.

## 4. Workflow

1. Crée un fichier par sujet dans le bon dossier, avec front-matter + titres.
2. Colle le **texte narratif vétée** (usage interne/recherche ; ne pas committer).
3. Valide la curation **hors-ligne** :
   ```bash
   python scripts/check_kb_sources.py
   ```
   → liste les fichiers par présentation, compte les passages produits, prévisualise les
   citations, et signale les présentations vides ou les causes non couvertes.
4. Quand la curation te convient, indexe :
   ```bash
   docker run -p 6333:6333 qdrant/qdrant
   python scripts/build_kb.py            # ingère les sources vétées (plus le seed si absentes)
   ```

## 5. Règles de qualité

- **Un sujet par fichier**, titres explicites (deviennent les sections citées).
- **Toujours renseigner `source` + `url`** → citations traçables (exigence du différenciateur).
- **Ne pas committer** le texte copyrighté (déjà bloqué par `.gitignore`).
- Le **seed de dev** (schema-derived, `vetted=False`) reste un filet de sécurité : dès que des
  sources vétées existent pour une présentation, `build_kb` les préfère au seed.
- **Rappel éval** : les métriques *headline* ne viennent que des cas cliniciens, pas du seed.
