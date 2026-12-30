# Billet MalVoyant

Projet de detection et de classification des billets pour Android.

## Etape 1 - Nettoyage

Les fichiers sources fournis par le professeur et les photos de
`projet_fac/projet de billet/` sont conserves sans deplacement ni ecrasement.
Les 141 images approuvees de `projet de billet/` ont aussi ete copiees dans
les sous-dossiers correspondants de `projet_fac/DATASET_ETUDIANTS/` avec le
prefixe `PROJET_BILLET_`. Le manifeste
`data/cleaning/project_billet_import_manifest.csv` trace ces copies.
Les conversions actuelles se trouvent dans `data/interim/converted/`.

Executer depuis la racine du projet :

```bash
source .venv/bin/activate
python ml/scripts/02_prepare_clean_dataset.py
python ml/scripts/03_generate_contact_sheets.py
python ml/scripts/04_validate_cleaning_metadata.py
```

Fichiers principaux :

- `data/cleaning/cleaning_metadata.csv` : une ligne par image ou page.
- `data/cleaning/pending_review.csv` : lignes nécessitant encore une revue.
- `data/cleaning/cleaning_summary.csv` : bilan avant/apres par categorie.
- `data/cleaning/rejected_images.csv` : doublons et fichiers illisibles.
- `data/cleaning/processing_log.txt` : journal d'execution.
- `data/dataset_clean/` : uniquement les fichiers approuves.

Les lignes connues via le dossier source sont preclassees. Les photos de
`projet de billet/` restent `pending` tant que leur coupure n'a pas ete
confirmee. Les champs de revue saisis dans `cleaning_metadata.csv` sont
conserves lors d'une nouvelle execution, y compris avec `--force`.
Apres modification du CSV, relancer la preparation avec `--force` pour
reconstruire le dataset approuve, regenerer les planches avec
`03_generate_contact_sheets.py`, puis executer le validateur avec `--strict`
pour confirmer que l'etape est terminee.

Dans le CSV, utiliser des categories sans espaces (`500FC`, `20USD`,
`SANS_BILLET`, etc.), des booleens `true`/`false`, et les statuts
`pending`, `approved` ou `rejected`. Une ligne rejetee doit avoir un motif :
`duplicate`, `unreadable`, `wrong_category` ou `wrong_object`.
`pending_review.csv` inclut les lignes en attente et les lignes approuvees
dont les attributs de revue ne sont pas encore renseignes.

L'audit ignore les fichiers `PROJET_BILLET_` dans `DATASET_ETUDIANTS`, car
leurs sources canoniques sont deja auditees depuis `projet de billet/`.
L'import ne deplace et n'ecrase aucun fichier source ; les 87 images encore
`pending` ne sont pas copiees.

## Etape 2 - Complement et preparation OOD

Le script de l'etape 2 ne modifie pas les fichiers source. Il produit un inventaire des
images approuvees, liste les coupures manquantes ou faibles et prepare un
manifest pour les sources OOD.

```bash
source .venv/bin/activate
python ml/scripts/05_plan_stage2_complement.py --config configs/stage2.yaml
```

Livrables generes :

- `data/stage2/approved_inventory.csv`
- `data/stage2/stage2_summary.md`
- `data/stage2/ood_manifest.csv`

Ajoutez uniquement des images OOD originales ou dont la licence autorise
l'usage, avec une note de source, dans `data/ood_dev/<DEVISE>/` et
`data/ood_test/<DEVISE>/`. Le plan reserve `ZMW` au test et place `ZAR` et
`EUR` dans le developpement. Gardez au moins une devise et des billets
physiques absents du developpement dans le test. Aucun fichier OOD n'est
actuellement present.

## Etape 3 - Annotations et decoupage

L'etape 3 utilise uniquement les images approuvees et affecte les fichiers
par groupe de scene avec une graine fixe. L'affectation essaie d'equilibrer
FC, USD et les negatives tout en gardant les groupes intacts. Elle ne doit
jamais inventer de boites englobantes.

```bash
source .venv/bin/activate
python ml/scripts/06_prepare_stage3_splits.py --config configs/stage3.yaml
```

Livrables generes :

- `data/stage3/annotation_manifest.csv`
- `data/stage3/stage3_summary.md`
- `data/stage3/data.yaml`

Construire ensuite les dossiers YOLO et verifier leur structure :

```bash
python ml/scripts/07_build_yolo_stage3.py --force
python ml/scripts/08_validate_stage3_annotations.py --allow-unannotated
```

Le constructeur copie uniquement les images approuvees vers
`data/dataset_yolo/{train,val,test}/{images,labels}` et cree les `.txt` vides
pour `SANS_BILLET`. Il ne fabrique aucune boite. Le YAML
`data/stage3/data.yaml` pointe vers ce dossier et definit uniquement les
classes de detection `0: FC` et `1: USD`. La coupure (`500FC`, `20USD`, etc.)
reste une metadonnee pour analyser les resultats ; ce n'est pas une classe.

Les 173 images de billets doivent encore etre annotees manuellement en boites
YOLO : `0 x_centre y_centre largeur hauteur` pour FC, `1 ...` pour USD.
Tracer une boite par billet visible, y compris chaque billet des scenes
multi-billets. La classe doit correspondre a la devise, pas a la coupure.
Les 25 negatives `SANS_BILLET` gardent un fichier `.txt` vide. Le validateur
avec `--allow-unannotated` controle seulement la preparation ; apres
l'annotation, le validateur strict doit terminer sans erreur et confirmer la
presence des deux classes dans chaque split. Les 87 images `pending` sont
exclues et ne doivent pas etre annotees dans ce jeu.

Limite connue du corpus USD : 31 images sont reparties sur seulement trois
groupes de scene, dont les neuf images `20USD` d'un seul groupe. Le split
actuel garde ces groupes separes, mais `20USD` ne se trouve pas dans le train.
Il faut collecter d'autres billets physiques USD avant de conclure sur la
generalisation aux coupures USD ; des repetitions du meme billet ne remplacent
pas de nouveaux billets.

## Etapes 4 et 5 - Entrainement, rejet OOD et export mobile

Le modele est un detecteur YOLO11n a deux classes connues (`FC`, `USD`).
`INCONNU` n'est pas une classe d'entrainement en l'absence de billets
etrangers verifies. Apres NMS, l'application peut afficher **« Billet non
reconnu »** si la confiance maximale d'une detection est inferieure a `tau` ;
si aucune detection ne reste, afficher **« Aucun billet detecte »**. Pour un
export provisoire sans donnees OOD, `tau=0.40` est seulement une heuristique
de depart, pas une garantie : un billet etranger peut quand meme etre classe
a tort FC ou USD, ou ne pas etre detecte. Le seuil ne pourra etre calibre et
evalue serieusement qu'avec des monnaies OOD de developpement et un test
reserve.

Ce detecteur ne verifie pas l'authenticite physique. Il ne doit jamais dire
**« faux billet »** sur la base de sa classe ou de sa confiance. La formulation
honnête a utiliser est **« Authenticite non verifiee par cette application »**.
Une detection de contrefacons demanderait un modele et des donnees distincts,
avec des billets authentiques et des contrefacons dont le statut a ete verifie,
puis une evaluation adaptee ; elle n'est pas incluse dans ce projet a ce stade.

Le notebook `ml/notebooks/colab_training.ipynb` prepare l'execution sur
Google Colab. Il entraine et compare 640, 416 et 320 pixels, choisit avec la
validation uniquement, puis finalise le meilleur modele :

```bash
python ml/scripts/09_train_detector.py --config configs/train.yaml
python ml/scripts/10_finalize_detector.py --weights outputs/ml/<run>/weights/best.pt --imgsz <resolution>
```

Executer ces commandes dans Colab apres avoir depose le projet utile dans
Drive. Le validateur strict bloque tout entrainement avec des boites
manquantes, une classe absente d'un split ou des annotations invalides. La
finalisation sans `--provisional` exige des images OOD de developpement et de
test, une devise de test absente du developpement, puis genere les metriques,
le seuil `tau`, `mobile_handoff/detector.tflite` (float16),
`mobile_handoff/detector_int8.tflite`, `labels.txt` et la forme exacte des
tenseurs.

L'export passe par ONNX puis ONNX2TF/TensorFlow Lite Converter pour produire
une variante float16 et une quantification int8 calibree sur les images du
train ; les formes reelles des entrees/sorties sont inscrites dans le fichier
de metadonnees apres conversion.

Le rapport final contient les metriques par classe, les taux de rejet
connus/OOD et, au seuil de confiance configure, precision/rappel/F1 par
coupure, serie et etat du billet (`is_worn`, `is_folded`, `is_cut`). Les
courbes et matrices de confusion YOLO restent dans les dossiers de resultats
d'entrainement/evaluation ; le rapport consolide est
`outputs/ml/reports/final_evaluation.json`. La latence doit encore etre
mesuree sur la tablette cible par le binome mobile.

L'option `--provisional` ne sert qu'a verifier l'integration mobile : elle
exporte sans garantie `INCONNU`. Le modele brut a deux classes ; l'application
doit lire `tau` dans `model_metadata.json` et appliquer la regle de rejet.
Le dossier `mobile_handoff/` ne contient actuellement aucun modele
exploitable : certains fichiers sont vides et les fichiers de modele final
manquent tant que l'entrainement et l'export n'ont pas ete executes.