# ResNet-50 sur GPU A100

Optimisation de l'inférence d'un ResNet-50 pré-entraîné : précisions, TensorRT, quantification INT8 et pruning.

## Environnement

- Supercalculateur CESGA FT3, GPU NVIDIA A100-PCIE-40GB
- Python 3.7.8
- PyTorch 1.13.1 / torchvision 0.14.1 (CUDA 11.7)
- ONNX 1.14.1 / ONNX Runtime GPU 1.14.1
- TensorRT 8.6.1

Installation :

```bash
pip install torch==1.13.1 torchvision==0.14.1 --extra-index-url https://download.pytorch.org/whl/cu117
pip install onnx==1.14.1 onnxruntime-gpu==1.14.1 tensorrt==8.6.1 huggingface_hub numpy pandas matplotlib
```

## Fichiers

| Fichier | Rôle |
|---|---|
| `resnet.py` | toutes les expériences : données, mesures PyTorch et TensorRT, calibration INT8, pruning |
| `engines.py` | export du modèle au format ONNX |
| `plot.py` | graphiques à partir de `results/results.csv` |
| `setup.sh` | téléchargement des données et des poids, export ONNX |
| `job_precisions.sh` | job SLURM : PyTorch FP32, TF32, FP16 |
| `job_tensorrt.sh` | job SLURM : TensorRT FP16 et INT8, puis TensorRT direct (modèle normal et 2:4) |
| `job_pruning.sh` | job SLURM : pruning non structuré et structuré |
| `results/` | résultats (`results.csv`) et graphiques |
| `rapport/` | rapport (LaTeX) |

Les fichiers volumineux (données, poids, modèles ONNX) sont enregistrés dans `$STORE/resnet50-gpu-inference/`.

## Reproduire les résultats

Depuis le dossier du dépôt, avec l'environnement Python activé :

```bash
# 1. Une seule fois, sur le nœud de login (besoin d'internet)
bash setup.sh

# 2. Les trois jobs, l'un après l'autre
#    (attendre la fin de chacun : ils écrivent tous dans results/results.csv)
sbatch job_precisions.sh
sbatch job_tensorrt.sh
sbatch job_pruning.sh

# 3. Les graphiques
python plot.py
```

Pour repartir de zéro, supprimer `results/results.csv` avant de relancer les jobs.

Chaque expérience peut aussi être lancée seule :

```bash
python resnet.py bench fp32                   # PyTorch : fp32, tf32 ou fp16
python resnet.py trt fp16                     # TensorRT via ONNX Runtime : fp16 ou int8
python resnet.py calibrate                    # table de calibration INT8 (avant trt int8)
python resnet.py bench fp32 unstructured 30   # 30 % des poids mis à zéro
python resnet.py bench fp32 structured 30     # 30 % des filtres retirés
python resnet.py trtdirect dense              # TensorRT direct, modèle normal
python resnet.py trtdirect semistructured     # TensorRT direct, modèle 2:4
```

## Méthode de mesure

- **Données** : ImageNetV2 (10 images par classe). La première image de chaque classe (1 000 images) sert à la calibration INT8 ; les 9 000 autres forment le jeu de test, le même pour toutes les variantes.
- **Vitesse** : batchs 1, 8, 32, 128 et 256 ; 50 exécutions de chauffe, puis 300 exécutions mesurées une par une. On garde p50, p95, p99 et le débit (images/s).
- **Précision** : top-1 sur les 9 000 images de test.

## À savoir

- Avec ONNX Runtime, le temps mesuré inclut les copies entre le CPU et le GPU. Avec PyTorch et TensorRT direct, l'entrée est déjà sur le GPU.
- Le pruning 2:4 utilise TensorRT directement, car ONNX Runtime 1.14 ne permet pas d'activer les Tensor Cores « sparse »..
