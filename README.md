# TADNet

Code for **Not All Encoder Layers Are Essential: Shallow-Feature Fusion for Infrared Small-Target Detection**.

[Paper](https://doi.org/10.1109/TGRS.2026.3702817)

## Scope

Only `model/TADNet/` is refactored to match the paper's module names.
`net.py`, `dataset.py`, `loss.py`, `metrics.py`, `evaluate.py`,
`CalculateFPS.py` and `requirements.txt` are unchanged copies of the original files.
The only authorized change in `utils.py` is removing the unused SCTransNet warmup
scheduler import; TADNet uses the original CosineAnnealingLR branch.
`train.py` is a byte-identical copy of the original `train_TADNet.py`.
The original `model/__init__.py` is also preserved.

To use this model in an existing project copy, extract
`TADNet_model_only.zip` at that project's root. It contains only:

```text
model/TADNet/
├── __init__.py
├── encoder.py
└── model_TADNet.py
```

The original import and constructor still work:

```python
from model.TADNet.model_TADNet import TADNet
model = TADNet(mode='train')
```

The original `Net(model_name='TADNet', mode='train')` wrapper calls this model
without changes. Module names inside the model use SFEE, MSPP, FAB, FEM and CFM.
TAB/WEB keep their original computation boundaries and parameter sharing.
NUDT-SIRST's three coordinated switches and explanatory comments are retained;
set the model's `nudt_mode=True` when selecting that configuration.

## Training and evaluation

Use your original project environment and parameter-setting workflow.
For the unchanged default training configuration:

```bash
python train.py --gpu_id 0
```

The original default dataset is IRSTD-1K. Dataset selection, patch size, batch size,
learning rate, seed, data loading, deep supervision, checkpoint loading and TXT
logs follow the original entry. No JSON logging or new training helper is inserted.
`evaluate.py` retains its original behavior of evaluating saved prediction masks.

Use the same installed dependencies as the original project. No SCTransNet warmup
module is required by the active TADNet training path.

## NPU-SIRST

**Download URL: xxx** (to be supplied by the author; no extraction code).

The dataset contains 1,236 paired 512 × 512 infrared images and binary masks,
with 988 training samples and 248 test samples. Keep the provided splits.

```text
datasets/NPU-SIRST/
├── images/
├── masks/
└── img_idx/
    ├── train_NPU-SIRST.txt
    └── test_NPU-SIRST.txt
```

Masks use 0 for background and 255 for targets. The separately hosted dataset
archive is `NPU-SIRST.zip`.

## Citation

*Not All Encoder Layers Are Essential: Shallow-Feature Fusion for Infrared
Small-Target Detection*. IEEE Transactions on Geoscience and Remote Sensing, 2026.
DOI: [10.1109/TGRS.2026.3702817](https://doi.org/10.1109/TGRS.2026.3702817).
