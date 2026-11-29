# TADNet

Code for **Not All Encoder Layers Are Essential: Shallow-Feature Fusion for Infrared Small-Target Detection**.

[Paper](https://doi.org/10.1109/TGRS.2026.3702817)


## Environment and Installation
- **Python:** 3.8.20
- **PyTorch:** 2.0.0
- **torchvision:** 0.15.0
- **CUDA (PyTorch build):** 11.7

Install PyTorch and torchvision matching your CUDA environment, then install the dependencies:

```bash
pip install -r requirements.txt
```

Run the commands below from the repository root.

## NPU-SIRST Dataset

We construct **NPU-SIRST**, a single-frame infrared small-target detection dataset containing 1,236 real-world images with pixel-level annotations.

NPU-SIRST Dataset Download link: [One Drive](https://1drv.ms/u/c/ee25ad2edc9ebf81/IQD8SujL4ep0Sbryy_2NiJhmAdIz-rPSFu5dt395ez8p1lM?e=LShIrk)

| Item | Description |
| --- | --- |
| Images | 1,236 |
| Resolution | 512 × 512 |
| Training samples | 988 |
| Test samples | 248 |


### Directory Structure

```text
datasets/
└── NPU-SIRST/
    ├── images/
    │   ├── NPU_0.png
    │   ├── NPU_1.png
    │   └── ...
    ├── masks/
    │   ├── NPU_0.png
    │   ├── NPU_1.png
    │   └── ...
    └── img_idx/
        ├── train_NPU-SIRST.txt
        └── test_NPU-SIRST.txt
```

## Training
```bash
python train.py
```

### Low-resolution mode

TADNet uses the following low-resolution configurations for the four datasets:

| Dataset name | Training input | `low_resolution_mode` |
| --- | --- | --- |
| `NUDT-SIRST` | 256 × 256 | `True` |
| `NUAA-SIRST` | 256 × 256 | `True` |
| `NPU-SIRST` | 512 × 512 | `False` |
| `IRSTD-1K` | 512 × 512 | `False` |

### Where the mode is selected

In `train.py`, the model is created inside `Trainer.__init__()` with the current
dataset name:

```python
self.net = Net(
    model_name=opt.model_name,
    mode='train',
    dataset_name=opt.dataset_name
).cuda()
```

`net.py` receives `dataset_name` and automatically determines the mode:

```python
low_resolution_mode = dataset_name in ('NUDT-SIRST', 'NUAA-SIRST')
```

This value is passed to `TADNet` as `low_resolution_mode`. Selecting NUDT-SIRST
or NUAA-SIRST enables the mode; selecting NPU-SIRST or IRSTD-1K disables it.

## Checkpoints and Logs

Training follows the original checkpoint and logging procedure:

```text
log/
├── NPU-SIRST_TADNet_<timestamp>.txt
└── NPU-SIRST/
    ├── TADNet_<epoch>_<IoU>_<timestamp>.pth
    └── ...
```

TXT logs record the training configuration, learning rate, batch size, patch size, loss, evaluation results and best IoU.

## Acknowledgement
We thank [XinyiYing](https://github.com/XinyiYing/BasicIRSTD) for providing the base repository.

## Citation

If you use TADNet or NPU-SIRST, please cite:

*Not All Encoder Layers Are Essential: Shallow-Feature Fusion for Infrared Small-Target Detection*. IEEE Transactions on Geoscience and Remote Sensing, 2026.

DOI: [10.1109/TGRS.2026.3702817](https://doi.org/10.1109/TGRS.2026.3702817).
