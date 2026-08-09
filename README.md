# Learnable Burst-Encodable Time-of-Flight Imaging for High-Fidelity Long-Distance Depth Sensing (NeurIPS 2025 --Spotlight)

Official research code for **Learnable Burst-Encodable Time-of-Flight Imaging for High-Fidelity Long-Distance Depth Sensing**, accepted as a Spotlight at NeurIPS 2025.

## Resources

- [Dataset](https://drive.google.com/file/d/1y2DqEZnNxRIHpDOnH1A1gNJwXHqnXbgP/view?usp=drive_link)
- [Pretrained checkpoints](https://drive.google.com/file/d/18DSP6L4O7iaxE59nloYsS-QJJ_iRIEXf/view?usp=drive_link)

After downloading, extract both archives into the repository root so that the directory structure matches the layout below.

## Repository layout

```text
BE-ToF/
|-- args.py
|-- dataloader.py
|-- loss_function.py
|-- network.py
|-- restormer.py
|-- train.py
|-- test.py
|-- environment.yml
|-- LICENSE
|-- THIRD_PARTY_LICENSES
|-- dataset/
|   |-- train_{depth,albedo,ambient,scene}/
|   |-- validate_{depth,albedo,ambient,scene}/
|   `-- test_{depth,albedo,ambient,scene}/
`-- checkpoints/
    |-- betof_0_3m.pth
    |-- betof_30_33m.pth
    |-- betof_60_63m.pth
    `-- betof_90_93m.pth
```

## Requirements

- Linux or Windows
- An NVIDIA GPU with a CUDA-compatible driver
- Conda or Miniconda

Create the environment with:

```bash
conda env create -f environment.yml
conda activate BE-ToF
```

The environment uses Python 3.9, PyTorch 2.6.0, and torchvision 0.21.0. The two PyTorch packages are intentionally version-matched.

## Pretrained models and depth ranges

One checkpoint is provided for each supported depth interval. The `--depth_min` value and checkpoint must be selected as a matching pair.

| Scene range | `--depth_min` | Checkpoint |
|---|---:|---|
| 0-3 m | `0` | `checkpoints/betof_0_3m.pth` |
| 30-33 m | `10000` | `checkpoints/betof_30_33m.pth` |
| 60-63 m | `20000` | `checkpoints/betof_60_63m.pth` |
| 90-93 m | `30000` | `checkpoints/betof_90_93m.pth` |

## Evaluation

Evaluate the 0-3 m model at the high-SNR setting:

```bash
python test.py \
  --batch_size 1 \
  --gpu 0 \
  --depth_min 0 \
  --noise_level high \
  --dataset_dir dataset \
  --model_dir checkpoints/betof_0_3m.pth
```

On PowerShell, place the command on one line or replace each trailing `\` with a backtick.

The `--noise_level` argument controls the simulated signal-to-noise ratio:

| Value | Description |
|:---|:---|
| `high` | High signal-to-noise ratio |
| `medium` | Medium signal-to-noise ratio |
| `low` | Low signal-to-noise ratio |

Noise is sampled during evaluation. To obtain a repeatable evaluation run, pass an explicit seed, for example `--seed 3`. Omitting `--seed` preserves the original stochastic evaluation behavior.

Evaluation prints the average MAE and writes scene, ground-truth, prediction, and error visualizations to:

```text
test_data_<start-distance-m>_<noise-level>/
```

## Training

Train a model for the 0-3 m range:

```bash
python train.py \
  --epoch 200 \
  --learning_rate 0.01 \
  --batch_size 20 \
  --gpu 0 \
  --depth_min 0 \
  --dataset_dir dataset \
  --result_dir result
```

To initialize the model parameters from an existing checkpoint, add:

```bash
--load_model --model_dir path/to/checkpoint.pth
```

Training artifacts are written under `--result_dir`. The best checkpoint is selected using the validation scaled MSE and saved with its depth range, for example `betof_0_3m_best.pth`.

Training and evaluation infer the spatial resolution directly from each input batch. Input height and width must both be divisible by 8.
