# TeleNeuron Roop

[한국어 README](Readme.ko.md)

Roop stands for **Reconfigurable Loop**. It is a PyTorch language-model architecture that runs a shared Transformer block at multiple depths and reconfigures it at each loop with token-specific low-rank weight updates. A Titans memory carries information across chunks and feeds both the Transformer and the weight controller. See the [architecture](ARCHITECTURE.md) and [original design specification](ROOP_001_SPEC.md).

| Preset | Purpose | Parameters |
| --- | --- | ---: |
| [`140`](roop/roop_001/configs/roop_001_140.toml) | Main model | 140,089,428 |
| [`540`](roop/roop_001/configs/roop_001_540.toml) | Larger model | 538,386,516 |
| [`tiny`](roop/roop_001/configs/roop_001_tiny.toml) | Offline CPU smoke test | 62,246 |

## Install and run on CPU

From the repository root, use Python 3.11 or newer.

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e '.[test]'
python -m pytest -q
python -m roop.roop_001.evaluation counts --config 140
python -m roop.roop_001.train --config tiny --steps 12 --device cpu --output .runs/tiny.pt
python -m roop.roop_001.generate .runs/tiny.pt --prompt "A small" --max-new-tokens 16
```

To resume an interrupted run, use `python -m roop.roop_001.train --resume .runs/tiny.pt`. Set `--steps` to the full training target and `--stop-after` to end the initial run early while retaining the schedule. To start a new schedule from a completed checkpoint, use `--extend-to`. Keep external dataset paths and contents identical across a resumed run.

## Train and evaluate

```bash
python -m pip install -e '.[data,eval]'
python -m roop.roop_001.wikitext .runs/wikitext2
python -m roop.roop_001.data train-bpe --help
python -m roop.roop_001.train --help
python -m roop.roop_001.evaluation --help
```

The WikiText-2 downloader saves train and validation text and dataset provenance. BPE training uses the training split after filtering records shared with validation. Use a compatible [CUDA PyTorch build](https://pytorch.org/get-started/locally/) for the [540 single-GPU BF16 preset](roop/roop_001/configs/training_540.toml). The [Korean README](Readme.ko.md) includes complete commands for dataset preparation, 140 and 540 training, exact resume, and GPT-2 comparison.

## Recorded experiments

Roop 001 (140) reached a fixed validation loss of 6.4339 nats/token after 3,000 WikiText-2 CPU training steps and passed checkpoint reload verification. The [run record](results/wikitext2-cpu-3000/README.md) includes the loss curve, training logs, dataset metadata, and verification output. The 540 preset has been checked for parameter count and short CPU inference. CUDA training and its throughput and VRAM use have yet to be measured.

## License

[MIT](LICENSE)
