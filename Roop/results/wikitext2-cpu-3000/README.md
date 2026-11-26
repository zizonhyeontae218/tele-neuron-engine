# WikiText-2 CPU training results

TeleNeuron Roop 001 (140) ran for 3,000 optimizer steps on CPU FP32 with batch size 1 and sequence length 256. The run processed 768,000 target tokens. The AdamW state and sampler continued across the 35- and 105-step checkpoints. Each continuation started a new warmup and cosine phase.

Fixed validation loss decreased from 10.6196 at initialization and 7.7057 at step 105 to 6.4339 at step 3,000. Reloading the final checkpoint reproduced the same loss on four fixed validation batches.

![Fixed validation loss](validation-loss.png)

[Training metrics](training.jsonl) · [Checkpoint verification](verification.json) · [Dataset provenance](dataset.json)
