# nanoGPT fork + MoE

This repo adds [MoE](https://arxiv.org/abs/1701.06538) to [nanoGPT](https://github.com/karpathy/nanoGPT) (reimplementation of GPT-2). Mixture-of-experts (MoE) enables the increase of model capacity via scaling of number of experts while limiting inferece flops since only the top-k experts per token are activated. This is one the main ingredients of newer LLMs (Llama...) compared to GPT2 and the original transformer architecture.

Trained on the toy Shakespeare dataset on CPU only. MoE achives better convergence and lower validation loss.

![validation_loss](assets/validation_loss.png)

## Setup

```
pip install torch numpy transformers datasets tiktoken wandb tqdm
```

Training on CPU on a small transformer (4 layers). To use MoE, set `--moe=True` (number of experts can be modified using `n_experts` and active experts using `moe_top_k`).

### Baseline
```
python train.py config/train_shakespeare_char.py --device=cpu --compile=False --eval_iters=40 --eval_interval=100 --log_interval=1 --block_size=64 --batch_size=12 --n_layer=4 --n_head=4 --n_embd=128 --max_iters=2000 --lr_decay_iters=2000 --dropout=0.0
```

### Baseline (+ MoE w/ 16 experts and 2 active experts)
```
python train.py config/train_shakespeare_char.py --device=cpu --compile=False --eval_iters=40 --eval_interval=100 --log_interval=1 --block_size=64 --batch_size=12 --n_layer=4 --n_head=4 --n_embd=128 --max_iters=2000 --lr_decay_iters=2000 --dropout=0.0 --moe=True --out_dir=out-shakespeare-char-moe

```


Train and validation losses are saved in `out-shakespeare-char/losses.csv` and `out-shakespeare-char-moe/losses.csv`.

## MoE

The $MLP(x)$ is replaced by $\sum_{e=1}^{E} \text{gate}_e * MLP_e(x)$, where $E$ is the total number of experts and only $K$ out of $E$ are non-zero.

The "soft" gate is positive for every expert and is simply $\text{gate}_\text{soft} = \text{softmax}(Wx)$, where W has shape ExD (D is the hidden dimension). The sparse gate is calculated from the soft gate affter we set all values not belonging to top-K to 0.

### Routing and Load balancing

We do not know before-hand which expert will be activated for each token, so to get the inference sparsity benefits we need a router + the distribution of expert use. To simplify things, we can add a load balancing loss to ensure each experts is used with the same probability.

## acknowledgements

[Karpathy](https://github.com/karpathy) for creating the nanoGPT repo.