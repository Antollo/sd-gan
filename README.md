<div align="center">
<h1>Self-Distilling Generative Adversarial Networks</h1>

Antoni Nowinowski · Krzysztof Krawiec

</div>

### [Project Page](https://antollo.github.io/sd-gan) | [Paper](https://arxiv.org/pdf/2605.08577) | [Hugging Face](https://huggingface.co/collections/Antollo/sd-gan-self-distilling-generative-adversarial-networks) | [BibTeX](#bibtex)

## Code and Resources

Source code for the evaluated GAN models is available as Git submodules in [`models/`](models/):

- Projected GAN
- StyleGAN2-ADA
- StyleNAT
- StyleGAN-XL

Resource availability:

- [x] Source code for the evaluated GAN frameworks.
- [x] Instructions for reproducing the experiments (see [`scripts/eval/README.md`](scripts/eval/README.md)).
- [x] Pretrained model weights for selected checkpoints.

### Getting Started

Clone this repository together with its submodules:

```bash
git clone --recurse-submodules https://github.com/Antollo/sd-gan.git
cd sd-gan
```

## BibTeX

If you use SD-GAN in your research, please use the following BibTeX entry.

```
@misc{nowinowski_self_distilling_2026,
    title = {Self-Distilling Generative Adversarial Networks},
    author = {Nowinowski, Antoni and Krawiec, Krzysztof},
    url = {http://arxiv.org/abs/2605.08577},
    doi = {10.48550/arXiv.2605.08577},
    year = {2026}
}
```
