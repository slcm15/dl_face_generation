# Human Face Generation with GANs: DCGAN vs. WGAN-GP on CelebA

Deep Learning course project (Project 6.2 – *Human Face Generation*).

This project trains and compares two generative adversarial networks (GANs) that generate realistic 64×64 human faces:

- **DCGAN** (Radford et al., 2016), the baseline, adapted from the TensorFlow tutorial *Deep Convolutional GAN*;
- **WGAN-GP** (Gulrajani et al., 2017), the main model: the Wasserstein distance with a gradient penalty.

Beyond the two models, the project includes:

- evaluation with the **FID** (Fréchet Inception Distance);
- **latent-space interpolation** (lerp vs. slerp), Extension 1;
- **attribute arithmetic** (adding a smile), Extension 2;
- an **entanglement analysis** between smile and gender, with a correction by orthogonal projection.

**Colab notebook:** `<https://colab.research.google.com/drive/1RbQ4PYqRsyijfi3-G7kssAFfnW2ZqaS9>`
**Technical report (IEEE format, PDF):** `report/` · **Presentation (15 min):** `presentation/`

---

## Main results

### Generation quality (FID on 5,000 images, lower is better)

| Model | Epochs | Generator updates | Training time | FID ↓ |
|---|---|---|---|---|
| Real vs. real (lower bound) | – | – | – | 4.68 |
| DCGAN | 10 | 15,820 | ≈ 0.9 h | 36.73 |
| WGAN-GP | 20 | 6,320 | ≈ 2.2 h | 44.77 |
| WGAN-GP | 25 | 7,900 | ≈ 2.8 h | 42.53 |
| WGAN-GP | 30 | 9,480 | ≈ 3.3 h | 32.42 |
| **WGAN-GP** | **35** | **11,060** | **≈ 3.9 h** | **30.58** |

- WGAN-GP reaches a better FID with fewer generator updates, but at a higher time cost: each generator update comes with 5 critic updates and the gradient-penalty computation.
- The Wasserstein estimate decreases almost monotonically, from ≈ 6.6 to ≈ 2.1, alongside the FID. The DCGAN BCE losses oscillate with no relation to image quality.

### Extension 1: latent-space interpolation

- Linear interpolation (lerp) reduces the latent-vector norm from ≈ 8.9 to ≈ 6.4 at the middle of the path. There the generator receives vectors from a region it never saw during training, and the images come out washed out, with low contrast.
- Spherical interpolation (slerp) preserves the norm and produces sharper intermediate faces.

### Extension 2: attribute arithmetic (the "smile" vector)

- A smile classifier was trained on CelebA: 92.0% accuracy and 0.978 AUC on the official test split.
- The classifier labels 10,000 generated faces. The smile vector is the mean latent vector of the smiling faces minus that of the non-smiling ones.

| Model | P(smile) α = −2 | α = 0 | α = +2 | Faces that change class (α = ±2) |
|---|---|---|---|---|
| WGAN-GP | 0.011 | 0.448 | 1.000 | 100% |
| DCGAN | 0.006 | 0.421 | 0.999 | 100% |

### Smile–gender entanglement and orthogonal correction

- A gender classifier ("Male") was trained: 96.2% test accuracy.
- The smile vector also changes perceived gender: cos(v_smile, v_gender) = −0.21 for WGAN-GP and −0.13 for DCGAN.
- Orthogonal projection reduces the gender side effect by 65–72% and keeps smile control intact.

| Model | Vector | P(male) α = 0 | P(male) α = +2 |
|---|---|---|---|
| WGAN-GP | original | 0.398 | 0.100 |
| WGAN-GP | orthogonal | 0.398 | 0.294 |
| DCGAN | original | 0.455 | 0.241 |
| DCGAN | orthogonal | 0.455 | 0.396 |

### Figures

| | |
|---|---|
| ![DCGAN vs WGAN-GP](figures/compare_dcgan_wgan.png) | ![FID](figures/fid_curve.png) |
| ![W distance](figures/w_curve.png) | ![DCGAN loss](figures/loss_curve.png) |
| ![Interpolation](figures/interp_WGAN-GP.png) | ![Smile](figures/smile_arithmetic_wgan.png) |

![Morphing](figures/morph_wgan.gif)

---

## Dataset

**CelebFaces Attributes (CelebA)**: 202,599 aligned face images, each with 40 binary attributes.

- Source: [Kaggle – jessicali9530/celeba-dataset](https://www.kaggle.com/datasets/jessicali9530/celeba-dataset)
- Original paper: Liu et al., *Deep Learning Face Attributes in the Wild*, ICCV 2015.
- Pre-processing: central 140×140 crop, resized to 64×64 (antialiased), scaled to [−1, 1].
- The attribute classifiers use the official train/val/test split from `list_eval_partition.csv`.

The dataset is not included in the repository; the notebook downloads it automatically with `kagglehub`.

---

## Repository structure

```
├── dl_face_generation.ipynb   # the complete notebook (Colab)
├── README.md
├── figures/                   # figures from the report
├── results/                   # CSVs: FID, training logs, attribute results, hyper-parameters
├── report/                    # technical report (PDF)
└── presentation/              # presentation (PPTX/PDF)
```

---

## How to reproduce the results

### Requirements

- Google Colab with an **NVIDIA T4** GPU (*Runtime → Change runtime type → T4 GPU*)
- TensorFlow 2.21 (Keras 3), NumPy, pandas, SciPy, matplotlib, imageio, kagglehub (all preinstalled on Colab except `kagglehub`, which the notebook installs)
- About 13 GB of RAM and 3 GB of Google Drive space for checkpoints
- Fixed global seed: `42`

### Steps

1. Open the notebook in Colab and select the T4 GPU.
2. **Setup**, run at every new session:
   - **Cell 1**: imports, seed, GPU check;
   - **Cell 2**: CelebA download;
   - **Cells 3, 3b**: list of image files;
   - **Cell 6**: Google Drive mount. All results are saved to `MyDrive/dl-face-generation/`;
   - **Cell 7**: data pipeline;
   - **Cell 8**: generator and discriminator architectures.
3. **DCGAN**: cells 9–11, about 55 minutes (the first epoch is slower because it builds the cache).
4. **WGAN-GP**: cells 12–14 (20 epochs), then cells 20a and 20 (continuation to 35 epochs, with FID every 5 epochs). About 4 hours in total.
5. **FID**: cells 16–18.
6. **Extension 1 (interpolation)**: cell 19.
7. **Extension 2 (attributes)**: cell 20b (loads WGAN-GP), then cells 21–25.
8. **Final figures and tables**: cell 26.

Every training loop saves a checkpoint to Google Drive after each epoch. If the Colab session is interrupted, rerun the setup (step 2) and the training cell: it prints `Reluat de la epoca X` ("resumed from epoch X") and continues from there.

### Hyper-parameters

| Hyper-parameter | DCGAN | WGAN-GP |
|---|---|---|
| Latent dimension | 100, N(0, I) | 100, N(0, I) |
| Batch size | 128 | 128 |
| Generator | DCGAN, 3.6 M parameters, BN + ReLU, tanh | identical |
| Discriminator / critic | 4 stride-2 convs, BatchNorm, LeakyReLU 0.2 | 4 stride-2 convs, LayerNorm, LeakyReLU 0.2 |
| Loss | BCE (non-saturating) | Wasserstein + GP, λ = 10 |
| Optimiser | Adam, lr 2e-4, β = (0.5, 0.999) | Adam, lr 1e-4, β = (0.0, 0.9) |
| D/critic steps per G step | 1 | 5 |
| Epochs | 10 | 35 |
| FID | InceptionV3 (pool 2048), 5,000 real vs. 5,000 generated | same |

The attribute classifiers (smile, gender) have 4 Conv-BN-MaxPool blocks (32 → 256 filters) and are trained with Adam (lr 1e-3) on 60,000 training images, batch 256, for 5 epochs (smile) and 3 epochs (gender).

---

## Starting code and original contributions

The code starts from the TensorFlow tutorial [Deep Convolutional Generative Adversarial Network](https://www.tensorflow.org/tutorials/generative/dcgan), which uses MNIST.

Original contributions:

- adaptation to 64×64 colour CelebA: `tf.data` pipeline with caching, full-scale DCGAN architectures, Radford et al. hyper-parameters;
- WGAN-GP implementation: LayerNorm critic, gradient penalty, n_critic = 5 training;
- checkpoints with automatic resume, CSV logs, fixed noise for comparisons;
- FID evaluation with a real-vs-real reference;
- lerp/slerp interpolation with an analysis of the latent norm;
- classifier-guided attribute arithmetic with quantitative evaluation;
- smile–gender entanglement analysis and correction by orthogonal projection.

---

## Limitations

- Low resolution (64×64).
- FID computed on 5,000 images instead of 50,000, so values are slightly higher than those reported in the literature.
- Unequal training budgets: DCGAN had 10 epochs, WGAN-GP 35.
- The same classifier was used both to build and to evaluate the smile vector.
- The DDPM diffusion model (Extension 3) is left as future work.

**Ethical note:** face-generation models can be misused, for example for deepfakes. This project is for educational purposes only.

---

## References

The numbering below is specific to this README. The technical report contains the full list of 25 references.

1. I. Goodfellow et al. *Generative Adversarial Nets*. NeurIPS, 2014. https://arxiv.org/abs/1406.2661
2. A. Radford, L. Metz, S. Chintala. *Unsupervised Representation Learning with Deep Convolutional Generative Adversarial Networks*. ICLR, 2016. https://arxiv.org/abs/1511.06434
3. M. Arjovsky, S. Chintala, L. Bottou. *Wasserstein Generative Adversarial Networks*. ICML, 2017. https://arxiv.org/abs/1701.07875
4. I. Gulrajani et al. *Improved Training of Wasserstein GANs*. NeurIPS, 2017. https://arxiv.org/abs/1704.00028
5. M. Heusel et al. *GANs Trained by a Two Time-Scale Update Rule Converge to a Local Nash Equilibrium*. NeurIPS, 2017. https://arxiv.org/abs/1706.08500
6. M. J. Chong, D. Forsyth. *Effectively Unbiased FID and Inception Score and Where to Find Them*. CVPR, 2020. https://doi.org/10.1109/CVPR42600.2020.00611
7. T. White. *Sampling Generative Networks*. arXiv:1609.04468, 2016. https://arxiv.org/abs/1609.04468
8. Y. Shen et al. *Interpreting the Latent Space of GANs for Semantic Face Editing* (InterFaceGAN). CVPR, 2020. https://doi.org/10.1109/CVPR42600.2020.00926
9. Z. Liu et al. *Deep Learning Face Attributes in the Wild*. ICCV, 2015. https://doi.org/10.1109/ICCV.2015.425
10. M. Lucic et al. *Are GANs Created Equal? A Large-Scale Study*. NeurIPS, 2018. https://arxiv.org/abs/1711.10337
11. J. Ho, A. Jain, P. Abbeel. *Denoising Diffusion Probabilistic Models*. NeurIPS, 2020. https://arxiv.org/abs/2006.11239
12. TensorFlow. *Deep Convolutional Generative Adversarial Network* (tutorial, starting code). https://www.tensorflow.org/tutorials/generative/dcgan
13. J. Li. *CelebFaces Attributes (CelebA) Dataset*. Kaggle, 2018. https://www.kaggle.com/datasets/jessicali9530/celeba-dataset

---

**Author:** Larisa-Cristina-Maria Sîrbu · Faculty of Automation, Computers and Electronics, University of Craiova · sirbu.larisa.k9v@student.ucv.ro

Deep Learning course, Prof. Costin Bădică, 2026
