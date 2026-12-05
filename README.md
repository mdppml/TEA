# TEA: Targeted Edge-informed Attack

Official code for **[Accelerating Targeted Hard-Label Adversarial Attacks in Low-Query Black-Box Settings](https://doi.org/10.1109/SaTML68715.2026.00048)** (preprint: [arXiv 2505.16313](https://arxiv.org/abs/2505.16313)), by Arjhun Swaminathan and Mete Akgün, published in the proceedings of the 2026 IEEE Conference on Secure and Trustworthy Machine Learning (SaTML), pages 756 to 767, DOI [10.1109/SaTML68715.2026.00048](https://doi.org/10.1109/SaTML68715.2026.00048). TEA (Targeted Edge-informed Attack, IEEE SaTML 2026) is a targeted hard-label attack on image classifiers that uses the target image's edges and needs about seventy percent fewer queries in low-query settings. The attacker sees only the predicted label (the decision-based or label-only black-box setting), and TEA starts from the target image and perturbs it, guided by its edge map, towards the source image while the target label holds.

| | |
|---|---|
| Paper (IEEE Xplore) | https://doi.org/10.1109/SaTML68715.2026.00048 |
| Preprint (arXiv) | https://arxiv.org/abs/2505.16313 |
| Code archive (Zenodo, all versions) | https://doi.org/10.5281/zenodo.18744009 |
| Scope | Image classifiers, targeted attack, hard-label (decision-based) access |

## Related methods

TEA belongs to the family of decision-based attacks, which see only the top-1 label. The closest methods:

- **HSJA** (HopSkipJumpAttack; Chen, Jordan and Wainwright, IEEE S&P 2020) estimates the gradient direction at the decision boundary from label queries and walks along the boundary.
- **AHA** (Adaptive History-driven Attack; Li et al., ICCV 2021) reuses the history of past queries to choose better random perturbations.
- **CGBA and CGBA-H** (Curvature-aware Geometric Black-box Attack; Reza et al., ICCV 2023) search along a semicircular path on a restricted 2D plane; CGBA-H is the variant designed for targeted attacks, where the decision boundary is highly curved.

Where each is stronger: these geometry-based methods keep improving with a long query budget and remain the right choice when many thousands of queries are affordable. TEA targets the low-query regime: in the paper's ImageNet experiments on four models it reaches a given distance reduction with far fewer queries than HSJA, AHA, CGBA and CGBA-H below about one thousand queries. The two approaches combine: TEA's output is a closer starting image, so it can initialise a geometry-based attack such as HSJA or CGBA, which then refines it over a longer budget.

## Contents

* **ATTACK/**: Core implementation and a detailed Jupyter notebook tutorial (`ATTACK/tutorial.ipynb`).
* **ILSVRC2012\_val\_pairs/**: Five example image pairs from the ImageNet validation dataset used for the notebook tutorial.
* **dataset_mappings/**: .txt files specifying the source–target image pairs for each dataset, exactly matching the pairs used in the experiments reported in the paper.

## Citation

BibTeX for the published paper:

```bibtex
@inproceedings{swaminathan2026tea,
  title     = {Accelerating Targeted Hard-Label Adversarial Attacks in Low-Query Black-Box Settings},
  author    = {Swaminathan, Arjhun and Akg{\"u}n, Mete},
  booktitle = {2026 IEEE Conference on Secure and Trustworthy Machine Learning (SaTML)},
  pages     = {756--767},
  year      = {2026},
  publisher = {IEEE},
  doi       = {10.1109/SaTML68715.2026.00048},
  eprint    = {2505.16313},
  archivePrefix = {arXiv}
}
```

A `CITATION.cff` file in this repository gives the same reference in machine-readable form.

## License

This project is released under the MIT License. See [LICENSE](LICENSE) for details.

## Contact for Questions

