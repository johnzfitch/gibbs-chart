# Softmax Beyond the Simplex

Paper, verification code and Lean proofs for

> **Softmax Beyond the Simplex: Gibbs Charts and Polar Transport on Euclidean Jordan Algebras**
> John Zachary Fitch, Independent Researcher. December 2026 revision, 74 pages (first version September 2026).
> [![ORCID](https://img.shields.io/badge/ORCID-0009--0007--7953--1531-a6ce39?logo=orcid&logoColor=white)](https://orcid.org/0009-0007-7953-1531)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23589727.svg)](https://doi.org/10.5281/zenodo.23589727)

**DOI:** [10.5281/zenodo.23589727](https://doi.org/10.5281/zenodo.23589727) (all versions; resolves to the latest). Release `v1.2.0` is archived as [10.5281/zenodo.25731926](https://doi.org/10.5281/zenodo.25731926), and `v1.1.0` as [10.5281/zenodo.23589728](https://doi.org/10.5281/zenodo.23589728).

Softmax is the normalized exponential of the simplest Euclidean Jordan algebra, R^n. The paper
builds the same map on every Euclidean Jordan algebra, shows that ordinary softmax is the only
version with no frame directions, and works out what the extra directions carry: a Hessian
metric with logarithmic-mean weights, a Jacobian and the Monge-Ampere equation it sources, and
a polar transporter valued in Aut(J), which is F4 for the Albert algebra.

- Paper: [`gibbs-chart.pdf`](gibbs-chart.pdf), also at
  <https://johnzfitch.github.io/johnzfitch/papers/gibbs-chart.pdf>
- Source: [`gibbs-chart.tex`](gibbs-chart.tex), figures in [`figs/`](figs/)
- Lean proofs: [`lean/`](lean/README.md)

## Running the checks

```sh
python -m pip install -r requirements.txt
python verify_core_identities.py      # about 20 s
python verify_polar_extensions.py     # about 15 s
python verify_talgebra.py             # about 1 min, NumPy only
```

Both scripts build their carriers from scratch: octonions by Cayley-Dickson doubling, 3x3
octonionic Hermitian matrices for the Albert algebra, complex Hermitian and real symmetric
matrices, spin factors, and R^r. Nothing is imported from the paper. Every check prints the
claim next to the computed value, and the runs should end with `every check passed.` and
`all checks passed`.

Most checks are floating point (NumPy, SciPy); part of `verify_polar_extensions.py` uses exact
rational arithmetic. Residuals differ in their last digits between machines and BLAS builds,
and pass/fail does not. The two transcripts in this repo,
[`verification-core-identities.txt`](verification-core-identities.txt) and
[`verification-polar-extensions.txt`](verification-polar-extensions.txt), were produced on
2026-09-26 with Python 3.14.6, NumPy 2.5.3 and SciPy 1.18.1. The third,
[`verification-talgebra.txt`](verification-talgebra.txt), was produced on 2026-10-12 and
reproduced exactly on 2026-10-23 with Python 3.14.6 and NumPy 2.5.0 (the script fixes its seed).

The scripts check stated instances numerically. The proofs in the paper do not use them, and
passing them is a narrower claim than the paper being correct.

## What each script checks

Section headings in the output name the statement each block checks, numbered as in the
September 2026 revision of the paper. The October and December 2026 revisions keep every theorem,
proposition, corollary, lemma and section number those headings use; only equation numbers moved.

`verify_core_identities.py`

| sections | statement |
|---|---|
| 1 | Section 8: N > 0 does not characterize the cone |
| 2 | Lemma 6.1, Remark 6.1: cone orthogonality |
| 3 | Theorem 6.4, step 4: every column of a doubly stochastic M gives a positive weight |
| 4, 5 | Table 1: the quaternionic rank-two case and the spin-factor automorphism groups |
| 6, 8 | Proposition 9.21, Corollary 9.22: second variation over the whole frame tangent |
| 7, 19 | Corollary 7.12: the Jacobian, and the cofactor route to the pseudo-determinant |
| 9, 20 | Theorem 9.2, Lemma 9.10: the polar transporter and its rank-two derivative |
| 10, 11 | Proposition 9.3: the transporter on frame-sharing pairs and on matrix carriers |
| 12 | Proposition 9.9: the Jordan instrument is positive, unital and trace preserving |
| 13, 21, 25 | Proposition 9.13, Corollary 9.14: aligned keys and the spectral code |
| 14 | Theorem 7.10: the differential through coarse spectral projections |
| 15 | Proposition 7.7, Example 7.1: orbits on a reducible carrier |
| 16 | Proposition 7.9: equal spectra, different pairings |
| 17 | Proposition 3.3: direct-sum factorization of the chart |
| 18 | Corollary 6.7: zero-temperature limits |
| 22 | Remark 6.4: Bregman form of the Jordan relative entropy |
| 23, 24 | Theorem 9.11, Proposition 9.13: transporter injectivity and the effect frame |
| 26 | Lemma 9.20: the rank-two exchange |
| 27 | Proposition 9.5, Proposition A.1: radial and effect coordinates, the doubled cone |
| 28 | Corollary 5.2: barycentric calibration selects unit temperature |

`verify_polar_extensions.py`

| section | statement |
|---|---|
| 1 | Corollary 6.7: zero temperature selects exposed-face barycenters |
| 2 | Proposition 9.5: radial and effect coordinates |
| 3 | Proposition 9.9: the Jordan instrument and its adjoint |
| 4 | Theorem 9.15: exact additive moments for central-value routing |
| 5 | Corollary 9.22: the Albert rank formula |
| 6 | Proposition A.1: positive encoding of signed values |
| 7 | Proposition B.1: the classical readout as a tensor contraction |
| 8 | Corollary 7.13: the Gibbs Monge-Ampere equation |
| 9 | Corollary 7.15: the centered simplicial image and the Ehrhart value |
| 10 | Theorem 9.24: positive kernels from transported Peirce projections |
| 11 | Proposition 9.25: the cross-channel Gram kernel |

`verify_talgebra.py`

| check | statement |
|---|---|
| axioms 4, 5 and trace | Appendix C: Vinberg's T-algebra axioms for the Hermitian matrix algebras over R, C, H and O, with the diagonal products projected to R |
| naive row | Appendix C: without that projection the octonionic rank-3 case fails axiom 5 by an associator |
| (i)-(iii) | Appendix C: t t* lies in the Albert cone, interior elements factor as t t*, and the chart v v* gives primitive elements |

## Lean proofs

[`lean/`](lean/README.md) has machine-checked proofs, in Lean 4 with Mathlib. The library `GibbsChart` develops
the theory of Euclidean Jordan algebras that the paper uses, without a classification, and proves the numbered
results of the paper on it. [`lean/GibbsChart/README.md`](lean/GibbsChart/README.md) lists each result with its
Lean name and names the parts that are only quoted.

## Rebuilding the paper

The source uses my Etch & Sketch LaTeX kit (v2.5: `etch-math` and `etch-schematic`), which is
not public yet, so the PDF here is the reference copy. It builds with LuaLaTeX in two passes.

## Revisions

- December 2026 (v1.2.0): Section 9.10 answers the nonclassicality question that it left open. The
  new Proposition 9.26 shows that aligned keys of unequal weight on a non-simplicial simple carrier
  give statistics with no noncontextual model, and that sufficiently mixed keys admit one. The folder
  [`lean/`](lean/README.md) with machine-checked proofs is new. Also corrected: the account of where
  the rank-3 and rank-4 bounds on octonionic matrices come from in Vinberg's axioms, the triality
  relation used for the Albert algebra, the statement of the Barnum, Graydon and Wilce result on
  composites, and the claim about the equality case of Ehrhart's inequality. The proofs of
  Corollary 7.2, Proposition 9.3(c) and Corollary 9.22 say what is proved in Lean and what is quoted.
  Two references are added. The text is rewritten to be easier to read, and the paper has a statement
  on the use of AI. Every earlier theorem, proposition, corollary, lemma and section number is
  unchanged, and so are the scripts.
- October 2026 (v1.1.0): corrects the sign in the remark on the logit row as a chart, adds
  Remark "Why the carriers are Jordan", a remark on Vinberg's T-algebras, Section 9.10
  (composition across tokens and an open nonclassicality test), Appendix C with
  `verify_talgebra.py`, and eleven references.
- September 2026 (v1.0.0): first public version.

## History

I wrote these scripts in July 2026 to check each result before it went into the paper. For
this repository their section headings, docstrings and comments were rewritten to name the
statements they check in the September 2026 numbering. Only strings and comments changed; the
code is otherwise identical to the July versions (the syntax trees match once string literals
are blanked).

## Citing

See [`CITATION.cff`](CITATION.cff). Please cite the paper; cite this repository only when you
mean the code.

## License

Paper: CC BY 4.0. Code: MIT. See [`LICENSE`](LICENSE).
