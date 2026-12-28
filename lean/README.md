# Lean proofs for *Softmax Beyond the Simplex*

Machine-checked proofs, in Lean 4.35.0 with Mathlib v4.35.0, for the paper in this repository. They were
written by Anthropic's Claude, through Claude Code, in December 2026.

| Library | What is proved |
|---|---|
| [`GibbsChart`](GibbsChart/README.md) | the theory of Euclidean Jordan algebras that the paper uses, and on it the numbered results of the paper, apart from the parts that its `README.md` lists |
| `EiconalAlgebra` | the Albert algebra as the Hermitian 3 × 3 matrices over the octonions, with the results it needs. These 26 files are a part of the Lean library for another paper of mine, *Eiconal Algebras in Dimension Twenty-Six*. Theorem numbers in their comments are those of that paper |

In each library `README.md` lists the results of the paper with their Lean names, says where the formal
statement differs from the paper, and names what is not formalized. `CORRESPONDENCE.md` prints the Lean
statements next to the paper's statements.

## Checking the proofs

Install [elan](https://github.com/leanprover/elan), which fetches the Lean version named in `lean-toolchain`. Then, in this folder:

```sh
lake exe cache get          # downloads the compiled Mathlib
lake build                  # checks every proof
lake env lean Axioms.lean   # fails if a theorem uses more than Lean's three standard axioms
```

There is no `sorry`, and no check is delegated to compiled code.

## License

MIT, like the other code in this repository. See [`LICENSE`](../LICENSE).
