# idle-qubit-vgp

Verification programs for the paper

> A. Karakashian and I. Hen, *What idle qubits can and cannot do for the sign problem:
> Clifford bases with vanishing geometric phase in enlarged spaces*.

The paper shows that appending qubits on which a Hamiltonian acts as the identity can
make it sign-problem-free (vanishing geometric phase, VGP) in a Clifford basis of the
enlarged space although no Clifford basis of the original space has VGP. The programs
here reproduce every number quoted in the paper. This repository contains code and
program outputs only.

## Programs

| File | What it checks |
| --- | --- |
| `verify_v34.py` | Five-qubit example: builds the Hamiltonian and its extension by one idle qubit, verifies the diagonal unitary certifying VGP of the assisted basis, the component structure of its support graph (six hexagons, four trees, twelve isolated vertices), and finds a frustrated triangle in each of the 75,735 unassisted Clifford bases. |
| `check_geometry_v34.py` | Enumerates the Lagrangian subspaces for one to four spins (3, 15, 135, 2295) and confirms that every ordered pair has a common complement. |
| `full_v35.cpp` | Two-local six-qubit example: exhaustive test of all 4,922,775 Clifford bases in exact 64-bit integer arithmetic (frustrated triangle in 4,922,685, frustrated square in the remaining 90). |
| `direct_v35.py` | Two-local example: independent test after the analytical reduction (200 flip spaces, 2,391 bases examined explicitly), and the diagonal unitary certifying VGP of the assisted basis. |
| `sectors_v59.py` | Reduced label graphs and cycle spaces of both examples, the sector table of the paper, and the counterexample diag(X, Y, Z, I). Imports `verify_v34` and `direct_v35`. |
| `independent_five_qubit_v1.py` | Written independently of the above: numerical diagonalization of the generators of each basis and phase propagation over the whole support graph, for the five-qubit example. |
| `independent_two_local_v1.py` | The same independent method for the two-local example (assisted basis, sector table, and the 2,391 bases that survive the reduction). |

The transcripts of the runs reported in the paper are in `outputs/`.

## Running

Python 3.10 or later with NumPy, and a C++17 compiler. Run Python without `-O`,
since the programs rely on assertions.

```
python3 check_geometry_v34.py
python3 verify_v34.py
python3 direct_v35.py
python3 sectors_v59.py
c++ -O3 -std=c++17 full_v35.cpp -o full && ./full
python3 independent_five_qubit_v1.py
python3 independent_two_local_v1.py
```

Each of the first five commands should reproduce the corresponding file in `outputs/`
exactly. The longest run takes a few minutes on a laptop.

## License

MIT, see `LICENSE`.
