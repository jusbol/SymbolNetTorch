# SymbolNetTorch

PyTorch port of [SymbolNet](https://github.com/hftsoi/symbolnet), the neural symbolic-regression framework by Ho Fung Tsoi et al. ([arXiv:2401.09949](https://arxiv.org/abs/2401.09949)).

## Installation

```
pip install git+https://github.com/jusbol/SymbolNetTorch
```

With torch < 2.3, also install numpy<2 (`pip install "numpy<2"`).

```python
import symbolnettorch
```

## Citation

If you use this code, please cite the SymbolNet paper:

H. F. Tsoi, V. Loncar, S. Dasu and P. Harris, *SymbolNet: neural symbolic regression with adaptive dynamic pruning for compression*, Mach. Learn.: Sci. Technol. 6 (2025) 015021, [arXiv:2401.09949](https://arxiv.org/abs/2401.09949).

If you use the PyTorch port, please also cite:

J. Bollhalder, F. Canelli, V. Guglielmi, R. O. Niemi, M. Pierini, C. Sun and F. Vaselli, *Distillation of a Normalising Flow into a Compact Symbolic Expression for Real-Time Anomaly Detection at the LHC Level-1 Trigger*, [arXiv:2611.30896](https://arxiv.org/abs/2611.30896).
