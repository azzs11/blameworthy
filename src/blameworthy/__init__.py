"""Training-data attribution, graded against exact leave-one-out truth.

Modules: benchmark (dattri MNIST data and truth tables), grade (metrics,
bootstrap CIs, grading against the benchmark), lr_exact (closed-form influence
for softmax regression), detect (label-flip injection and suspicion scores),
tabular (converged logistic regression, Adult), methods (IF / TracIn / TRAK via
dattri), truth (leave-one-out sweeps), cli (`blameworthy flag`, `blameworthy grade`).
"""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("blameworthy")
except PackageNotFoundError:  # running from a source tree without install
    __version__ = "0+unknown"
