import torch

# Fixed, small thread count: results don't depend on the machine's core count,
# and the suite doesn't fight other CPU-heavy work for threads.
torch.set_num_threads(2)
