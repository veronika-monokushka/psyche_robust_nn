import torch

# Small numerical gradient checks should not launch a large CPU thread pool.
torch.set_num_threads(1)
