import comet_ml

# TODO: ENTER YOUR API KEY HERE!! instructions above
COMET_API_KEY = ""
assert COMET_API_KEY != "", "Please insert your Comet API Key"

import mitdeeplearning as mdl
import os
import random
import IPython
import functools
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm
from pathlib import Path

# Import torch
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import torch.backends.cudnn as cudnn

if torch.cuda.is_available():
    device = torch.device("cuda")
    cudnn.benchmark = True
else:
  raise ValueError("GPU is not available. Change Colab runtime.")