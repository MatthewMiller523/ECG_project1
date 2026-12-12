# -*- coding: utf-8 -*-
"""
Created on Sat Dec 12 15:17:00 2026
@author: Matthew Miller

control reproducibility for testing purposes. Turn off for large numbers of statistically random tests. Switch is in settings.toml
"""

import random
import numpy as np
import torch

def repro(cfg): 

    if cfg.general['reproducibility']:

        random.seed(cfg.general['r_seed'])
        np.random.seed(cfg.general['np_r_seed'])
        torch.manual_seed(cfg.general['torch_seed'])
