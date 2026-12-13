# -*- coding: utf-8 -*-
'''
r_main.py
@author: Matthew Miller

Reinforcement learning to learn ideal layer geometry

working version
main.py is stable version
'''
#=======================================
#Working and already fixed
#=======================================
from ecg_lib.read_config_0 import Config
from ecg_lib.load_data_1 import load_data_0 as ld
from ecg_lib.fold_func_1 import fold_1 as fold      #old ~fold_func_0 import fold_0 as fold
from ecg_lib.preprocessing_3 import preprocessing_func_2 as ppm
from ecg_lib.train_2 import m_train as mtrain
from ecg_lib.model_test_2 import m_test_1 as mtest
from ecg_lib.output_write_1 import o_write_3 as o_write
from ecg_lib.runtime_config import runtime_config_class as rcc
from ecg_lib.reproducibility_func_0 import repro

import sys
import gc
import torch
import time

start_time = time.time()
#def main():

cfg = Config()
runtime = rcc()

#set reproducibility - useful for material to publish, not necessary for general testing - pulls from settings.toml
repro(cfg)

torch.set_float32_matmul_precision(cfg.general['precision'])

#load data
data, truth = ld(cfg)
fold_data, runtime = fold(data, truth, cfg, runtime)

#preprocessing
train_loader, val_loader, test_loader = ppm(fold_data, cfg, runtime)

#RL/training loop
neurons = {}
for num_tests in range(30):
    for n_0 in range(256, 7, -8):         #range(256, 7, -8):
        for n_1 in range(256, 7, -8):     #range (256, 7, -8):
            neurons['n_0']=n_0
            neurons['n_1']=n_1
            print(f"n_0, {n_0}, n_1, {n_1}, num_tests, {num_tests}")
            #print(f"n_0, {n_0}, num_tests, {num_tests}")

            #train model
            t_model, q, batch_count = mtrain(train_loader, val_loader, cfg, runtime, neurons)

            #test model
            #t_loss, t_acc_label, t_acc_exact = mtest(test_loader, t_model)
            status_var = mtest(test_loader, t_model)
            
            #save variables to something useful
            status_var = (n_0,n_1) + status_var + (batch_count,)       #two hidden layers
            #status_var = (n_0,) + status_var + (batch_count,)            #one hidden layer
            #status_var = status_var + batch_count
            
            if cfg.meta['output_csv']:
                o_write(status_var, cfg, runtime)
                
            del t_model, status_var
            #gc.collect()
            #torch.cuda.empty_cache()

end_time = time.time()

elapsed_time = end_time - start_time
print(f"Elapsed Time: {elapsed_time} s")

#if __name__== '__main__':
#    dbg = main()        #dbg is all debugging (dbg) variables