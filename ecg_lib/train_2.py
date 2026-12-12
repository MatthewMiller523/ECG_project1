# -*- coding: utf-8 -*-
#=============================
#reinforcement learning trainer
#for hp dependency issues
#train and val

import torch
import copy
import sys

import torch.nn as nn
import torch.optim as optim
import pandas as pd

from torch.utils.tensorboard import SummaryWriter
#from torch.utils.data import Dataset, DataLoader

from ecg_lib.models.rl_conv_0 import (
    conv_class_0 as cc_0,
    conv_class_1 as cc_1,
    conv_class_2 as cc_2,
    conv_class_3 as cc_3,       #late fusion (metadata insertion into ml stack after convolution/before fc1
    conv_class_4 as cc_4,
    deep_class_0 as dl_0,
    deep_class_1 as dl_1,
    deep_class_2 as dl_2,
    )

#gpu monitoring
import subprocess

def gpu_status():
    out = subprocess.check_output([
        "nvidia-smi",
        "--query-gpu=utilization.gpu,memory.used,memory.total",
        "--format=csv,noheader,nounits"
    ])
    print(out.decode().strip())

#training function
def m_train(train_loader, val_loader, cfg, rt_cfg, neurons):
    model = dl_2(
        input_size=rt_cfg.sample_length,
        num_classes = cfg.model['num_classes'],
        metadata_size = rt_cfg.md_features_number,
        neurons = neurons,
        )
    #============================================================

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device=device, dtype=torch.float32)

    #============================================================
    #loss and optimizer

    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr = cfg.model['initial_learn_rate'])

    if cfg.model['lr_scheduler']:
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer,
            step_size = cfg.model['step_size'],
            gamma = cfg.model['gamma']
            )

    #=============================================================
    #training loop

    val_flag = False    #val_flag starts false and goes true when the val condition hits
                        #i.e. when val_patience exceeds the val_count, switch val_flag to true
                        #can also do this directly, but that's harder to read
                        
    epoch_count = 0                    
    best_val_loss = float('inf')
    best_val_count = 0
    
    if cfg.meta['monitor_gpu']:
        #print(device)
        #print(torch.cuda.is_available())
        #print(torch.cuda.get_device_name(0))
        #torch.cuda.reset_peak_memory_stats()
        gpu_status()
        
    headers = ['epochs','train loss','validation count','val loss','best val loss']
    status_df = pd.DataFrame(columns=headers)
    status_count = 1
    
    batch = 0
    
    validation_frequency = min(
        cfg.model['validation_frequency'],
        len(train_loader)
    )
    
    for epoch in range(cfg.model['epochs']):
        if val_flag:    
            break
            
        model.train()
        running_loss=0.0
        train_samples = 0

        #training loop
        batch_count = 0
        
        for X_batch, Y_batch, Z_batch in train_loader:
            #print(X_batch.shape)
            #sys.exit('Error')


            X_batch = X_batch.to(device=device, dtype=torch.float32)
            Y_batch = Y_batch.to(device=device, dtype=torch.float32)
            Z_batch = Z_batch.to(device=device, dtype=torch.float32)
            #print(f"X_batch shape before model {X_batch.shape}")
            #print(f"Y_batch shape before model {Y_batch.shape}")
            #print(f"single observation shape from batch {X_batch[0].shape}")
            
            outputs = model(X_batch, Z_batch)
            loss = criterion(outputs, Y_batch)
            
            #print(outputs.shape)
            #print(Y_batch.shape)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            running_loss += loss.detach() * Y_batch.size(0)
            train_samples += Y_batch.size(0)
            
            batch_count += 1        #inelegant but easy to read
            batch += 1
            
            if batch_count % validation_frequency == 0:

                avg_loss = (running_loss / train_samples).item()
                
                #training stats to screen
                #print(f"Epochs {epoch + 1}/{cfg.model['epochs']}, Loss: {avg_loss:.4f}")
                #print(f"Iterations {len(train_loader)}")
                epoch_nums = [(epoch+1),avg_loss]     

                model.eval()
                val_loss = 0.0
                val_samples = 0

                with torch.inference_mode():
                    for X_batch, Y_batch, Z_batch in val_loader:
                        #print(X_batch.size)
                        #sys.exit('size')
                        
                        X_batch = X_batch.to(device=device, dtype=torch.float32)
                        Y_batch = Y_batch.to(device=device, dtype=torch.float32)
                        Z_batch = Z_batch.to(device=device, dtype=torch.float32)
                        
                        outputs = model(X_batch, Z_batch)
                        loss = criterion(outputs, Y_batch)

                        # Weight each batch mean by its actual recording count.
                        batch_size = X_batch.size(0)
                        val_loss += loss.detach() * batch_size
                        val_samples += batch_size

                if not val_samples:
                    raise ValueError("Validation loader yielded no samples")
                val_loss = (val_loss / val_samples).item()
                model.train()

                if best_val_loss > val_loss:        #e.g. we're getting better/we just hit a new best val
                    best_val_loss = val_loss
                    best_val_count = 0
                    #torch.save(model.state_dict(), 'best_model.pt')
                    best_model = copy.deepcopy(model.state_dict())
                else:                           #e.g. we're not getting better/previous val was better
                    best_val_count += 1

                #validation stats to screen
                #print(f"Validation Count {best_val_count}/{cfg.model['validation_patience']}, Val Loss: {val_loss:.4f}, Best Val Loss: {best_val_loss:.4f}")
                val_numbs = [best_val_count, val_loss, best_val_loss]
                
                #status_nums = epoch_nums + val_numbs
                status_df.loc[len(status_df)] = epoch_nums + val_numbs
                
                if cfg.meta['monitor_gpu']:
                    print("Utilization %, Memory Used, Memory Total")
                    gpu_status()
                
                status_count += 1
                
                if best_val_count >= cfg.model['validation_patience']:    #val patience test
                    val_flag = True
                    break

    model.load_state_dict(best_model)
    return model, status_df, batch