# -*- coding: utf-8 -*-
"""
Created on Sat Apr 11 14:46:24 2026

@author: Matthew Miller

#fp
"""
#general first
import torch
import numpy as np

from torch.utils.data import Dataset, DataLoader

from sklearn.preprocessing import StandardScaler as StanScal
from sklearn.preprocessing import MultiLabelBinarizer

#mine second
from .ECG_Dataset_1 import ECG_Dataset, ECG_md_Dataset, ECGLoader

#====================================================
#junk

def md_shape_array_1(inputs, runtime):       #shapes the inputs into a tensor for the CNN
    num_samples = shape(inputs)
    num_features = runtime.md_features_number

    out = np.zeros((num_samples, num_features), dtype=np.float32)

    for sample_index in range(num_samples):
        
        col_sample = inputs[sample_index]
        col_sample = col_sample.fillna(col_sample.median())
        
        out[sample_index, 0, :] = col_sample
            #inputs[sample_index]

    print(f"out.shape {out[0,0].shape}")
    return out
#=======================================================

def d_average_slice_0(inputs):
    
#inputs = data[0][0]
    
    len_streams, num_streams = inputs.shape
    out_primitive=np.zeros((1, len_streams), dtype=np.float32)
    
    for sample in range(len_streams):
        out_primitive[0,sample] = inputs[sample,:].sum()/num_streams
        
    return out_primitive    
    
def d_average_array_0(inputs, cfg):
    num_samples = len(inputs)
    out = np.zeros((num_samples, 1, 1000, cfg.data['num_leads']), dtype=np.float32)
    #print(f"out.shape {out.shape}")
    #print(f"len(inputs) {len(inputs)}")
    #print(f"type(inputs) {type(inputs)}")
    #print(f"len(inputs[0]) {len(inputs[0])}")
    #print(f"type(inputs[0]) {type(inputs[0])}")
    #print(f"inputs[0][0].shape {inputs[0][0].shape}")

    for sample_index in range(num_samples):
        for lead_index in range(cfg.data['num_leads']):
            out[sample_index, 0] = inputs[sample_index][0][lead_index]

    #print(f"out.shape {out[0,0].shape}")
    return out

def preprocessing_func_0(inputs, cfg):
    #unpack inputs
    X_train = inputs['X_train']
    X_val = inputs['X_val']
    X_test = inputs['X_test']
    Y_train = inputs['Y_train']
    Y_val = inputs['Y_val']
    Y_test = inputs['Y_test']

    #============================

    X_train_0 = d_average_array_0(X_train, cfg)
    X_val_0 = d_average_array_0(X_val, cfg)
    X_test_0 = d_average_array_0(X_test, cfg)

    X_train_1 = torch.from_numpy(X_train_0)
    X_val_1 = torch.from_numpy(X_val_0)
    X_test_1 = torch.from_numpy(X_test_0)

    train_dataset = ECG_Dataset(X_train_1, Y_train)
    val_dataset = ECG_Dataset(X_val_1, Y_val)
    test_dataset = ECG_Dataset(X_test_1, Y_test)
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.model['batch_size'],
        shuffle=True,
        num_workers=cfg.model['num_workers']
        )

    val_loader = DataLoader(
        val_dataset,
        batch_size=cfg.model['batch_size'],
        shuffle=True,
        num_workers=cfg.model['num_workers']
        )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=cfg.model['batch_size'],
        shuffle=True,
        num_workers=cfg.model['num_workers']
        )
    
    return train_loader, val_loader, test_loader
    
#============================================================
#============================================================    


def d_shape_array_1(inputs, cfg):       #shapes the inputs into a tensor for the CNN
    num_samples = len(inputs)
    num_leads = cfg.data['num_leads']
    sample_width = 10 * cfg.data['sampling_rate']
    
    out = np.zeros((num_samples, 1, sample_width, num_leads), dtype=np.float32)
    
    #print(f"out.shape {out.shape}")
    #print(f"len(inputs) {len(inputs)}")
    #print(f"type(inputs) {type(inputs)}")
    #print(f"len(inputs[0]) {len(inputs[0])}")
    #print(f"type(inputs[0]) {type(inputs[0])}")
    #print(f"inputs[0][0].shape {inputs[0][0].shape}")

    for sample_index in range(num_samples):
        out[sample_index, 0, :, :] = \
            inputs[sample_index][0]

    #print(f"out.shape {out[0,0].shape}")
    return out

#z-score normilization 
def norm_func_0(inputs, runtime):
    """Standardize each lead using only the training split's statistics."""
    train = inputs['train']
    val = inputs['val']
    test = inputs['test']
    if train.ndim != 4 or train.shape[1] != 1 or train.shape[-1] == 0:
        raise ValueError("Expected ECG arrays shaped (records, 1, samples, leads)")
    if val.shape[1:] != train.shape[1:] or test.shape[1:] != train.shape[1:]:
        raise ValueError("ECG dimensions must match across all splits")

    train_norm = np.empty_like(train, dtype=np.float32)
    val_norm = np.empty_like(val, dtype=np.float32)
    test_norm = np.empty_like(test, dtype=np.float32)

    for lead_index in range(train.shape[-1]):
        scaler = StanScal()
        
        train_norm[:, 0, :, lead_index] = scaler.fit_transform(train[:, 0, :, lead_index])
        val_norm[:, 0, :, lead_index] = scaler.transform(val[:, 0, :, lead_index])
        test_norm[:, 0, :, lead_index] = scaler.transform(test[:, 0, :, lead_index])

    return {
        'train_norm': train_norm,
        'val_norm': val_norm,
        'test_norm': test_norm,
    }


def md_shape_array_2(inputs, runtime):

    out = inputs.to_numpy(dtype=np.float32)

    runtime.md_features_number = out.shape[1]

    return out
    
def norm_func_1(inputs, runtime):
    """Fit one mean and standard deviation per lead across training records and time."""
    train = inputs['train']
    if train.ndim != 4 or train.shape[1] != 1 or train.shape[-1] == 0:
        raise ValueError("Expected ECG arrays shaped (records, 1, samples, leads)")

    # Keep leads as columns and combine records and time into rows.
    num_leads = train.shape[-1]
    scaler = StanScal()
    scaler.fit(train.reshape(-1, num_leads))

    normalized = {}
    for split in ('train', 'val', 'test'):
        signals = inputs[split]
        if signals.shape[1:] != train.shape[1:]:
            raise ValueError("ECG dimensions must match across all splits")
        values = scaler.transform(signals.reshape(-1, num_leads))
        normalized[split + '_norm'] = values.reshape(signals.shape).astype(np.float32, copy=False)
    return normalized


def preprocessing_func_1(inputs, cfg, runtime):
    """Standardize each time position within each lead separately."""
    return _prepare_loaders(inputs, cfg, runtime, norm_func_0)


def preprocessing_func_2(inputs, cfg, runtime):
    """Standardize each lead using training statistics shared across time."""
    return _prepare_loaders(inputs, cfg, runtime, norm_func_1)


def _prepare_loaders(inputs, cfg, runtime, normalize):
    #unpack inputs
    X_train = inputs['X_train']
    X_val = inputs['X_val']
    X_test = inputs['X_test']
    Y_train = inputs['Y_train']
    Y_val = inputs['Y_val']
    Y_test = inputs['Y_test']
    md_train = inputs['md_train']
    md_val = inputs['md_val']
    md_test = inputs['md_test']
    #============================

    X_train_0 = d_shape_array_1(X_train, cfg)
    X_val_0 = d_shape_array_1(X_val, cfg)
    X_test_0 = d_shape_array_1(X_test, cfg)

    runtime.num_train = X_train_0.shape[0]
    runtime.num_val = X_val_0.shape[0]
    runtime.num_test = X_test_0.shape[0]

    md_train_0 = md_shape_array_2(md_train, runtime)
    md_val_0 = md_shape_array_2(md_val, runtime)
    md_test_0 = md_shape_array_2(md_test, runtime)

    # Keep float32 arrays in NumPy until the dataset wraps them as tensors.
    X_to_norm = {
        'train': X_train_0,
        'val': X_val_0,
        'test': X_test_0,
    }
    X_norm = normalize(X_to_norm, runtime)
    
    X_train_norm = X_norm['train_norm']
    X_val_norm = X_norm['val_norm']
    X_test_norm = X_norm['test_norm']


    #normalization for metadata    
    scaler_md = StanScal()
    md_train_norm = scaler_md.fit_transform(md_train_0)
    md_val_norm = scaler_md.transform(md_val_0)
    md_test_norm = scaler_md.transform(md_test_0)

    #store this because it might be useful later
    runtime.md_mean = scaler_md.mean_.astype(np.float32)
    runtime.md_sigma = scaler_md.scale_.astype(np.float32)

    mlb = MultiLabelBinarizer()
    
    Y_train_0 = mlb.fit_transform(Y_train).astype(np.float32)
    Y_val_0 = mlb.transform(Y_val).astype(np.float32)
    Y_test_0 = mlb.transform(Y_test).astype(np.float32)
    
    runtime.label_classes = mlb.classes_
    runtime.num_classes = len(mlb.classes_)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    batch_size = cfg.model['batch_size']
    train_dataset = ECG_md_Dataset(X_train_norm, Y_train_0, md_train_norm, device)
    val_dataset = ECG_md_Dataset(X_val_norm, Y_val_0, md_val_norm, device)
    test_dataset = ECG_md_Dataset(X_test_norm, Y_test_0, md_test_norm, device)

    return (
        ECGLoader(train_dataset, batch_size, shuffle=True),
        ECGLoader(val_dataset, batch_size),
        ECGLoader(test_dataset, batch_size),
    )
