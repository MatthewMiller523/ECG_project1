# -*- coding: utf-8 -*-
#=============================

from pathlib import Path
import time
import csv

def o_write_0(status_var, cfg):
    
    outdir = Path('data')
    outdir.mkdir(exist_ok=True)

    unix_time = time.time()
    time_add = int(unix_time % int(1e5))    #number of digits of addendum is the exponent here e.g. 5
    short_name = cfg.meta['csv_name'] #I could do all this in one line
    filename = f"{short_name}{time_add}.csv"#but it's easier to read individually
    long_name = outdir / filename
    
    with open(long_name, mode = 'w', newline = '', encoding = 'utf-8') as f:
        status_var.to_csv(f, index=False)
        
def o_write_1(status_var, cfg, runtime):
    
    outdir = Path('data')
    outdir.mkdir(exist_ok=True)

    # Create the CSV filename once, then reuse it on later calls
    if not runtime.csv_long_name:
        unix_time = time.time()
        time_add = int(unix_time % int(1e5))
        short_name = cfg.meta['csv_name']
        filename = f'{short_name}{time_add}.csv'
        runtime.csv_long_name = outdir / filename

    long_name = runtime.csv_long_name

    # Optional column names
    columns = cfg.meta.get(
        'csv_columns',
        ['n_0','n_1','t_loss', 't_acc_label', 't_acc_exact', 'batch_count']
    )

    # Write header only if the file does not exist or is empty
    write_header = not long_name.exists() or long_name.stat().st_size == 0

    with open(long_name, mode='a', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)

        if write_header:
            writer.writerow(columns)

        writer.writerow(status_var)
        
def o_write_2(status_var, cfg, runtime):
    
    outdir = Path('data')
    outdir.mkdir(exist_ok=True)

    # Create the CSV filename once, then reuse it on later calls
    if not runtime.csv_long_name:
        unix_time = time.time()
        time_add = int(unix_time % int(1e5))
        short_name = cfg.meta['csv_name']
        filename = f'{short_name}{time_add}.csv'
        runtime.csv_long_name = outdir / filename

    long_name = runtime.csv_long_name

    # Optional column names
    columns = cfg.meta.get(
        'csv_columns',
        ['n_0','n_1','n_2','t_loss', 't_acc_label', 't_acc_exact']
    )

    # Write header only if the file does not exist or is empty
    write_header = not long_name.exists() or long_name.stat().st_size == 0

    with open(long_name, mode='a', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)

        if write_header:
            writer.writerow(columns)

        writer.writerow(status_var)


def o_write_3(status_var, cfg, runtime):
    """Append rows as in o_write_1, using one settings-based filename per run."""
    if not runtime.csv_long_name:
        outdir = Path('data')
        outdir.mkdir(exist_ok=True)
        model = cfg.model
        unix_time = time.time()
        time_add = int(unix_time % int(1e5))
        filename = (
            f"vp_{model['validation_patience']}_vf_{model['validation_frequency']}"
            f"_b{model['batch_size']}_{time_add}.csv"
        )
        runtime.csv_long_name = outdir / filename

    o_write_1(status_var, cfg, runtime)
