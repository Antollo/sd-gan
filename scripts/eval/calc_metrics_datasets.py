# Copyright (c) 2021, NVIDIA CORPORATION & AFFILIATES.  All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.

"""Calculate quality metrics between two datasets."""

import os
import click
import json
import tempfile
import copy
import torch
import numpy as np
import scipy.linalg

import dnnlib
from metrics import metric_main
from metrics import metric_utils
from metrics import precision_recall
from torch_utils import training_stats
from torch_utils import custom_ops
from torch_utils import misc
from torch_utils.ops import conv2d_gradfix

#----------------------------------------------------------------------------

def compute_fid_datasets(opts, dataset_kwargs1, dataset_kwargs2, sfid=False, rfid=False):
    opts = copy.deepcopy(opts)
    detector_url = 'https://api.ngc.nvidia.com/v2/models/nvidia/research/stylegan3/versions/1/files/metrics/inception-2015-12-05.pkl'
    detector_kwargs = dict(return_features=True)
    if rfid:
        detector_url = 'https://s3.eu-central-1.amazonaws.com/avg-projects/stylegan_xl/feature_networks/inception_rand_full.pkl'
        detector_kwargs = {}

    opts.dataset_kwargs = dataset_kwargs1
    mu_real, sigma_real = metric_utils.compute_feature_stats_for_dataset(
        opts=opts, detector_url=detector_url, detector_kwargs=detector_kwargs,
        rel_lo=0, rel_hi=0, capture_mean_cov=True, max_items=None, sfid=sfid, rfid=rfid).get_mean_cov()

    opts.dataset_kwargs = dataset_kwargs2
    mu_gen, sigma_gen = metric_utils.compute_feature_stats_for_dataset(
        opts=opts, detector_url=detector_url, detector_kwargs=detector_kwargs,
        rel_lo=0, rel_hi=1, capture_mean_cov=True, max_items=None, sfid=sfid, rfid=rfid).get_mean_cov()

    if opts.rank != 0:
        return float('nan')

    m = np.square(mu_gen - mu_real).sum()
    s, _ = scipy.linalg.sqrtm(np.dot(sigma_gen, sigma_real), disp=False)
    fid = np.real(m + np.trace(sigma_gen + sigma_real - s * 2))
    return float(fid)

#----------------------------------------------------------------------------

def compute_pr_datasets(opts, dataset_kwargs1, dataset_kwargs2, nhood_size=3, row_batch_size=10000, col_batch_size=10000):
    opts = copy.deepcopy(opts)
    detector_url = 'https://api.ngc.nvidia.com/v2/models/nvidia/research/stylegan3/versions/1/files/metrics/vgg16.pkl'
    detector_kwargs = dict(return_features=True)

    opts.dataset_kwargs = dataset_kwargs1
    real_features = metric_utils.compute_feature_stats_for_dataset(
        opts=opts, detector_url=detector_url, detector_kwargs=detector_kwargs,
        rel_lo=0, rel_hi=0, capture_all=True, max_items=None).get_all_torch().to(torch.float16).to(opts.device)

    opts.dataset_kwargs = dataset_kwargs2
    gen_features = metric_utils.compute_feature_stats_for_dataset(
        opts=opts, detector_url=detector_url, detector_kwargs=detector_kwargs,
        rel_lo=0, rel_hi=1, capture_all=True, max_items=None).get_all_torch().to(torch.float16).to(opts.device)

    results = dict()
    for name, manifold, probes in [('precision', real_features, gen_features), ('recall', gen_features, real_features)]:
        kth = []
        for manifold_batch in manifold.split(row_batch_size):
            dist = precision_recall.compute_distances(row_features=manifold_batch, col_features=manifold, num_gpus=opts.num_gpus, rank=opts.rank, col_batch_size=col_batch_size)
            kth.append(dist.to(torch.float32).kthvalue(nhood_size + 1).values.to(torch.float16) if opts.rank == 0 else None)
        kth = torch.cat(kth) if opts.rank == 0 else None
        pred = []
        for probes_batch in probes.split(row_batch_size):
            dist = precision_recall.compute_distances(row_features=probes_batch, col_features=manifold, num_gpus=opts.num_gpus, rank=opts.rank, col_batch_size=col_batch_size)
            pred.append((dist <= kth).any(dim=1) if opts.rank == 0 else None)
        results[name] = float(torch.cat(pred).to(torch.float32).mean() if opts.rank == 0 else 'nan')
    return results['precision'], results['recall']

#----------------------------------------------------------------------------

def calc_metric_datasets(metric, dataset_kwargs1, dataset_kwargs2, **kwargs):
    opts = metric_utils.MetricOptions(**kwargs)
    
    # Calculate.
    import time
    start_time = time.time()
    
    if metric == 'fid50k_full':
        fid = compute_fid_datasets(opts, dataset_kwargs1, dataset_kwargs2, sfid=False, rfid=False)
        results = dict(fid50k_full=fid)
    elif metric == 'rfid50k_full':
        fid = compute_fid_datasets(opts, dataset_kwargs1, dataset_kwargs2, sfid=False, rfid=True)
        results = dict(rfid50k_full=fid)
    elif metric == 'sfid50k_full':
        fid = compute_fid_datasets(opts, dataset_kwargs1, dataset_kwargs2, sfid=True, rfid=False)
        results = dict(sfid50k_full=fid)
    elif metric == 'pr50k3_full':
        precision, recall = compute_pr_datasets(opts, dataset_kwargs1, dataset_kwargs2)
        results = dict(pr50k3_full_precision=precision, pr50k3_full_recall=recall)
    else:
        if opts.rank == 0:
            print(f"Warning: Metric {metric} is not explicitly implemented for dataset comparisons. Skipping.")
        results = {}
        
    total_time = time.time() - start_time

    # Broadcast results.
    for key, value in list(results.items()):
        if opts.num_gpus > 1:
            value = torch.as_tensor(value, dtype=torch.float64, device=opts.device)
            torch.distributed.broadcast(tensor=value, src=0)
            value = float(value.cpu())
        results[key] = value

    # Decorate with metadata.
    return dnnlib.EasyDict(
        results         = dnnlib.EasyDict(results),
        metric          = metric,
        total_time      = total_time,
        total_time_str  = dnnlib.util.format_time(total_time),
        num_gpus        = opts.num_gpus,
    )

#----------------------------------------------------------------------------

def subprocess_fn(rank, args, temp_dir):
    dnnlib.util.Logger(should_flush=True)

    # Init torch.distributed.
    if args.num_gpus > 1:
        init_file = os.path.abspath(os.path.join(temp_dir, '.torch_distributed_init'))
        if os.name == 'nt':
            init_method = 'file:///' + init_file.replace('\\', '/')
            torch.distributed.init_process_group(backend='gloo', init_method=init_method, rank=rank, world_size=args.num_gpus)
        else:
            init_method = f'file://{init_file}'
            torch.distributed.init_process_group(backend='nccl', init_method=init_method, rank=rank, world_size=args.num_gpus)

    # Init torch_utils.
    sync_device = torch.device('cuda', rank) if args.num_gpus > 1 else None
    training_stats.init_multiprocessing(rank=rank, sync_device=sync_device)
    if rank != 0 or not args.verbose:
        custom_ops.verbosity = 'none'

    # Configure torch.
    device = torch.device('cuda', rank)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    conv2d_gradfix.enabled = True

    # Calculate each metric.
    for metric in args.metrics:
        if rank == 0 and args.verbose:
            print(f'Calculating {metric} between {args.dataset_kwargs1.path} and {args.dataset_kwargs2.path}...')
        progress = metric_utils.ProgressMonitor(verbose=args.verbose)
        result_dict = calc_metric_datasets(metric=metric, dataset_kwargs1=args.dataset_kwargs1, dataset_kwargs2=args.dataset_kwargs2,
            num_gpus=args.num_gpus, rank=rank, device=device, progress=progress)
        if rank == 0:
            metric_main.report_metric(result_dict, run_dir=args.run_dir)
        if rank == 0 and args.verbose:
            print()

    # Done.
    if rank == 0 and args.verbose:
        print('Exiting...')

#----------------------------------------------------------------------------

def parse_comma_separated_list(s):
    if isinstance(s, list):
        return s
    if s is None or s.lower() == 'none' or s == '':
        return []
    return s.split(',')

#----------------------------------------------------------------------------

@click.command()
@click.pass_context
@click.option('--metrics', help='Quality metrics', metavar='[NAME|A,B,C|none]', type=parse_comma_separated_list, default='rfid50k_full', show_default=True)
@click.option('--data1', help='First dataset (reference)', metavar='[ZIP|DIR]', required=True)
@click.option('--data2', help='Second dataset (evaluated)', metavar='[ZIP|DIR]', required=True)
@click.option('--mirror1', help='Enable dataset x-flips for data1', type=bool, metavar='BOOL', default=False)
@click.option('--mirror2', help='Enable dataset x-flips for data2', type=bool, metavar='BOOL', default=False)
@click.option('--gpus', help='Number of GPUs to use', type=int, default=1, metavar='INT', show_default=True)
@click.option('--verbose', help='Print optional information', type=bool, default=True, metavar='BOOL', show_default=True)

def calc_metrics_datasets(ctx, metrics, data1, data2, mirror1, mirror2, gpus, verbose):
    """Calculate quality metrics between two datasets (directories or zips).
    """
    dnnlib.util.Logger(should_flush=True)

    # Validate arguments.
    args = dnnlib.EasyDict(metrics=metrics, num_gpus=gpus, verbose=verbose)
    if not args.num_gpus >= 1:
        ctx.fail('--gpus must be at least 1')

    # Initialize dataset options.
    args.dataset_kwargs1 = dnnlib.EasyDict(class_name='training.dataset.ImageFolderDataset', path=data1, xflip=mirror1)
    args.dataset_kwargs2 = dnnlib.EasyDict(class_name='training.dataset.ImageFolderDataset', path=data2, xflip=mirror2)

    # Print dataset options.
    if args.verbose:
        print('Dataset 1 options:')
        print(json.dumps(args.dataset_kwargs1, indent=2))
        print('Dataset 2 options:')
        print(json.dumps(args.dataset_kwargs2, indent=2))

    args.run_dir = None

    # Launch processes.
    if args.verbose:
        print('Launching processes...')
    torch.multiprocessing.set_start_method('spawn')
    with tempfile.TemporaryDirectory() as temp_dir:
        if args.num_gpus == 1:
            subprocess_fn(rank=0, args=args, temp_dir=temp_dir)
        else:
            torch.multiprocessing.spawn(fn=subprocess_fn, args=(args, temp_dir), nprocs=args.num_gpus)

#----------------------------------------------------------------------------

if __name__ == "__main__":
    calc_metrics_datasets() # pylint: disable=no-value-for-parameter

#----------------------------------------------------------------------------
