from score_models.score_model import ScoreModel
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from eval import *
import os
from datetime import datetime
from likelihood_full import likelihood_fullAAT
import h5py
import json


def init_argparse():
    import argparse
    parser = argparse.ArgumentParser(description="Sample the trained model on test data.")
    parser.add_argument('--checkpoints_directory', type=str, required=True, help='Directory where model checkpoints are stored.')
    parser.add_argument('--model_type', type=str, required=True, choices=['condition', 'likelihood'], help='"condition" for the conditional model, "likelihood" for likelihood-guided sampling.')
    parser.add_argument('--test_csv', type=str, required=True, help='CSV file containing paths to test images.')
    parser.add_argument('--test_rubin_csv', type=str, default=None, help='CSV with Rubin image and variance paths. Rows must be in the same order as --test_csv.')
    parser.add_argument('--output_dir', type=str, required=True, help='Directory to save sampled images.')
    parser.add_argument('--n_samples', type=int, default=20, help='Number of samples per test image.')
    parser.add_argument('--steps', type=int, default=1000, help='Number of diffusion steps for sampling.')
    parser.add_argument('--n_test', type=int, default=500, help='Number of test galaxies in THIS job (this HDF5 file).')
    parser.add_argument('--single_band', action=argparse.BooleanOptionalAction, help='Y band only. Otherwise YJH. Does not work on the conditional model.')
    parser.add_argument('--seed', type=int, default=42069, help='Seed for the test-set shuffle. Must be the SAME in every job.')
    parser.add_argument('--h5_number', type=int, default=0, help='Job index: takes stamps [h5_number*n_test, (h5_number+1)*n_test) of the shuffled test set, and offsets the sampling seed.')
    parser.add_argument('--flush_every', type=int, default=10, help='Flush the HDF5 file every this many stamps.')
    parser.add_argument('--samp_inds_path', type=str, default=None)
    return parser.parse_args()


def sample(args, d):
    print('Loading model...')
    model = ScoreModel(checkpoints_directory=args.checkpoints_directory)

    print('Loading test data paths...')
    df = pd.read_csv(args.test_csv)
    paths = np.array(df['path'].values)

    if args.test_rubin_csv is not None:
        rubin_df = pd.read_csv(args.test_rubin_csv)
        if len(rubin_df) != len(df):
            raise ValueError("test_csv and test_rubin_csv have different numbers of rows.")
        rubin_paths = np.array(rubin_df['path'].values)
        rubin_var_paths = np.array(rubin_df['var_path'].values)
    elif 'rubin_path' in df.columns and 'var_path' in df.columns:
        rubin_paths = np.array(df['rubin_path'].values)
        rubin_var_paths = np.array(df['var_path'].values)
    else:
        rubin_paths = rubin_var_paths = None
        if args.model_type == 'likelihood':
            raise ValueError("Likelihood sampling needs Rubin image and variance paths.")

    if args.samp_inds_path is not None:
        with open(args.samp_inds_path, 'rb') as f:
            samp_inds = np.load(f)
        df_idx = samp_inds[args.h5_number]
        assert len(df_idx) == args.n_test, f"Expected {args.n_test} indices for h5_number {args.h5_number}, but got {len(df_idx)}."
    else:
        # Same shuffle in every job (shared seed); each job takes a disjoint slice.
        order = np.random.default_rng(args.seed).permutation(len(df))
        lo, hi = args.h5_number * args.n_test, (args.h5_number + 1) * args.n_test
        if hi > len(order):
            raise ValueError(f"Job {args.h5_number} needs shuffled rows {lo}:{hi}, but the test set has {len(order)}.")
        df_idx = order[lo:hi]

    # Different sampling noise in every job.
    torch.manual_seed(args.seed + 1 + args.h5_number)
    np.random.seed(args.seed + 1 + args.h5_number)

    C = 1 if args.single_band else 3
    # print(f'Job {args.h5_number}: stamps {lo}:{hi} of the shuffled test set.')
    for i in tqdm(range(len(df_idx))):
        idx = df_idx[i]
        img = np.load(paths[idx])
        rubin_img = None

        if args.model_type == 'condition':
            nimg = AsinhNormalize(img[:6])                       # first 6 channels: Rubin condition
            nimg = np.repeat(nimg[np.newaxis, :], args.n_samples, axis=0)
            cims = torch.from_numpy(nimg).to(model.device)
            samples = model.sample(shape=[args.n_samples, 3, 64, 64], steps=args.steps, condition=[cims], verbose=0)
            full_samp_nn = AsinhReverseNormalize(samples.cpu().numpy())
        else:
            rubin_img = np.load(rubin_paths[idx])
            rubin_var = np.load(rubin_var_paths[idx])
            lf1 = likelihood_fullAAT(rubin_img, rubin_var, (args.n_samples, C, 64, 64), sde=model.sde, device=model.device)
            samples = model.sample(shape=[args.n_samples, C, 64, 64], steps=args.steps,
                                   likelihood_score_fn=lf1.score, guidance_factor=1, verbose=0)
            full_samp_nn = samples.cpu().numpy()

        d['stamp_idx'][i] = idx
        if (not np.isfinite(full_samp_nn).all()) or full_samp_nn.max() == 0.0 or full_samp_nn.sum() == 0.0:
            d['status'][i] = 2                                   # failed: recorded, not silently dropped
            print(f'Stamp {idx}: empty or non-finite samples, recorded as failed.')
            continue

        if args.single_band:
            img = img[0, np.newaxis]                             # (1, 64, 64)

        d['samples'][i] = full_samp_nn                           # raw model output: NOT rescaled by the true flux
        d['true_images'][i] = img
        d['true_flux'][i] = img.sum(axis=(1, 2))                 # the old rescaling factor, stored separately
        if rubin_img is not None:
            d['rubin_images'][i] = rubin_img[-1][np.newaxis]
            d['y_sum'][i] = rubin_img[-1].sum()                  # flux scale the forward model uses
        d['status'][i] = 1

        if (i + 1) % args.flush_every == 0:
            d['samples'].file.flush()


def main(args, h5_path):
    if os.path.exists(h5_path):
        raise FileExistsError(f"HDF5 file '{h5_path}' already exists. Choose a different h5_number or remove it.")
    C = 1 if args.single_band else 3
    N, n = args.n_test, args.n_samples
    with h5py.File(h5_path, 'w') as f:
        d = {
            'samples':     f.create_dataset('samples', shape=(N, n, C, 64, 64), dtype=np.float32),
            'true_images': f.create_dataset('true_images', shape=(N, C, 64, 64), dtype=np.float32),
            'true_flux':   f.create_dataset('true_flux', shape=(N, C), dtype=np.float32),
            'stamp_idx':   f.create_dataset('stamp_idx', shape=(N,), dtype=np.int64, fillvalue=-1),
            'status':      f.create_dataset('status', shape=(N,), dtype=np.int8),   # 0 not reached, 1 ok, 2 failed
        }
        if args.model_type == 'likelihood':
            d['rubin_images'] = f.create_dataset('rubin_images', shape=(N, 1, 35, 35), dtype=np.float32)
            d['y_sum'] = f.create_dataset('y_sum', shape=(N,), dtype=np.float32)
        f.attrs.update(dict(seed=args.seed, h5_number=args.h5_number, n_test=N, n_samples=n,
                            steps=args.steps, model_type=args.model_type, single_band=bool(args.single_band),
                            likelihood='likelihood_fullAAT' if args.model_type == 'likelihood' else 'none',
                            sample_units='raw model output, not rescaled by true flux'))
        sample(args, d)
        status = d['status'][:]
        f.attrs['n_ok'] = int((status == 1).sum())
        f.attrs['n_failed'] = int((status == 2).sum())
        print(f"Done: {f.attrs['n_ok']} ok, {f.attrs['n_failed']} failed. Saved to '{h5_path}'.")


if __name__ == "__main__":
    args = init_argparse()
    os.makedirs(args.output_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    with open(os.path.join(args.output_dir, f'commandline_args_{timestamp}.json'), 'w') as f:
        json.dump(args.__dict__, f, indent=2)
    main(args, os.path.join(args.output_dir, f"sampled_images_{args.h5_number}.h5"))
