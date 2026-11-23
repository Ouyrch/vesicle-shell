"""Threshold sweep on a saved probability map (no GPU needed)."""

import sys

sys.path.insert(0, ".")

import numpy as np

from vesicle_shell.io import read_label_volume
from vesicle_shell.metrics import binary_metrics
from vesicle_shell.postprocess import clean_shell

prob = np.load("predictions/public_eres_L27/prob.npy").astype(np.float32)
gt = np.asarray(read_label_volume(
    "data/public/empiar13270-L27/empiar13270-L27_silver.mrc", mmap=True)) > 0.5
print(f"GT foreground {gt.mean():.2%}", flush=True)

print(f"{'thr':>5} {'dice':>6} {'recall':>7} {'precision':>10} {'pred fg':>8}", flush=True)
for threshold in (0.90, 0.93, 0.95):
    mask = clean_shell(prob, threshold=threshold, min_component_voxels=1500, closing_radius=1) > 0.5
    metrics = binary_metrics(mask.astype(np.float32), gt.astype(np.float32))
    print(f"{threshold:5.2f} {metrics['dice']:6.3f} {metrics['recall']:7.3f} "
          f"{metrics['precision']:10.3f} {mask.mean():8.2%}", flush=True)
