# Environment and execution

Use Python 3.11 and a platform-appropriate PyTorch 2.8.0 build. The accepted Mac run used Cellpose 3.1.1.1 at `fb22843e70d03f7884c301b7b72bedd7d9c3d2d9`, NumPy 1.26.4, SciPy 1.17.1, Numba 0.68.1, OpenCV headless 4.11.0.86 and Pillow 13.0.0. Validate dependency availability for the target platform. Linux can use CPU for the documented evaluation, with backend differences from the reported MPS run.

Obtain the public 68-pair archive from the official data resources. Set CELLPOSE_DATA to the directory containing the paired PNGs, with the original archive named `test.zip` in its parent directory and CELLPOSE_WEIGHTS to the directory containing the verified `cyto3` and `size_cyto3.npy`. [Accepted configuration](../results/fig5b_v3111_corrected_channels/config.portable.json) records the archive and checkpoint hashes.

```sh
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install torch==2.8.0 'cellpose==3.1.1.1'
mkdir -p runs/cache
export MPLCONFIGDIR="$PWD/runs/cache" NUMBA_CACHE_DIR="$PWD/runs/cache" PYTORCH_ENABLE_MPS_FALLBACK=0
python scripts/fig5b_audit.py --data "$CELLPOSE_DATA" --weights "$CELLPOSE_WEIGHTS" --output runs/fig5b --device "${DEVICE:-cpu}" --limit 68 --public-png-channels
```
