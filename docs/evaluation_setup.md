# Evaluation setup

The Adverse-KITTI evaluator uses PyTorch3D for Chamfer distance and TorchSparse for the sparse-volume and point-volume features. Complete the [base installation](../README.md#installation) before building these extensions.

## CUDA extensions

Install a CUDA 12.8 toolkit, a compatible C++ compiler, and the SparseHash headers (`libsparsehash-dev` on Debian or Ubuntu). Set `CUDA_HOME` to the toolkit directory and make the evaluation GPU visible to the build so PyTorch can select its architecture.

From the repository root, install the matching CUDA build of torchvision and the evaluation dependencies.

```bash
python -m pip install torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install ninja wheel
python -m pip install -e '.[eval]'
```

Build PyTorch3D and TorchSparse from the pinned revisions. The two TorchSparse substitutions adapt its CUDA sources to the PyTorch and CUDA versions above.

```bash
FORCE_CUDA=1 MAX_JOBS=4 python -m pip install --no-build-isolation \
  'git+https://github.com/facebookresearch/pytorch3d.git@b6a77ad7aaf41ed90fca80ce6a2bac3c462a7881'

TS_BUILD_DIR=$(mktemp -d)
git clone https://github.com/mit-han-lab/torchsparse.git "$TS_BUILD_DIR/torchsparse"
(
  cd "$TS_BUILD_DIR/torchsparse"
  git checkout 74099d10a51c71c14318bce63d6421f698b24f24
  find torchsparse/backend -type f \( -name '*.cu' -o -name '*.cpp' \) -exec sed -i \
    -e 's@THC/THCAtomics.cuh@ATen/cuda/Atomic.cuh@g' \
    -e 's/\.type()/\.scalar_type()/g' {} +
  FORCE_CUDA=1 MAX_JOBS=4 python -m pip install --no-build-isolation .
)
```

Run the [Adverse-KITTI evaluation](../README.md#evaluation) from the repository root. The first run downloads the frozen metric models into the PyTorch Hub checkpoint cache.
