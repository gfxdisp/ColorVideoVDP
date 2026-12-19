# Steps for Pip

Full instruction [here](https://packaging.python.org/en/latest/tutorials/packaging-projects/)

### Prerequisites
- Install: `python -m pip install --upgrade build`
- Install: `python -m pip install --upgrade twine`
- Register at https://pypi.org/account/register/

### Publish release
- Summarize changes in the [changelog](ChangeLog.md).
- Increment version number [here](pycvvdp/vvdp_data/cvvdp_parameters.json) and [here](pyproject.toml).
- Build from a clean checkout, not from your working folder. Otherwise, untracked files in `pycvvdp/` (and a stale `cvvdp.egg-info/`) end up in the package:
  ```
  git worktree add ../cvvdp_release main
  cd ../cvvdp_release
  python -m build
  ```
  The package is in `../cvvdp_release/dist/`. After uploading, remove the worktree with `git worktree remove ../cvvdp_release`.
- Check the content of the package: `python -m zipfile -l dist/*.whl`
- Check the package metadata (e.g., whether the README will render on the PyPI page): `twine check dist/*`
- Test the package (see [Testing the package](#testing-the-package) below).
- Upload the package: `twine upload dist/*`. 
  - You need to create a token on the pypi.org web page, then enter `__token__` as username and paste the token password as the password. 

### Testing the package

#### 1. Install the wheel locally (no upload needed)

Install the built wheel into a fresh environment and run it from a folder *outside* the repository. Otherwise, Python may import `pycvvdp` from the source tree instead of the installed package. Make sure that `PYTHONPATH` is not set (`set PYTHONPATH=` on Windows, `unset PYTHONPATH` on Linux).
```
conda create -n cvvdp_test python=3.14 -y
conda activate cvvdp_test
cd %TEMP%
pip install <path_to_release>/dist/cvvdp-<version>-py3-none-any.whl
```
Then check:
```
python -c "import pycvvdp; print(pycvvdp.__file__)"
cvvdp --version
cvvdp --display ?
cvvdp -t <repo>/example_media/structure/ferris-test-noise.mp4 -r <repo>/example_media/structure/ferris-ref.mp4 -m cvvdp psnr-rgb cvvdp-ml-saliency
```
- The first command must print a path inside the `cvvdp_test` environment (`site-packages`), not the repository.
- `cvvdp --display ?` checks that `display_models.json` was packaged.
- `torch` installed from PyPI is CPU-only on Windows. To test on a GPU, install PyTorch first (before the wheel), e.g. `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128`.
- Test the oldest and the newest Python version listed in `pyproject.toml` (e.g., 3.9 and 3.14), and test on both Windows and Linux if possible. New versions of the dependencies (e.g., NumPy) sometimes break the code.
- Remove the environment afterwards: `conda env remove -n cvvdp_test`

#### 2. [Optional] Test the installation from TestPyPI

This tests what the users will run (`pip install cvvdp`), including the dependency resolution.
- Register at https://test.pypi.org (a separate account from pypi.org) and create an API token.
- Upload: `twine upload --repository testpypi dist/*`
- Install into a fresh environment (dependencies such as torch and numpy are fetched from the real PyPI):
  ```
  pip install --index-url https://test.pypi.org/simple/ --extra-index-url https://pypi.org/simple/ cvvdp==<version>
  ```
- Run the same checks as in step 1.
- A version number can be uploaded only once (to TestPyPI and to PyPI). If you need to fix something after uploading to TestPyPI, use pre-release numbers for testing (e.g., `0.5.8rc1`, `0.5.8rc2`) and switch back to the final number for the PyPI release.

