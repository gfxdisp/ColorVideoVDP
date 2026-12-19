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
- [Optional] Upload to the testpypi: `twine upload --repository testpypi dist/*`
- Upload the package: `twine upload dist/*`. 
  - You need to create a token on the pypi.org web page, then enter `__token__` as username and paste the token password as the password. 

