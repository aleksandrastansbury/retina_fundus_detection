# Environments

1. Set up a Python venv in the repository
2. Make sure you source it in terminal when running pip commands
3. Make sure the Juypter Notebook is using that venv as its kernel

Depending on your GPU, you might need to set an environment variable for torch to actually recognize your consumer grade GPU. For me, it was `export HSA_OVERRIDE_GFX_VERSION=11.0.0` with my Radeon RX 7700S.

# Install Torch with ROCm
https://pytorch.org/get-started/locally/

Command I got was `pip3 install torch torchvision --index-url https://download.pytorch.org/whl/rocm10.0`

MAKE SURE TORCH ISN'T ALREADY INSTALLED WITH CUDA OR IT WON'T INSTALL WITH ROCM. Uninstall it if necessary with `pip uninstall torch torchvision` and then run the install rocm command.

Installing ROCm with pip will reinstall the SDK so you don't need to install it outside of the venv. If you want to anyways for whatever reason, you can find the link here: https://rocm.docs.amd.com/en/latest/install/rocm.html.

# Install Everything Else
`pip install scikit-learn matplotlib numpy`

# Torch automatically uses ROCm even with it runs things like torch.cuda.is_available() so no need to update any code
