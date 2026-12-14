# Downloading and Installation
To download the code, you can use the command `git clone https://github.com/aleksandrastansbury/retina_fundus_detection.git`.

Ensure you have Python `3.14.xx` installed (our project uses `3.14.10` but I believe other `3.14` versions will work). This project has an up to date `requirements.txt` that you can use to install all necessary pip libraries, either by selecting it when creating a virtual environment or by running the command `pip install requirements.txt` from the project root.

If you want to run the program locally on a computer with an AMD GPU, see the `amd_instructions.md` file.

# Running Data Pre-Processing

Pre-processing lives in `data.py`, with its settings in `config.py`. You do not have to run it separately: `train.ipynb` calls it every time it builds a dataset. To check that it works on your machine, run this from the project root:

```
python data.py
```

## Expected data layout

```
data/
  Train/Images/IDRiD_01.jpg ...      Train/Labels/IDRiD_01_vessel.png ...
  Test/Images/IDRiD_55f055.jpg ...   Test/Labels/IDRiD_55f055.png ...
```

Each photo has one grayscale label image. Every pixel stores a class number (Table 2 of the Refined IDRiD paper). We use four of them: optic disc (32), fovea (16), hemorrhage (127) and cotton-wool spot (191). One image, `IDRiD_27`, is a `.png` instead of a `.jpg`; this is handled automatically.

## What it does

1. Reads each photo and converts it to RGB.
2. Boosts contrast on the green channel with CLAHE (can be switched off).
3. Loads the photo in one of three modes (see below).
4. Normalizes the pixel values with the ImageNet mean and standard deviation.
5. Turns the label image into four masks (`OD`, `FOVEA`, `HE`, `CWS`), the center and radius of the optic disc and fovea, and a yes/no flag for whether the photo has any cotton-wool spot (`has_cws`). The original labels are not modified.
6. For training only, applies a random rotation (up to 30 degrees), zoom and brightness change to the photo and its label together. Images are never flipped.

# Training the Model

If you want to train the model, go to `train.ipynb`, select the settings you want, and run all the cells. Ensure the kernel selected for the notebook is the virtual environment that `requirements.txt` was installed to. 

Running locally or in Google Colab might require changing some settings or commenting some things out. Comments are left in places where relevant.

# Using the Trained Model

Running the notebook will also use the trained model, but if you want to use the model someone else trained without having to rerun everything again, reference the `Using the trained model` cell near the bottom of `train.ipynb`. It explains it there with example code.