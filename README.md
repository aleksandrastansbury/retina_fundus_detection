# Downloading and Installation
To download the code, you can use the command `git clone https://github.com/aleksandrastansbury/retina_fundus_detection.git`.

Ensure you have Python `3.14.xx` installed (our project uses `3.14.10` but I believe other `3.14` versions will work). This project has an up to date `requirements.txt` that you can use to install all necessary pip libraries, either by selecting it when creating a virtual environment or by running the command `pip install requirements.txt` from the project root.

If you want to run the program locally on a computer with an AMD GPU, see the `amd_instructions.md` file.

# Running Data Pre-Processing

WORDS HERE

# Training the Model

If you want to train the model, go to `train.ipynb`, select the settings you want, and run all the cells. Ensure the kernel selected for the notebook is the virtual environment that `requirements.txt` was installed to. 

Running locally or in Google Colab might require changing some settings or commenting some things out. Comments are left in places where relevant.

# Using the Trained Model

Running the notebook will also use the trained model, but if you want to use the model someone else trained without having to rerun everything again, reference the `Using the trained model` cell near the bottom of `train.ipynb`. It explains it there with example code.