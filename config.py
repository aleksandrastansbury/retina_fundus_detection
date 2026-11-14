"""Shared settings"""
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent / "data"  
SPLITS = {"train": "Train", "test": "Test"}

# Chosen as initial values; change if needed
IMG_SIZE = 512          
USE_CLAHE = True        
SEED = 42

# Pixel value in the label image; class (Table 2 of the Refined IDRiD paper).
# These are our 4 objectives. The order sets the channel order of the masks tensor.
CODES = {"OD": 32, "FOVEA": 16, "HE": 127, "CWS": 191}
MASK_NAMES = list(CODES)

# Change if needed for the analysis
OD_MAX_DIST = 1.0       # optic disc center distance
FOVEA_MAX_DIST = 1.0    # fovea center distance
HE_MATCH_DIST = 10      # center-matching tolerance (pixels)exit
