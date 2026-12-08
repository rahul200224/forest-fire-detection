"""Central place for all settings, so nothing is hard-coded in other files."""
IMG_SIZE = (224, 224)          # MobileNetV2 default input size
BATCH_SIZE = 32
CLASS_NAMES = ["no_fire", "fire"]   # order matters: no_fire=0, fire=1
DATA_DIR = "data"              # data/train, data/val, data/test
MODEL_PATH = "models/fire_model.keras"
EPOCHS_HEAD = 8                # phase 1: train only the new classifier head
EPOCHS_FINE = 10               # phase 2: fine-tune top layers of MobileNetV2
LR_HEAD = 1e-3
LR_FINE = 1e-5
THRESHOLD = 0.5                # lower it (e.g. 0.3) to catch more fires
