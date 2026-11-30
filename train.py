import torchvision
try:
    import torchvision.transforms.functional_tensor as F_t
except ImportError:
    # Backward compatibility fix: torchvision >= 0.15 removed 'functional_tensor'.
    # This maps the old path to the new 'functional' module without modifying 
    # their internal source code.
    import sys
    import torchvision.transforms.functional as F_t
    sys.modules["torchvision.transforms.functional_tensor"] = F_t

from models.audio_models import *
from models.video_models import *
from torch.utils.data import DataLoader
import warnings
import lightning as pl
from lightning.pytorch.loggers import TensorBoardLogger
from utils.misc import Tasks
import numpy as np
import os, argparse, random, re
from utils.misc import *
from utils.yaml_loader import *
from torchvision.transforms import v2

# Ignore all kind of warnings
warnings.filterwarnings("ignore", category=Warning) 

# Constant variables
SEED = 42
NON_DETERMINISTIC_MODELS = ['asd', 'slowfast', 'resnet3d'] # models characterized by non deterministic operations

def set_seed(seed):
    '''
    This method sets a unique seed for all the operations which needs the generation of (pseudo)random numbers.
    It contributes to make training and test phases predictable/deterministic, when it is possible.

    Args:
        seed (int): the seed for the generation of (pseudo)random numbers.
    '''
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    pl.seed_everything(seed, workers=True) # useful in DataLoader

# Command-line parsing
parser = argparse.ArgumentParser()
parser.add_argument("--conf", type=str, default=None) # optional argument to specify the configuration file
parser.add_argument("--kfold", type=int, default=None) # optional argument for k-fold cross validation
parser.add_argument("--seed", type=int, default=SEED) # seed for the (pseudo)random number generators
parser.add_argument("--checkpoint_folder", type=str, default=None) # optional override of the checkpoint_folder of the main configuration file
parser.add_argument("--init_ckpt", type=str, default=None) # optional checkpoint used to initialize the weights (e.g. CREMA-D -> RAVDESS fine-tuning)
args = parser.parse_args() # read the command-line arguments
print(f"[{os.path.basename(__file__)}] args: {vars(args)}")

set_seed(args.seed)

############################################################################################
# -------------------------- Main Configuration File Processing -------------------------- #
############################################################################################

# NOTE: The main configuration file is the one passed from command line

# Get the info contained into the configuration file (pt. 1)
loader = YAMLLoader(config_path=os.path.join(get_root_path(), 'conf', args.conf))
settings = loader.get_settings()
data_folder = settings.pop("data_folder")
# relative paths are resolved with respect to the project root
data_folder = data_folder if os.path.isabs(data_folder) else os.path.normpath(os.path.join(get_root_path(), data_folder))
config_path = settings.pop('config_path')
checkpoint_folder = settings.pop('checkpoint_folder')
if args.checkpoint_folder:
    checkpoint_folder = args.checkpoint_folder
print(f"Checkpoint folder: {checkpoint_folder}")
task = settings.pop("task")

# Print the task to complete: emotion recog., gender recog. or both
if 'SingleTask' in settings['model_class']:
    task = task.upper()
    task = getattr(Tasks, task)
    print(f"Task: {task}")
else:
    print("Multitask")

# Get the info contained into the configuration file (pt. 2)
settings = loader.convert_to_obj(params=settings)
data_class = settings['data_class']
video_class = settings['video_class']
audio_class = settings['audio_class']
model_class = settings['model_class']
print(f"Dataset class: {data_class.__name__} | data folder: {data_folder} | emotion classes: {len(data_class.emotion_labels)} {list(data_class.emotion_labels)}")

# Print the modality employed by the current model
if video_class and audio_class:
    print("Modality: audio-video")
elif audio_class:
    print("Modality: audio")
elif video_class:
    print("Modality: video")
else:
    print("Modality: unknown (no encoders specified)")

# Create an instance of the class associated to the model of interest
model = model_class(video=video_class, audio=audio_class, config_path=config_path, task_type=task, dataset=data_class)

# Optional initialization from a checkpoint trained on another dataset (e.g. CREMA-D -> RAVDESS fine-tuning)
if args.init_ckpt:
    load_init_checkpoint(model, args.init_ckpt)

###########################################################################################
# -------------------------- Sub Configuration File Processing -------------------------- #
###########################################################################################

# NOTE: The sub configuration file is the one specified by the field "config_path" of the main yml file

# Get the training info contained into the sub configuration file:
loader = YAMLLoader(config_path=config_path, key="train")
settings : dict = loader.get_settings()

# The following folder contains the files that specify the coordinates where to crop faces appearing into videos
face_folder = os.path.join(data_folder, "face_pickle") if settings["face_crop"] else None 

green_screen_train = settings["green_screen_train"]
green_screen_val = settings["green_screen_val"]
green_screen_test = settings["green_screen_test"]

print(f"Green screen train: {green_screen_train}")
print(f"Green screen val: {green_screen_val}")
print(f"Green screen test: {green_screen_test}")

# To apply data augmentation (only for video samples)
aug = v2.RandomApply([
    v2.RandAugment(
        num_ops=settings["randaugment"]["num_ops"], 
        magnitude=settings["randaugment"]["magnitude"]
    )
], p=settings["randaugment"]["prob"])

train_set = data_class(model.encoders_name, root=data_folder, role='train', face_folder=face_folder, config_path=config_path, green_screen=green_screen_train, kfold=args.kfold, frames_augment=aug)
val_set = data_class(model.encoders_name, root=data_folder, role="val",  face_folder=face_folder, config_path=config_path, green_screen=green_screen_val, kfold=args.kfold)
test_set = data_class(model.encoders_name, root=data_folder, role="test", face_folder=face_folder, config_path=config_path, green_screen=green_screen_test, kfold=args.kfold)

batch_size = settings["batch_size"]
num_workers = settings["num_workers"]

# Debug: shape and label of the first sample of each split (the RNG states are restored afterwards, so that this check does not alter the training)
rng_states = (random.getstate(), np.random.get_state(), torch.get_rng_state())
for split_name, split in (("train", train_set), ("val", val_set), ("test", test_set)):
    x_video, x_audio, (emotion, _, gender) = split[0]
    print(f"[debug][{split_name}] first sample '{split.filename_list[0]}': video {tuple(x_video.shape)}, audio {tuple(x_audio.shape)}, "
          f"emotion {emotion}, gender {gender}")
random.setstate(rng_states[0]); np.random.set_state(rng_states[1]); torch.set_rng_state(rng_states[2])

train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True)
val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=False)
# with pin_memory=True, the data will be transferred on the device (GPU) memory faster 

settings : dict = loader.get_settings(["trainer"])
callbacks : list = get_callbacks(loader, settings.pop("callbacks")) # the callbacks in this list run automatic actions during training/validation

name = model.name if args.kfold is None else f"{model.name}/kfold_{args.kfold}"
if args.seed != SEED:
    name = f"{name}/seed_{args.seed}" # runs with different seeds must not resume from each other
print(f"Run name: {name}")

# deterministic = True if all the model encoders are deterministic, False otherwise
deterministic = all(encoder not in model.encoders_name for encoder in NON_DETERMINISTIC_MODELS)
print(f"Deterministic: {deterministic}")

################################################################################
# -------------------------- Checkpoints Management -------------------------- #
################################################################################

if checkpoint_folder:
    models_path = find_files(checkpoint_folder, '.ckpt')
    # exact match of the run folder (<checkpoint_folder>/<name>/version_X/...), so that e.g. 'MT-a-b' does not match 'MT-a-b/seed_1'
    matching_ckpts = [model for model in models_path if f"{name}/version_" in model] 
    
    if len(matching_ckpts) > 0:
        # Sort .ckpt files according to their last modification time (ascending order)
        matching_ckpts.sort(key=os.path.getmtime)
        # Take the last useful file
        ckpt_path = matching_ckpts[-1]
        print(f"Start from checkpoint: {ckpt_path}")
        if args.init_ckpt:
            print(f"WARNING: resuming from {ckpt_path}: its weights override the ones loaded from --init_ckpt")
    else:
        ckpt_path = None
        print(f"No checkpoints found in {checkpoint_folder}: starting from zero")
else:
    ckpt_path = None

#################################################################################
# -------------------------- Training and Test Phase -------------------------- #
#################################################################################

# When resuming, log into the same version folder of the checkpoint: ModelCheckpoint restores its state (best model
# path/score) only if its dirpath is unchanged, otherwise the "best" checkpoint would restart from the resumed epoch
version = None
if ckpt_path:
    match = re.search(r"version_(\d+)", ckpt_path)
    version = int(match.group(1)) if match else None
    print(f"Resuming in the logger version folder: version_{version}")
tb_logger = TensorBoardLogger(checkpoint_folder, name=name, version=version)
trainer = pl.Trainer(logger=tb_logger, callbacks=callbacks, **settings, deterministic=deterministic)
trainer.fit(model, train_dataloaders=train_loader, val_dataloaders=val_loader, ckpt_path=ckpt_path) # training phase
trainer.test(model, dataloaders=test_loader, ckpt_path='best') # test phase

# NOTE: If specified in "settings", Pytorch Lightning copies by itself models to the gpu