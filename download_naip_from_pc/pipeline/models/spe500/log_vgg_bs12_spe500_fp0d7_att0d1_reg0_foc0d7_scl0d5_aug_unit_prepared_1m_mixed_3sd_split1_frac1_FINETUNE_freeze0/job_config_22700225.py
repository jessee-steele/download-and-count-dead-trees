import os
from utils.generic_utils import n2t


# Configuration for tree detection
seed = 123
bands = 'RGBN' # options: 'RGB', 'RGBN'
reproject_resolution = 1 # in meter'
resample_method = 'mixed' # nearest, bilinear or mixed ## SO what I'm hearing is I could download and label at 0.6m and then upload at 1m?
res_name = n2t(reproject_resolution)
suffix = '_FINETUNE'
version = ''

### Data organization ###x
main_directory = '/home/rxv7nr/us-tree-detection-geo-share/' # CHANGED
input_directory = os.path.join(main_directory, 'input_data')
image_folder_name = f'images'
label_file_name = 'all_labels_11062026.gpkg'
output_directory = os.path.join(main_directory, f'organized_{res_name}m_{resample_method}{suffix}')
tile = True # Tile to 256 x 256 patch size

### Tran/val/test split ###
train_val_ratio = 0.89 #9:1 ratio for now since small sample size (to run only test sample, set this to 0.5 and change test size to 2 less than your total num of images). #OKAY THIS IS SPLIT BETWEEN TRAINING AND VALIDATION. THE BELOW IS TEST.
test_size = 137 #test on X randomly selected images (using a seed, so same selected each time) (Change to #images-2 to do *almost* ALL images) 
split = 5 #the number of splits to generate.
split_method = 'wasserstein' # 'wasserstein' or 'random'
test_fname = os.path.join(input_directory, 'test.txt') #os.path.join(input_directory, f'test_{res_name}m_2010to2025.txt') #"" makes it do a random selection #seems like if there is no test file it will just do it randomly anyways.

### Data preparation ###
sigma = 3
prepared_split = 'split1' #can range from split1 to split5. Different subsets of training/validation data to avoid lucky fitting.
data_frac = 1  # fraction of dataset to use, from 0 to 1

# How data_frac is applied:
#   'both'       -> subsample train AND val (old behavior)
#   'train_only' -> subsample train only; val keeps its full, fixed set
#frac_mode = 'train_only'

# True -> smaller fractions are strict subsets of larger ones (0.25 ⊂ 0.5 ⊂ 1.0),
# which gives clean learning curves. False -> old independent random sampling.
#nested_subsets = True

#frac_tag = '_trainonly' if frac_mode == 'train_only' else ''   # keeps old run names unchanged

# --- Geo embedding options ---
geo_mode = "unit"        # options: "none", "unit", "fourier"
geo_fourier_freqs = (1, 2, 4, 8)   # used if geo_mode == "fourier"
geo_film_hidden = 64
geo_film_dropout = 0.1
geo_l2 = 1e-4            # small L2 on the geo MLP
use_cross_attention = False  # keep False for now (fiLM only)

prepared_output_directory = main_directory
prepared_fname = f'prepared_{res_name}m_{resample_method}_{sigma}sd_{prepared_split}_frac{n2t(data_frac)}{suffix}'
prepared_data_path = os.path.join(prepared_output_directory, f'{prepared_fname}.hdf5')

### Model directories ###
saved_model_directory = '/home/rxv7nr/us-tree-detection-geo-share/saved_models'

### Model parameters ### #why is droput not an option here?
model = "vgg"  # options: 'vgg', 'resnet', 'efficientnet', 'unet'
backbone = None # what does this mean being set to none?
pretrain_w = None # 'imagenet' or None
steps_per_epoch = 500 #previously set to None
epoch = 1_000_000
batch_size = 12
initial_lr = 1e-4 #reduced from 1e-4
fp_weight = 0.7 # False-positive focal weight (Direct more towards reducing false-positives) #CHANGED FROM 0.3 higher means focus more on reducing false positive (this is learnable in the model. (turn this up, turn peak threshold down). .3, .5, .7 #CHANGED FROM 0.3
att_weight = 0.1 # Attention-head weight
focal_weight = 0.7 # Focal weight 0.7, 1, 1.5 #CHANGED FROM 1.5
reg_weight = 0 # Regularizor weight
scale_min = 0.5 # Reguarizor scale map
augment = True # Apply on-the-fly data augmentation during training
resume = False # Resume training from latest checkpoint if early stopping has not occurred (early stopping waits 40 epochs, as noted in train.py)

# Fine-tuning options
init_weights_log_folder = "log_vgg_bs12_speNone_fp0d3_att0d1_reg0_foc1d5_scl0d5_aug_unit_prepared_1m_mixed_3sd_split1_frac1_BASE_scratch_v3" # pre-trained model weights #could consider starting with other pretrained weights
#^^^my best baseweights: RUN7_log_vgg_bs12_spe75_fp0d3_att0d1_reg0_foc1d5_scl0d5_aug_unit_prepared_1m_mixed_3sd_split1_frac1_FINETUNE_unfreeze
#^^^Henry's best base weights: log_vgg_bs12_speNone_fp0d3_att0d1_reg0_foc1d5_scl0d5_aug_unit_prepared_1m_mixed_3sd_split1_frac1_BASE_scratch_v3
#^^^my new best baseweights: BESTRUNYET_log_vgg_bs12_spe75_fp0d3_att0d1_reg0_foc1d5_scl0d5_aug_unit_prepared_1m_mixed_3sd_split2_frac1_FINETUNE_unfreeze
init_weights = None if init_weights_log_folder is None else os.path.join(saved_model_directory, init_weights_log_folder, "best.weights.h5")
ft_lr        = 1e-4        # e.g., 1e-5 #Previously was 1e-4; reduced to 1e-5 
freeze_vgg_blocks = 0    # 0-5 to freeze encoder/backbone layers
# NEW FREEZING SCHEMA
#| Setting | Frozen     | Trainable         |
#| ------- | ---------- | ----------------- |
#| `5`     | Blocks 1–5 | SFANet head only  |
#| `4`     | Blocks 1–4 | Block 5 + head    |
#| `3`     | Blocks 1–3 | Blocks 4–5 + head |
#| `2`     | Blocks 1–2 | Blocks 3–5 + head |
#| `1`     | Block 1    | Blocks 2–5 + head |
#| `0`     | Nothing    | Entire VGG + head |

# Build model name
fp_str = f"fp{n2t(fp_weight)}"
att_str = f"att{n2t(att_weight)}"
foc_str = f"foc{n2t(focal_weight)}"
reg_str = f"reg{n2t(reg_weight)}"
scl_str = f"scl{n2t(scale_min)}"
aug_str = "aug" if augment else "noaug"
model_str = model[:3].lower()
if model == "unet":
    backbone_str = backbone[:3].lower() if backbone else ""
    model_str = f"{model.lower()}{backbone_str}"
    if pretrain_w == "imagenet":
        model_str += "pt"
if init_weights is None:
    ft_tag = "scratch"
else:
    ft_tag = f"freeze{freeze_vgg_blocks}"

model_name = f"{model_str}_bs{str(batch_size)}_spe{str(steps_per_epoch)}_{fp_str}_{att_str}_{reg_str}_{foc_str}_{scl_str}_{aug_str}_{geo_mode}_{prepared_fname}_{ft_tag}{version}"
log_directory = os.path.join(saved_model_directory, f"log_{model_name}")



### Model inference ###
inf_model_name = "log_vgg_bs12_spe500_fp0d7_att0d1_reg0_foc0d7_scl0d5_aug_unit_prepared_1m_mixed_3sd_split1_frac1_FINETUNE_freeze0" #UPDATE FOR CONSENSUS TESTING. #consensus testing was done using the montane conifer only model
inference_mode = "dmp"   # options: 'dmp', 'amp', 'scale'
peak_method = "peak"  # options: 'peak', 'h_maxima', 'combine' | h_maxima and combine will dramatically increase computational time
min_distance = 2 #int(1/reproject_resolution) #should I set to 2?
peak_value = 0.35 # local_peak_maxima abs threshold if no params.yaml is provided #.35 is similar
h_max_value = 0.15    # h_maxima prominence threshold

output_raster = True
output_centroids = True
output_crowns = False
inference_data_path = "/home/rxv7nr/us-tree-detection-geo-share/input_data"
peak_value_str = n2t(peak_value)
inference_out_directory = os.path.join("/home/rxv7nr/us-tree-detection-geo-share/output_data", f"inf_{model_name}/{os.path.basename(inference_data_path)}_{peak_value_str}")


