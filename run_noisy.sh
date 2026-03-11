#!/bin/bash

# Define the list of values for --wm_type
WMs=("GSreference" "GSoptimised" "PRC" "GSchroma" "GSppReference")

# Define other default arguments
GSARGS="--fpr 1e-6"
DISTORTIONGS="--distortion gaussian_std_fixed gaussian_std_fixed gaussian_std_fixed gaussian_std_fixed --distortion_value 0.05 0.5 1 2"
DISTORTIONBLUR="--distortion gaussian_blur_r gaussian_blur_r gaussian_blur_r gaussian_blur_r --distortion_value 4 6 8 12"
DISTORTIONBRIGHT="--distortion brightness_factor brightness_factor brightness_factor brightness_factor brightness_factor --distortion_value 2 4 6 8 12"
DISTORTIONJPEG="--distortion jpeg_ratio jpeg_ratio --distortion_value 80 20"
DISTORTIONGEOMLIGHT="--distortion r_degree random_crop_ratio --distortion_value 7 0.11"
DISTORTIONGEOMLIGHT="--distortion r_degree random_crop_ratio --distortion_value 7 0.11"
#generation
# CUDA_VISIBLE_DEVICES=1 python3 final_experiment.py --experiment batch_create --verbose --amount 10 --wm_type GSreference $GSARGS
# CUDA_VISIBLE_DEVICES=1 python3 final_experiment.py --experiment batch_create --verbose --amount 10 --wm_type PRC
#CUDA_VISIBLE_DEVICES=1 python3 final_experiment.py --experiment batch_create --verbose --amount 10000 --wm_type GSppReference $GSARGS --t 7 --prompt_dataset_split train

#top 100
TOP="--batch_size 1 --amount 50 --experiment top --verbose --filepath_img ./images/"


GSWMS="--wm_type GSreference GSoptimised1 GSoptimised8 GSchroma"
#CUDA_VISIBLE_DEVICES=1 python3 final_experiment_noisy.py $GSARGS $TOP $DISTORTIONJPEG $GSWMS
#CUDA_VISIBLE_DEVICES=1 python3 final_experiment_noisy.py $GSARGS $TOP $DISTORTIONBRIGHT $GSWMS
#CUDA_VISIBLE_DEVICES=1 python3 final_experiment_noisy.py $GSARGS $TOP $DISTORTIONGS $GSWMS
#CUDA_VISIBLE_DEVICES=1 python3 final_experiment_noisy.py $GSARGS $TOP $DISTORTIONBLUR $GSWMS
#CUDA_VISIBLE_DEVICES=2 python3 final_experiment_noisy.py $GSARGS $TOP $DISTORTIONGEOMLIGHT $GSWMS
#CUDA_VISIBLE_DEVICES=0 python3 final_experiment_noisy.py $GSARGS $TOP --distortion r_degree random_crop_ratio --distortion_value 30 0.5  --wm_type PRC --exact_inversion
#CUDA_VISIBLE_DEVICES=0 python3 final_experiment_noisy.py $GSARGS $TOP --distortion r_degree random_crop_ratio --distortion_value 30 0.5  --wm_type GSppReference --exact_inversion
#CUDA_VISIBLE_DEVICES=0 python3 final_experiment_noisy.py $GSARGS $TOP --distortion r_degree random_crop_ratio --distortion_value 15 0.25  --wm_type GSoptimised8 --exact_inversion
#CUDA_VISIBLE_DEVICES=0 python3 final_experiment_noisy.py $GSARGS $TOP $DISTORTIONGEOMLIGHT --wm_type PRC --filepath ./data/noisy/ddim/ 
#CUDA_VISIBLE_DEVICES=0 python3 final_experiment_noisy.py $GSARGS $TOP $DISTORTIONGEOMLIGHT --wm_type GSppReference --filepath ./data/noisy/ddim/

#new scheme in da hood
#TSU="--wm_type T2SU T2SUChroma T2SUDB T2SUrandcheck --collection_name t2su2"
TSU="--wm_type T2SU"
CUDA_VISIBLE_DEVICES=1 python3 final_experiment_noisy.py $GSARGS $TOP $DISTORTIONJPEG $TSU
CUDA_VISIBLE_DEVICES=1 python3 final_experiment_noisy.py $GSARGS $TOP $DISTORTIONBRIGHT $TSU
CUDA_VISIBLE_DEVICES=1 python3 final_experiment_noisy.py $GSARGS $TOP $DISTORTIONGS $TSU
CUDA_VISIBLE_DEVICES=1 python3 final_experiment_noisy.py $GSARGS $TOP $DISTORTIONBLUR $TSU
#CUDA_VISIBLE_DEVICES=1 python3 final_experiment_noisy.py $GSARGS $TOP $DISTORTIONGEOMLIGHT $TSU

