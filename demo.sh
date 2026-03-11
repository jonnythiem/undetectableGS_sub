#!/bin/bash

# Define other default arguments
GSARGS="--fpr 1e-6"

#generation
GENERATE="--verbose --amount 10 --prompt_dataset_split train --batch_size 1"
python3 final_experiment.py --experiment batch_create $GENERATE --wm_type GSreference $GSARGS
python3 final_experiment.py --experiment batch_create $GENERATE --wm_type PRC
python3 final_experiment.py --experiment batch_create $GENERATE --wm_type GSppReference $GSARGS --t 7
python3 final_experiment.py --experiment batch_create $GENERATE --wm_type T2SU $GSARGS
#create unwatermarked images for miss experiment
python3 quality_batch_create.py --experiment normal_img --filepath_imgs ./images/
#build the sql db
python3 nonceDB_sql.py
#build the chroma dbs
python3 nonceDB_chroma.py
python3 nonceDB_chroma.py --collection_name t2su --images_folder ./images/T2SU/

mkdir -p data
#top 2
TOPTWO="--batch_size 1 --amount 2 --experiment top --verbose --filepath_img ./images/"
python3 final_experiment.py --wm_type GSreference $GSARGS $TOPTWO
python3 final_experiment.py --wm_type GSoptimised $GSARGS $TOPTWO --randomness_check
python3 final_experiment.py --wm_type GSoptimised $GSARGS $TOPTWO --db_lookup
python3 final_experiment.py --wm_type GSchroma $GSARGS $TOPTWO 
python3 final_experiment.py --wm_type PRC $TOPTWO --exact_inversion
python3 final_experiment.py --wm_type GSppReference $TOPTWO $GSARGS --t 7 --exact_inversion
python3 final_experiment.py --wm_type T2SU $TOPTWO $GSARGS
python3 final_experiment.py --wm_type T2SUChroma  $TOPTWO --collection_name t2su
python3 final_experiment.py --wm_type T2SUDB  $TOPTWO
python3 final_experiment.py --wm_type T2SUrandcheck  $TOPTWO
#misses 2
MISSESTWO="--batch_size 1 --amount 2 --experiment misses --verbose --filepath_img ./images/"

#now run experiment
python3 final_experiment.py --wm_type GSreference $GSARGS $MISSESTWO
python3 final_experiment.py --wm_type GSoptimised $GSARGS $MISSESTWO --randomness_check
python3 final_experiment.py --wm_type GSoptimised $GSARGS $MISSESTWO --db_lookup
python3 final_experiment.py --wm_type PRC $MISSESTWO --exact_inversion
python3 final_experiment.py --wm_type GSppReference $MISSESTWO $GSARGS --t 7 --exact_inversion
python3 final_experiment.py --wm_type T2SU $MISSESTWO
python3 final_experiment.py --wm_type T2SUChroma  $MISSESTWO --collection_name t2su
python3 final_experiment.py --wm_type T2SUDB  $MISSESTWO
python3 final_experiment.py --wm_type T2SUrandcheck  $MISSESTWO
#random 2
RANDOMTWO="--batch_size 1 --amount 4 --step_size 2 --experiment random --verbose --filepath_img ./images/"
python3 final_experiment.py --wm_type GSreference $GSARGS $RANDOMTWO
python3 final_experiment.py --wm_type GSoptimised $GSARGS $RANDOMTWO --randomness_check
python3 final_experiment.py --wm_type GSoptimised $GSARGS $RANDOMTWO --db_lookup
python3 final_experiment.py --wm_type PRC $RANDOMTWO --exact_inversion
python3 final_experiment.py --wm_type GSppReference $RANDOMTWO $GSARGS --t 7 --exact_inversion
python3 final_experiment.py --wm_type T2SU $RANDOMTWO
python3 final_experiment.py --wm_type T2SUChroma  $RANDOMTWO --collection_name t2su
python3 final_experiment.py --wm_type T2SUDB  $RANDOMTWO
python3 final_experiment.py --wm_type T2SUrandcheck  $RANDOMTWO

#noisy 
NOISYTWO="--amount 2 --experiment random --verbose --filepath_img ./images/ --filepath ./data/"
NOISE="--distortion jpeg_ratio gaussian_blur_r gaussian_std_fixed --distortion_value 90 2 0.05"
TSUTYPES="--wm_type T2SU T2SUChroma T2SUDB T2SUrandcheck --collection_name t2su"
GSTYPES="--wm_type GSreference GSoptimised1 GSoptimised8 GSchroma"
python3 final_experiment_noisy.py $GSTYPES $GSARGS $NOISYTWO $NOISE
python3 final_experiment_noisy.py $TSUTYPES $GSARGS $NOISYTWO $NOISE
python3 final_experiment_noisy.py --wm_type PRC --exact_inversion $GSARGS $NOISYTWO $NOISE
python3 final_experiment_noisy.py --wm_type GSppReference --exact_inversion $GSARGS $NOISYTWO $NOISE

