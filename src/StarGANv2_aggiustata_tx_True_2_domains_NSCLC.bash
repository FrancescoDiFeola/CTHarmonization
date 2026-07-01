#!/usr/bin/env bash
#SBATCH -A NAISS2023-5-493 -p alvis
#SBATCH -N 1 --gpus-per-node=A100:3  # qui selezioni il tipo di gpu ed il numero
#SBATCH -t 7-00:00:00  # tempo di calcolo (massimo 167 ore == 7 giorni)
# Output files
#SBATCH --error=./error/job_%J.err  # file di error 
#SBATCH --output=./output/out_%J.out  # file di output
# Mail me1SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=ludovica.pompilio@umu.se  # qui la tua mail umu

# Load modules
module purge
module load PyTorch-bundle/1.12.1-foss-2022a-CUDA-11.7.0
module load scikit-image/0.19.3-foss-2022a
module load scikit-learn/1.1.2-foss-2022a

# Activate venv
cd /mimer/NOBACKUP/groups/snic2022-5-277/pompilio/venv
source bin/activate

# Executes the code (path alla tua directory)
cd /mimer/NOBACKUP/groups/snic2022-5-277/pompilio/StarGANv2_aggiustata_manage_checkpoint

# Train HERE YOU RUN YOUR PROGRAM
python3 ./main_2_domains_NSCLC.py --num_domains 2 --mode train --w_hpf 1 \
                  --lambda_reg 1 --lambda_sty 1 --lambda_ds 1 --lambda_cyc 1 --lambda_tx 1 --num_outs_per_domain 2 \
                  --texture_loss True \
                  --train_img_dir '/mimer/NOBACKUP/groups/snic2022-5-277/pompilio/Datasets/NSCLC-Radiomics-selected/train' \
                  --val_img_dir '/mimer/NOBACKUP/groups/snic2022-5-277/pompilio/Datasets/NSCLC-Radiomics-selected/valid' \
                  --src_dir '/mimer/NOBACKUP/groups/snic2022-5-277/pompilio/Datasets/NSCLC-Radiomics-selected/test' \
                  --ref_dir '/mimer/NOBACKUP/groups/snic2022-5-277/pompilio/Datasets/NSCLC-Radiomics-selected/test'
deactivate
