#!/bin/bash

# ---------------------------------------------------------------------------
# Inference launcher.
#
# Runs the 25 fold x seed inference jobs. By default the jobs are submitted
# through SLURM. To run locally instead, set LOCAL=1 below.
#
# Paths are declared here so they can be edited in one place, or overridden
# from the environment.
# ---------------------------------------------------------------------------

# Inference device. NOTE: the original configuration defaults to 'cpu'. Set
# DEVICE=cuda to run on GPU, which is what the paper's results used and what
# the README's hardware requirements refer to.
DEVICE="${DEVICE:-cpu}"
NUM_FOLDS=5
NUM_SEEDS=5

SAVED_PATH_ROOT="${SAVED_PATH_ROOT:-./checkpoints/copilot/ovtcgawhole/he_homo_multi_modal_survival_dist60_k10-ovtcga_diagnostic_frozen-1722267897}"
DO_EXPLANATION="${DO_EXPLANATION:-False}"

# Dataset to score. 'ov_parpi_full_20250509' is the cohort used in the paper.
DATASET_UNIQUE_NAME="${DATASET_UNIQUE_NAME:-he_homo_multi_modal_survival_dist60_k10}"
DATASET_NAME="${DATASET_NAME:-ov_parpi_full_20250509}"
SAVE_DIR="${SAVE_DIR:-./data_processed/he/survival/ov_parpi_full_20250509/multi_modal/homo/dist60_k10}"
DATA_DIR="${DATA_DIR:-./data/he/ov_parpi_full_20250509/multi_modal/dist60_k10}"

# SLURM resource request. Adjust the partition/gres flags to match your cluster.
GPU_FLAG="--gres=gpu:1"
SBATCH_MEM="${SBATCH_MEM:-300GB}"
SBATCH_CPUS="${SBATCH_CPUS:-5}"

# Set to 1 to execute jobs in the foreground instead of calling sbatch.
LOCAL="${LOCAL:-0}"

# Optional: shell snippet that activates your virtual environment. Leave empty
# if you rely on an already-activated environment.
ENV_SETUP="${ENV_SETUP:-}"

ORG_RUN_FILE_ROOT="inference_results/${DATASET_NAME}/jobs/"
ORG_LOG_FILE_ROOT="inference_results/${DATASET_NAME}/logs/"

mkdir -p "${ORG_RUN_FILE_ROOT}"
mkdir -p "${ORG_LOG_FILE_ROOT}"

for ((f=0; f<=NUM_FOLDS-1; f++))
do

    for ((s=0; s<=NUM_SEEDS-1; s++))
    do
        RUN_FILE_NAME="${ORG_RUN_FILE_ROOT}/run_fold_${f}_seed_${s}.sh"
        LOG_FILE_ROOT="${ORG_LOG_FILE_ROOT}/fold_${f}_seed_${s}.out"

        echo "${RUN_FILE_NAME}"
        echo '#!/bin/bash' > "${RUN_FILE_NAME}"
        if [ -n "${ENV_SETUP}" ]; then
            echo "source ${ENV_SETUP}" >> "${RUN_FILE_NAME}"
        fi
        echo "python run_pretrained_model.py --device ${DEVICE} --saved_path_root ${SAVED_PATH_ROOT} --do_explanation ${DO_EXPLANATION} --dataset_unique_name ${DATASET_UNIQUE_NAME} --save_dir ${SAVE_DIR} --data_dir ${DATA_DIR} --dataset_name ${DATASET_NAME} --fold ${f} --seed ${s}" >> "${RUN_FILE_NAME}"
        chmod +x "${RUN_FILE_NAME}"

        if [ "${LOCAL}" = "1" ]; then
            bash "${RUN_FILE_NAME}"
        else
            sbatch -J ${DATASET_NAME}_pret ${GPU_FLAG} --mem=${SBATCH_MEM} --cpus-per-task=${SBATCH_CPUS} --output=${LOG_FILE_ROOT} --error=${LOG_FILE_ROOT} "${RUN_FILE_NAME}"
        fi
    done
done