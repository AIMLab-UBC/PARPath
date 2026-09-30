#!/bin/bash

# ---------------------------------------------------------------------------
# Graph generation launcher.
#
# Builds the nuclei graphs used as model input. By default the job is submitted
# through SLURM; set LOCAL=1 to run it in the foreground.
#
# Edit ROOT to point at the directory described in the README, which must
# contain a `patches/` subdirectory and a `hovernet/` subdirectory.
# ---------------------------------------------------------------------------

ROOT="${ROOT:-./data/TCGA-OV}"

# Optional path to a self-supervised feature extractor. Leave empty to use the
# ImageNet-pretrained ResNet-34 below.
SELF_SUPERVISED_PATH="${SELF_SUPERVISED_PATH:-}"

f=${ROOT}

MAX_DIST=60
HANDCRAFT=false
DEEP="resnet34"
if [[ ! -z "$SELF_SUPERVISED_PATH" ]]; then
  DEEP=${SELF_SUPERVISED_PATH}
  EMBED='selfsupervised'
else
  EMBED=$DEEP
fi
IMG_EXT=".zip"
MASK_EXT=".h5"
K=10
LOC=false
PATCH_SIZE=72
NAME=$(basename $f)
MINAREA=10
STORE_CELL_IMAGES=false
OUTPUT=${ROOT}/graph_maxdist${MAX_DIST}_hand${HANDCRAFT}_deep${EMBED}_loc${LOC}_MINAREA${MINAREA}_k${K}_separatecell${STORE_CELL_IMAGES}
CPUS="${CPUS:-40}"
JOB_FILE_NAME=${OUTPUT}/run_${NAME}.sh

# SLURM resources. Adjust the partition to match your cluster.
SBATCH_PARTITION="${SBATCH_PARTITION:-gpu}"
SBATCH_MEM="${SBATCH_MEM:-180GB}"

# Set to 1 to run in the foreground instead of calling sbatch.
LOCAL="${LOCAL:-0}"


echo "Output directory: " $OUTPUT

mkdir -p $OUTPUT

echo "Running" $NAME

echo """#!/bin/bash
#SBATCH --job-name ${NAME}
#SBATCH --ntasks ${CPUS}
#SBATCH --output ${OUTPUT}/out.out
#SBATCH --error ${OUTPUT}/out.err
#SBATCH -p ${SBATCH_PARTITION}
#SBATCH --mem ${SBATCH_MEM}

python graph_generation.py \
  --image_path ${f}/patches/ \
  --instance_mask_path ${f}/hovernet \
  --save_path ${OUTPUT}/graphs \
  --num_cell_types 0 \
  --graph_max_distance $MAX_DIST \
  --handcraft_features ${HANDCRAFT} \
  --deep_feature_arch ${DEEP} \
  --add_location ${LOC} \
  --workers $((CPUS * 2)) \
  --cell_min_area ${MINAREA} \
  --graph_k ${K} \
  --instance_mask_extension ${MASK_EXT} \
  --image_extension ${IMG_EXT} \
  --patch_size ${PATCH_SIZE} \
  --num_feature_workers 6

""" > ${JOB_FILE_NAME}

echo ${JOB_FILE_NAME}

if [ "${LOCAL}" = "1" ]; then
    bash ${JOB_FILE_NAME}
else
    sbatch ${JOB_FILE_NAME}
fi