#!/bin/bash
#SBATCH --job-name fold_0_seed_0
#SBATCH --output ./logs/fold_0_seed_0/out.out
#SBATCH --error ./logs/fold_0_seed_0/out.err
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --mem=80GB

# ---------------------------------------------------------------------------
# Paths — override these in your environment, or edit them here.
# ---------------------------------------------------------------------------
DATA_DIR="${DATA_DIR:-./data/he/ovtcga_diagnostic_frozen/multi_modal/dist60_k10}"
DATASET_SAVE_DIR="${DATASET_SAVE_DIR:-./data_processed/he/survival/ovtcga_diagnostic_frozen/multi_modal/homo/dist60_k10}"
SAVE_DIR="${SAVE_DIR:-./checkpoints/fold_0_seed_0}"

# for reproducability purposes
export CUBLAS_WORKSPACE_CONFIG=":4096:8"

# Experiment tracking is opt-in. To enable Weights & Biases, export your own
# credentials before submitting, e.g.:
#   export WANDB_API_KEY=...        # never commit this value
#   export WANDB_ENTITY=...        # your W&B user or team name
# Tracking is disabled by default via the --wandb/--neptune flags below.

torchrun --nproc_per_node 1 \
  --rdzv_backend=c10d \
  --rdzv_endpoint=localhost:0 \
  multi_modal_train.py \
  --data_dir "${DATA_DIR}" \
  --lr 0.02 \
  --iteration 4800 \
  --validation_interval 0 \
  --fold 5 \
  --fold_number 0 \
  --cuda true \
  --optim adamw \
  --worker_count 7 \
  --job_name he_homo_multi_modal_survival_dist60_k10-ovtcga_diagnostic_frozen-1722267897 \
  --arch pathomic \
  --input_dim 512 \
  --batch_size 6 \
  --slurm_job_id "$SLURM_JOB_ID" \
  --save_dir "${SAVE_DIR}" \
  --distributed false \
  --dataset_unique_name he_homo_multi_modal_survival_dist60_k10 \
  --dataset_save_dir "${DATASET_SAVE_DIR}" \
  --tags he homo multi_modal ovtcga_diagnostic_frozen separation \
  --neptune false \
  --wandb false \
  --modalities he \
  --weight_sharing false \
  --combinator_weight_sharing false \
  --combinator_type simple \
  --transformer_cls_token false \
  --transformer_pool mean \
  --transformer_n_head 4 \
  --transformer_pos true \
  --single_modal_combinator_type attention \
  --edge_weighting similarity_attention \
  --subtypes "high-grade serous" \
  --conv_type "conv" \
  --distance_feature false \
  --batch_censor_portion none \
  --dcl false \
  --seed 0 \
  --multi_stage_loss 0 \
  --weight_decay 0.00001 \
  --learnable_skip_connection false \
  --node_drop 0.4 \
  --temprature false \
  --interval_loss chen \
  --bin_count 4 \
  --train_only_transform true \
  --instance_drop 10 \
  --multi_mode_norm none \
  --mid_relu false \
  --dataset_name ovtcga_diagnostic_frozen \
  --single_combinator_weight_sharing false \
  --rotation_aug true \
  --position_encoding randla_addition \
  --preconv true \
  --dynamic_graph 6 \
  --dynamic_graph_expansion_scale 1 \
  --expansion_pos_encoding false \
  --pair_norm false \
  --pooling_type sag \
  --pooling_ratio 0.3 \
  --layer_sharing false \
  --gated_attention simple_mean \
  --intra_sharing false \
  --heldout false \
  --expansion_dim_factor 1 \
  --plot_graph false \
  --similarity_encoding false \
  --hierarchical_attention true \
  --n_layers 6 \
  --fully_connected false \
  --nhid 128 \
  --graph_dim 64 \
  --gradient_accumulation 40 \
  --multi_block 2 \
  --single_layer_preconv false \
  --mutual_waterfall false \
  --amp_type fp32 \
  --neighbor_sampling false \
  --fixed_cache_size none \
  --external_heldout natgen \
  --classification_field none \
  --n_classes 2 \
  --task survival \
  --trial_run false \
  --test_batch_size 1 \
  --test_worker_count 1 \
  --heldout_batch_size 1 \
  --heldout_worker_count 1
