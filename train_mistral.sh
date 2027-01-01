# Trains the MedMark split and preference networks on HealthSearchQA with
# Mistral-7B, for the operating point with the preference score initialized at
# 5.0 (released as ckpt/0.1_5.0.pth).
#
# Run: nohup bash train_mistral.sh > train_5.0.log &
#
# The trade-off parameter of the paper is lambda = 1 / (500 * z_score_factor),
# so z_score_factor=2e-3 is lambda = 1. A checkpoint is written every
# log_freq steps to ckpt/Mistral/; pick the step on the validation split.
RUN_NAME=gumbel_scale_100_delta_5.0

echo "Running training: $RUN_NAME"

CUDA_VISIBLE_DEVICES=0 python train_mistral.py \
    --model_name_or_path=mistralai/Mistral-7B-Instruct-v0.2 \
    --model_STS_name_or_path=Salesforce/SFR-Embedding-2_R \
    --dtype=fp16 \
    --fix_gamma=False \
    --scale=100 \
    --max_new_tokens=100 \
    --prompt_tokens=100 \
    --run_name=$RUN_NAME \
    --wandb=False \
    --verbose=False \
    --batch_size=8 \
    --ckpt_dir=ckpt \
    --lr=3e-5 \
    --adaptor=LSTM \
    --layer_gamma=2 \
    --layer_delta=2 \
    --init_val_gamma=0.1 \
    --init_val_delta=5.0 \
    --log_z_score=False \
    --z_score_factor=2e-3 \
    --optimizer=Adam \
    --epochs=3 \
    --log_ckpt=True \
    --log_freq=100
# Notes:
# layer_gamma and layer_delta are only used when adaptor=MLP
