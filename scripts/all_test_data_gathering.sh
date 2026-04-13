#!/usr/bin/env bash
set -euo pipefail

# Usage: ./run_all.sh <start_index> <end_index> <cuda_id>
export CUDA_VISIBLE_DEVICES="$3"

all_models=("Informer")
start_index="$1"
end_index="$2"
models=("${all_models[@]:$start_index:$((end_index - start_index + 1))}")

# One-level under ./data; filenames as seen in your tree (Environment handled specially)
domains=(
  Agriculture Climate Economy Energy Environment Public_Health 
         Security SocialGood Traffic)
files=( 
        "US_RetailBroilerComposite_Month.csv"
        "US_precipitation_month.csv"
        "US_TradeBalance_Month.csv"
        "US_GasolinePrice_Week.csv"
        "NewYork_AQI_Day.csv"                  # placeholder; we'll resolve from .rar → .csv
        "US_FLURATIO_Week.csv"
        "US_FEMAGrant_Month.csv"
        "Unadj_UnemploymentRate_ALL_processed.csv"
        "US_VMT_Month.csv" )


# Frequency per domain (drives window sizes)
freqs=(monthly monthly monthly weekly daily weekly monthly monthly monthly)
# Window presets by frequency
set_windows_for_freq() {
  local f="$1"
  case "$f" in
    daily)
      # lookback 96, label 48, horizons [48, 96, 192, 336]
      SEQ_LEN=96; LABEL_LEN=48; PRED_LENS=(48 96 192 336)
      ;;
    weekly)
      # lookback 36, label 18, horizons [12, 24, 36, 48]
      SEQ_LEN=36; LABEL_LEN=18; PRED_LENS=(12 24 36 48)
      ;;
    monthly)
      # lookback 8, label 4, horizons [6, 8, 10, 12]
      SEQ_LEN=8; LABEL_LEN=4; PRED_LENS=(6 8 10 12)
      ;;
    *)
      echo "Unknown frequency: $f" >&2; exit 1
      ;;
  esac
}


pred_global=(12 24 36 48)   # unused now; kept for reference
seeds=(2021)
use_fullmodel=0

for seed in "${seeds[@]}"; do
  for model_name in "${models[@]}"; do
    for idx in "${!domains[@]}"; do
      domain="${domains[$idx]}"
      root="./data/${domain}"

      # Resolve data file (Environment via .rar)
      data_file="${files[$idx]}"
      if [[ "$data_file" == "__ENVIRONMENT__" ]]; then
        data_file="$(resolve_environment_csv)"
      fi

      # Sanity check
      if [[ ! -f "${root}/${data_file}" ]]; then
        echo "Missing: ${root}/${data_file}" >&2
        exit 1
      fi

      # Frequency-specific windows
      set_windows_for_freq "${freqs[$idx]}"

      for pred_len in "${PRED_LENS[@]}"; do
        echo "Run | model=${model_name} | domain=${domain} | freq=${freqs[$idx]} | pred_len=${pred_len} | seq=${SEQ_LEN} | label=${LABEL_LEN}"
        python -u run.py \
          --task_name long_term_forecast \
          --is_training 1 \
          --root_path "${root}" \
          --data_path "${data_file}" \
          --model_id "${domain}_${seed}_${SEQ_LEN}_${pred_len}_fullLLM_${use_fullmodel}" \
          --train_epochs 1 \
          --model "${model_name}" \
          --data custom \
          --features M \
          --seq_len "${SEQ_LEN}" \
          --label_len "${LABEL_LEN}" \
          --pred_len "${pred_len}" \
          --des 'Exp' \
          --seed "${seed}" \
          --type_tag "#F#" \
          --text_len 4 \
          --prompt_weight 0.1 \
          --pool_type "avg" \
          --save_name "result_health_bert" \
          --llm_model BERT \
          --huggingface_token 'NA' \
          --use_fullmodel "${use_fullmodel}"
      done
    done
  done
done
