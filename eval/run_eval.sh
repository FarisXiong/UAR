# =============================================================================
# Standard UAR 16 in-domain datasets evaluation entrypoint.
# Test set: data/processed/test_data_mapping_full.pkl
# ICL pool: data/processed/main_10-shot/*.json
# =============================================================================

export DATA_SOURCES="iemocap meld mteb_emotion goemotions lap res14 res15 res16 pstance semeval16_t6 vast covid19 ghosh semeval2018_t3_taska iacv1 iacv2"
export CONTEXT_WINDOW=${CONTEXT_WINDOW:-7}
export ICL_EXAMPLES_DIR=${ICL_EXAMPLES_DIR:-"data/processed/main_10-shot"}
export ICL_MODE=${ICL_MODE:-"10-shot"}
export TEST_DATA_FILE=${TEST_DATA_FILE:-"test_data_mapping_full.pkl"}


export MODEL_TYPE=${MODEL_TYPE:-"openai"}

if [ "${MODEL_TYPE}" = "vllm" ]; then
    export MODEL_NAME=${MODEL_NAME:-"Qwen2.5-7B-Instruct"}
    export MODEL_PATH=${MODEL_PATH:-"Qwen/Qwen2.5-7B-Instruct"}
    export NUM_THREADS=${NUM_THREADS:-16}
    export SERVE_PORT=${SERVE_PORT:-15740}
elif [ "${MODEL_TYPE}" = "openai" ]; then
    export NUM_THREADS=${NUM_THREADS:-32}
    export MODEL_NAME=${MODEL_NAME:-"qwen3.5-35b-a3b"}
    export BASE_URL=${BASE_URL:?Please set BASE_URL before running eval/run_eval.sh}
    export API_KEY=${API_KEY:?Please set API_KEY before running eval/run_eval.sh}
else
    echo "Error: unsupported MODEL_TYPE=${MODEL_TYPE}; expected 'vllm' or 'openai'"
    exit 1
fi

bash eval/eval.sh
