# # ============== vLLM ==============
# export MODEL_NAME="Qwen3-4B-Instruct-2507"
# export MODEL_PATH="models/$MODEL_NAME"
# export MODEL_TYPE="vllm"
# export SERVE_PORT=8000
# export NUM_THREADS=16
# export ICL_MODE="10-shot"
# export DATA_SOURCES="diaasq_en c_stance_a isarcasmeval_taska semeval25_t11_track_a_chn"
# bash eval/eval_ood.sh


# ============== OpenAI ==============
export MODEL_TYPE="openai"
export DATA_SOURCES="diaasq_en c_stance_a isarcasmeval_taska semeval25_t11_track_a_chn"
export NUM_THREADS=256
export MODEL_NAME=""
export BASE_URL=""
export API_KEY=""
export ICL_MODE="10-shot"
export ICL_EXAMPLES_DIR="data/processed/ood"
export TEST_DATA_FILE="data/processed/test_data_mapping_ood.pkl"

bash eval/eval_ood.sh
