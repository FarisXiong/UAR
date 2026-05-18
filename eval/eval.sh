# Standard UAR evaluation script.
#
# Usage:
#   bash eval/eval.sh
#   MODEL_TYPE=openai MODEL_NAME=<model> API_KEY=<key> bash eval/eval.sh
#   MODEL_PATH=<local_model_path> MODEL_NAME=<name> bash eval/eval.sh
#
# Main environment variables:
#   MODEL_TYPE: vllm starts a local vLLM OpenAI-compatible server; openai uses a remote API.
#   MODEL_PATH: local model path used when MODEL_TYPE=vllm.
#   MODEL_NAME/API_KEY/BASE_URL: remote API configuration used when MODEL_TYPE=openai.
#   DATA_SOURCES: space-separated dataset list; defaults to STANDARD_UAR_DATA_SOURCES.
#   ICL_MODE/ICL_EXAMPLES_DIR/TEST_DATA_FILE: few-shot mode and data input configuration.
#   CONTEXT_WINDOW: context-window setting included in the experiment name.
#   OUTPUT_PATH: result JSON path.
#
# Outputs:
#   Results are written to outputs/evaluation/.
#   vLLM server logs are written to outputs/logs/evaluation/server/.
set +x
STANDARD_UAR_DATA_SOURCES="iemocap meld mteb_emotion goemotions lap res14 res15 res16 pstance semeval16_t6 vast covid19 ghosh semeval2018_t3_taska iacv1 iacv2"
export MODEL_PATH=${MODEL_PATH:-"models/Qwen2.5-7B-Instruct"}
export SERVE_PORT=${SERVE_PORT:-23457}
export SERVE_API_KEY=${SERVE_API_KEY:-"kkkfjidsnewkwwd"}
export MAX_MODEL_LEN=${MAX_MODEL_LEN:-32768}
export DATA_PARALLEL_SIZE=${DATA_PARALLEL_SIZE:-4}
export TENSOR_PARALLEL_SIZE=${TENSOR_PARALLEL_SIZE:-2}
export GPU_MEMORY_UTILIZATION=${GPU_MEMORY_UTILIZATION:-0.9}
export MODEL_TYPE=${MODEL_TYPE:-"vllm"}
export MODEL_NAME=${MODEL_NAME:-""}
export API_KEY=${API_KEY:-"EMPTY"}
export BASE_URL=${BASE_URL:-""}
export DATA_SOURCES=${DATA_SOURCES:-"${STANDARD_UAR_DATA_SOURCES}"}
export MAX_NEW_TOKENS=${MAX_NEW_TOKENS:-1024}
export TEMPERATURE=${TEMPERATURE:-0.0}
export TOP_P=${TOP_P:-1.0}
export ICL_MODE=${ICL_MODE:-"10-shot"}
export ICL_EXAMPLES_DIR=${ICL_EXAMPLES_DIR:-"data/processed/icl_examples_context_window_size_7"}
export TEST_DATA_FILE=${TEST_DATA_FILE:-"test_data_mapping_full.pkl"}
export CONTEXT_WINDOW=${CONTEXT_WINDOW:-"-1"}
DATA_SOURCES_FOR_NAME=$(echo "${DATA_SOURCES}" | tr ' ' '_')
export EXPERIMENT_NAME=${EXPERIMENT_NAME:-"${MODEL_NAME}_${DATA_SOURCES_FOR_NAME}_${ICL_MODE}_${TEMPERATURE}_${CONTEXT_WINDOW}"}
export NUM_THREADS=${NUM_THREADS:-64}
export OUTPUT_PATH=${OUTPUT_PATH:-"outputs/evaluation/results_${EXPERIMENT_NAME}.json"}
mkdir -p outputs/logs/evaluation/server
mkdir -p outputs/evaluation
export NCCL_P2P_DISABLE=1
SERVER_PID=""
start_vllm_server() {
    echo "Starting vLLM server..."
    nohup setsid python -m vllm.entrypoints.openai.api_server \
        --model ${MODEL_PATH} \
        --port ${SERVE_PORT} \
        --api-key ${SERVE_API_KEY} \
        --data-parallel-size ${DATA_PARALLEL_SIZE} \
        --tensor-parallel-size ${TENSOR_PARALLEL_SIZE} \
        --max-model-len ${MAX_MODEL_LEN} \
        --gpu-memory-utilization ${GPU_MEMORY_UTILIZATION} \
        --trust-remote-code > "outputs/logs/evaluation/server/${EXPERIMENT_NAME}.log" 2>&1 &
    SERVER_PID=$!
    echo "vLLM server started with PID: $SERVER_PID"
    echo "Waiting for server to start..."
    for i in {1..400}; do
        if curl -s http://localhost:${SERVE_PORT}/v1/models > /dev/null 2>&1 || \
           curl -s http://localhost:${SERVE_PORT}/health > /dev/null 2>&1; then
            echo "Server is ready!"
            return 0
        fi
        if [ $i -eq 400 ]; then
            echo "Error: Server failed to start after 400 attempts"
            stop_vllm_server
            return 1
        fi
        sleep 10
    done
}

stop_vllm_server() {
    echo "Stopping vLLM server..."
    if [ ! -z "$SERVER_PID" ]; then
        echo "Killing process group of PID: $SERVER_PID"
        PGID=$(ps -o pgid= -p $SERVER_PID 2>/dev/null | tr -d ' ')
        if [ ! -z "$PGID" ]; then
            kill -TERM -$PGID 2>/dev/null
            sleep 2
            if kill -0 $SERVER_PID 2>/dev/null; then
                echo "Force killing process group..."
                kill -KILL -$PGID 2>/dev/null
            fi
        else
            kill -TERM $SERVER_PID 2>/dev/null
            sleep 2
            if kill -0 $SERVER_PID 2>/dev/null; then
                kill -KILL $SERVER_PID 2>/dev/null
            fi
        fi
        wait $SERVER_PID 2>/dev/null
        SERVER_PID=""
    fi
    
    sleep 1
    
    if lsof -ti:${SERVE_PORT} >/dev/null 2>&1 || fuser ${SERVE_PORT}/tcp >/dev/null 2>&1; then
        echo "Warning: Port ${SERVE_PORT} may still be in use"
    else
        echo "vLLM server stopped successfully"
    fi
}

run_evaluation() {
    echo "Running evaluation..."
    
    eval_cmd="python eval/evaluate.py \
        --model_type ${MODEL_TYPE} \
        --max_new_tokens ${MAX_NEW_TOKENS} \
        --temperature ${TEMPERATURE} \
        --top_p ${TOP_P} \
        --output_path ${OUTPUT_PATH} \
        --icl_mode ${ICL_MODE} \
        --num_threads ${NUM_THREADS} \
        --context_window ${CONTEXT_WINDOW}"
    
    if [ ! -z "${ICL_EXAMPLES_DIR}" ]; then
        eval_cmd="${eval_cmd} --icl_examples_dir ${ICL_EXAMPLES_DIR}"
    fi
    
    if [ ! -z "${TEST_DATA_FILE}" ]; then
        eval_cmd="${eval_cmd} --test_data_file ${TEST_DATA_FILE}"
    fi
    
    if [ "${MODEL_TYPE}" == "vllm" ]; then
        eval_cmd="${eval_cmd} --server_url http://localhost:${SERVE_PORT}"
        if [ ! -z "${SERVE_API_KEY}" ]; then
            eval_cmd="${eval_cmd} --api_key ${SERVE_API_KEY}"
        fi
    elif [ "${MODEL_TYPE}" == "openai" ]; then
        if [ -z "${MODEL_NAME}" ]; then
            echo "Error: MODEL_NAME is required for OpenAI API"
            return 1
        fi
        if [ -z "${API_KEY}" ]; then
            echo "Error: API_KEY is required for OpenAI API"
            return 1
        fi
        eval_cmd="${eval_cmd} --model_name ${MODEL_NAME} --api_key ${API_KEY}"
        if [ ! -z "${BASE_URL}" ]; then
            eval_cmd="${eval_cmd} --base_url ${BASE_URL}"
        fi
    else
        echo "Error: Unsupported MODEL_TYPE: ${MODEL_TYPE}. Must be 'vllm' or 'openai'"
        return 1
    fi
    
    if [ ! -z "${DATA_SOURCES}" ]; then
        eval_cmd="${eval_cmd} --data_sources ${DATA_SOURCES}"
    fi
    
    eval ${eval_cmd}
    return $?
}


main() {
    local eval_exit_code=0
    
    if [ "${MODEL_TYPE}" == "vllm" ]; then
        echo "Model type is vllm, starting local vLLM server..."
        if ! start_vllm_server; then
            echo "Failed to start vLLM server"
            exit 1
        fi
        trap stop_vllm_server EXIT INT TERM
    elif [ "${MODEL_TYPE}" == "openai" ]; then
        echo "Model type is openai, using remote API (no local server needed)"
    else
        echo "Error: Unsupported MODEL_TYPE: ${MODEL_TYPE}. Must be 'vllm' or 'openai'"
        exit 1
    fi
    
    if ! run_evaluation; then
        eval_exit_code=1
        echo "Evaluation failed"
    else
        echo "Evaluation completed successfully!"
    fi
    
    if [ "${MODEL_TYPE}" == "vllm" ]; then
        stop_vllm_server
        trap - EXIT INT TERM
    fi
    
    exit $eval_exit_code
}


main
