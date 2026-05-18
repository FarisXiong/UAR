# OOD UAR evaluation script.
#
# Usage:
#   bash eval/eval_ood.sh
#   MODEL_TYPE=openai MODEL_NAME=<model> API_KEY=<key> bash eval/eval_ood.sh
#   MODEL_PATH=<local_model_path> MODEL_NAME=<name> bash eval/eval_ood.sh
#
# Main environment variables:
#   MODEL_TYPE: vllm starts a local vLLM OpenAI-compatible server; openai uses a remote API.
#   MODEL_PATH: local model path used when MODEL_TYPE=vllm.
#   MODEL_NAME/API_KEY/BASE_URL: remote API configuration used when MODEL_TYPE=openai.
#   DATA_SOURCES: space-separated OOD dataset list; must be in SUPPORTED_DATA_SOURCES.
#   ICL_MODE/ICL_EXAMPLES_DIR/TEST_DATA_FILE: few-shot mode and OOD data input configuration.
#   OUTPUT_PATH: result JSON path.
#
# Outputs:
#   Results are written to outputs/evaluation_ood/.
#   vLLM server logs are written to outputs/logs/evaluation_ood/server/.
set -x
export MODEL_PATH=${MODEL_PATH:-"models/Qwen2.5-7B-Instruct"}
export SERVE_PORT=${SERVE_PORT:-23457}
export SERVE_API_KEY=${SERVE_API_KEY:-"EMPTY"}
export MAX_MODEL_LEN=${MAX_MODEL_LEN:-32768}
export DATA_PARALLEL_SIZE=${DATA_PARALLEL_SIZE:-4}
export TENSOR_PARALLEL_SIZE=${TENSOR_PARALLEL_SIZE:-2}
export GPU_MEMORY_UTILIZATION=${GPU_MEMORY_UTILIZATION:-0.9}
export MODEL_TYPE=${MODEL_TYPE:-"vllm"}
export MODEL_NAME=${MODEL_NAME:-""}
export API_KEY=${API_KEY:-""}
export BASE_URL=${BASE_URL:-""}
export DATA_SOURCES=${DATA_SOURCES:-"diaasq_en c_stance_a isarcasmeval_taska semeval25_t11_track_a_chn"}
export MAX_NEW_TOKENS=${MAX_NEW_TOKENS:-1024}
export TEMPERATURE=${TEMPERATURE:-0.0}
export TOP_P=${TOP_P:-1.0}
export ICL_MODE=${ICL_MODE:-"10-shot"}
export ICL_EXAMPLES_DIR=${ICL_EXAMPLES_DIR:-"data/processed/ood"}
export TEST_DATA_FILE=${TEST_DATA_FILE:-"data/processed/test_data_mapping_ood.pkl"}
SUPPORTED_DATA_SOURCES="diaasq_en c_stance_a isarcasmeval_taska semeval25_t11_track_a_chn"

validate_data_sources() {
    for data_source in ${DATA_SOURCES}; do
        case " ${SUPPORTED_DATA_SOURCES} " in
            *" ${data_source} "*) ;;
            *)
                echo "Error: Unsupported OOD data source: ${data_source}"
                echo "Supported OOD data sources: ${SUPPORTED_DATA_SOURCES}"
                return 1
                ;;
        esac
    done
}

if ! validate_data_sources; then
    exit 1
fi

DATA_SOURCES_FOR_NAME=$(echo "${DATA_SOURCES}" | tr ' ' '_')
export EXPERIMENT_NAME=${EXPERIMENT_NAME:-"${MODEL_NAME}_${DATA_SOURCES_FOR_NAME}_${ICL_MODE}_${TEMPERATURE}"}
export NUM_THREADS=${NUM_THREADS:-64}
export OUTPUT_PATH=${OUTPUT_PATH:-"outputs/evaluation_ood/results_${EXPERIMENT_NAME}.json"}
mkdir -p outputs/logs/evaluation_ood/server
mkdir -p outputs/evaluation_ood
export NCCL_P2P_DISABLE=1
SERVER_PID=""
start_vllm_server() {
    echo "Starting vLLM server (OOD)..."
    nohup setsid python -m vllm.entrypoints.openai.api_server \
        --model ${MODEL_PATH} \
        --port ${SERVE_PORT} \
        --api-key ${SERVE_API_KEY} \
        --data-parallel-size ${DATA_PARALLEL_SIZE} \
        --tensor-parallel-size ${TENSOR_PARALLEL_SIZE} \
        --max-model-len ${MAX_MODEL_LEN} \
        --gpu-memory-utilization ${GPU_MEMORY_UTILIZATION} \
        --trust-remote-code > "outputs/logs/evaluation_ood/server/${EXPERIMENT_NAME}.log" 2>&1 &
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
        PGID=$(ps -o pgid= -p $SERVER_PID 2>/dev/null | tr -d ' ')
        if [ ! -z "$PGID" ]; then
            kill -TERM -$PGID 2>/dev/null
            sleep 2
            if kill -0 $SERVER_PID 2>/dev/null; then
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
    echo "Running OOD evaluation..."
    eval_cmd="python eval/evaluate_ood.py \
        --model_type ${MODEL_TYPE} \
        --max_new_tokens ${MAX_NEW_TOKENS} \
        --temperature ${TEMPERATURE} \
        --top_p ${TOP_P} \
        --output_path ${OUTPUT_PATH} \
        --icl_mode ${ICL_MODE} \
        --num_threads ${NUM_THREADS}"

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
        if ! start_vllm_server; then
            echo "Failed to start vLLM server"
            exit 1
        fi
        trap stop_vllm_server EXIT INT TERM
    elif [ "${MODEL_TYPE}" == "openai" ]; then
        echo "Using remote OpenAI API (no local server needed)"
    else
        echo "Error: Unsupported MODEL_TYPE: ${MODEL_TYPE}"
        exit 1
    fi

    if ! run_evaluation; then
        eval_exit_code=1
    fi

    if [ "${MODEL_TYPE}" == "vllm" ]; then
        stop_vllm_server
        trap - EXIT INT TERM
    fi
    exit $eval_exit_code
}

main
