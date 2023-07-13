function set_problem_args() {
    J=${J:-1.0}
    h=${h:-1.0}

    if [ "$BC" = "pbc" ]; then
        BC_ARGS="--pbc"
    else
        BC_ARGS="--no-pbc"
    fi
    case "$HAM" in
        "niIsing1D")
            PROBLEM="niIsing1D${BC}J${J}"
            PROBLEM_ARGS="--problem=niIsing1D --J=${J} ${BC_ARGS}"
            ;;
        "Ising1D")
            PROBLEM="Ising1D${BC}J${J}h1.0"
            PROBLEM_ARGS="--problem=Ising1D --J=${J} --h=${h} ${BC_ARGS}"
            ;;
        "Ising2D")
            PROBLEM="Ising1D${BC}J${J}h2.0"
            PROBLEM_ARGS="--problem=Ising2D --J=${J} --h=${h} ${BC_ARGS}"
            ;;
        "Heis1D")
            PROBLEM="Heis1D${BC}J${J}"
            PROBLEM_ARGS="--problem=Heis1D --J=${J} ${BC_ARGS} --signrule --totalsz=0"
            ;;
        "Heis2D")
            PROBLEM="Heis2D${BC}J${J}"
            PROBLEM_ARGS="--problem=Heis2D --J=${J} ${BC_ARGS} --signrule --totalsz=0"
            ;;
        "XY2D")
            PROBLEM="XY2D${BC}J${J}"
            PROBLEM_ARGS="--problem=XY2D --J=${J} ${BC_ARGS} --totalsz=0"
            ;;
    esac
    echo "$PROBLEM_ARGS"
}



function set_sampler_pure_args() {
    SAMPLER=${SAMPLER:-"LOCAL"}
    NCHAINS=${NCHAINS:-8}
    case "$SAMPLER" in
        "LOCAL")
            SA_NAME="Local"
            SA_ARGS="--local_sampler"
            ;;
        "EXCHANGE")
            SA_NAME="Ex"
            SA_ARGS="--no-local_sampler --exchange_sampler"
            ;;
        "HAM")
            SA_NAME="Ham"
            SA_ARGS="--no-local_sampler --ham_sampler"
            ;;
        "EXACT")
            SA_NAME="Exact"
            SA_ARGS="--no-local_sampler --exact_sampler"
            ;;
    esac
    SAMPLER_COMMON_ARGS="--nchains=${NCHAINS} --nsamples=${NSAMPLES}"
    SAMPLER="${SA_NAME}nc${NCHAINS}ns${NSAMPLES}"
    SAMPLER_ARGS="${SA_ARGS} ${SAMPLER_COMMON_ARGS}"
    echo "$SAMPLER_ARGS"
}

function set_optimizer_args() {
    LR=${LR:-0.01}
    NITERS=${NITERS:-2000}
    NITERSLOAD=${NITERSLOAD:-0}
    CONTINUE_NITERS=${CONTINUE_NITERS:-0}
    PRECONDITIONER=${PRECONDITIONER:-False}
    OUTFILE_POSTFIX=""
    CONTINUE_ARGS=""
    if [ "$CONTINUE_NITERS" -gt 0 ]; then
        OUTFILE_POSTFIX="_continue${CONTINUE_NITERS}"
        CONTINUE_ARGS="--continue_niters=${CONTINUE_NITERS}"
    fi

    if [ "$PRECONDITIONER" = "True" ]; then
        DIAGSHIFT=${DIAGSHIFT:-0.01}
        OP_PREFIX="SRlr${LR}diagshift${DIAGSHIFT}"
        OP_ARGS="--lr=${LR} --diagshift=${DIAGSHIFT} --use_sr"
    else
        OP_PREFIX="Adamlr${LR}"
        OP_ARGS="--lr=${LR}"
    fi
    OPTIMIZER_ARGS="${OP_ARGS} --niters=${NITERS} --niters_load_from=${NITERSLOAD} ${CONTINUE_ARGS}"
    if [ "$SCHEDULER" = "True" ]; then
        OPTIMIZER_ARGS="${OPTIMIZER_ARGS} --use_scheduler"
    fi
    OP="${OP_PREFIX}niters${NITERS}"
    echo "$OPTIMIZER_ARGS"
}


function set_variation_state_args() {
    # Add general arguments
    GENERAL_ARGS="--dtype=float64 --cpu"

    # Add filename argument
    FILENAME=${FILENAME:-""}
    FILENAME_ARG=""
    if [ ! -z "$FILENAME" ]; then
        FILENAME_ARG="--filename='${FILENAME}'"
    fi

    # Add chunk_size argument
    NCHUNKS=${NCHUNKS:-0}
    CHUNK_SIZE_ARG=""
    if [ "$NCHUNKS" -gt 0 ]; then
        CHUNK_SIZE_ARG="--chunk_size=${NCHUNKS}"
    fi


    # Add evaluate argument
    EVAL_MODE=${EVAL_MODE:-False}
    NSAMPLES_EVAL=${NSAMPLES_EVAL:-8192}
    EVAL_ARGS=""
    if [ "$EVAL_MODE" = "True" ]; then
        EVAL_ARGS="--evaluate_mode --chunk_size_eval=${NCHUNKS_EVAL} --nsamples_eval=${NSAMPLES_EVAL}"
    fi

    VQS_ARGS="${GENERAL_ARGS} ${FILENAME_ARG} ${CHUNK_SIZE_ARG} ${EVAL_ARGS}"
    echo "$VQS_ARGS"
}


function set_model_pure_args() {
    MODEL=${MODEL:-"RBM"}
    
    # Add load from smaller model argument
    DLOAD=${DLOAD:-0}
    case "$MODEL" in
        "RBM")
            MODEL_SUFFIX="a${ALPHA}"
            MODEL_ARGS="RBM --alpha_rbm=${ALPHA} --vb --hb"
            ;;
        "MPS")
            MODEL_SUFFIX="bd${D}"
            MODEL_ARGS="MPS --bond_dim_mps=${D}"
            ;;
        "LiftedSBS")
            MODEL_SUFFIX="bd${D}"
            MODEL_ARGS="LiftedSBS --bond_dim_liftedsbs=${D} --bond_dim_liftedsbs_load_from=${DLOAD}"
            ;;
        "SnakeSBS")
            MODEL_SUFFIX="s${NUM_STRS}bd${D}"
            MODEL_ARGS="SnakeSBS --bond_dim_snakesbs=${D} --num_strings_snakesbs=${NUM_STRS} --bond_dim_snakesbs_load_from=${DLOAD}"
            ;;
    esac
    echo "$MODEL_ARGS"
}

