function set_problem_args() {
    J=${J:-1.0}
    Jc=${Jc:-1.0}
    h=${h:-1.0}
    totsz=${totsz:-0}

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
            PROBLEM="Ising1D${BC}J${J}h${h}"
            PROBLEM_ARGS="--problem=Ising1D --J=${J} --h=${h} ${BC_ARGS}"
            ;;
        "Ising2D")
            PROBLEM="Ising2D${BC}J${J}h${h}"
            PROBLEM_ARGS="--problem=Ising2D --J=${J} --h=${h} ${BC_ARGS}"
            ;;
        "Heis1D")
            PROBLEM="Heis1D${BC}J${J}"
            PROBLEM_ARGS="--problem=Heis1D --J=${J} ${BC_ARGS} --signrule"
            ;;
        "Heis2D")
            PROBLEM="Heis2D${BC}J${J}"
            # PROBLEM_ARGS="--problem=Heis2D --J=${J} ${BC_ARGS} --signrule"
            PROBLEM_ARGS="--problem=Heis2D --J=${J} ${BC_ARGS}"
            ;;
        "XY2D")
            PROBLEM="XY2D${BC}J${J}"
            PROBLEM_ARGS="--problem=XY2D --J=${J} ${BC_ARGS}"
            ;;
        "CSL2D")
            PROBLEM="CSL2D${BC}J${J}Jc${Jc}"
            PROBLEM_ARGS="--problem=CSL2D --J=${J} --Jc=${Jc} ${BC_ARGS}"
            ;;
    esac
    if [ "$totsz" -gt 0 ]; then
        PROBLEM_ARGS="${PROBLEM_ARGS} --totalsz=0"
    fi

    PROBLEM_ARGS="--n=${N} ${PROBLEM_ARGS}"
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
    
    DECREASELR=${DECREASELR:-False}
    if [ "$DECREASELR" = "True" ]; then
        SAMPLER_ARGS="${SAMPLER_ARGS} --decrease_lr"
    fi

    echo "$SAMPLER_ARGS"
}


function set_sampler_mixed_args() {
    SAMPLER=${SAMPLER:-"LOCAL"}
    NCHAINS=${NCHAINS:-2048}
    NCHAINS_DIAG=${NCHAINS_DIAG:-1024}
    case "$SAMPLER" in
        "CustomLOCAL")
            SA_NAME="CustomLocal"
            SA_ARGS="--custom_sampler"
            ;;
        "CustomLOCALpEXCHANGE")
            SA_NAME="CustomLocalpEx"
            SA_ARGS="--no-custom_sampler --localpexchange_sampler"
            ;;
        "LOCAL")
            SA_NAME="CustomLocal"
            SA_ARGS="--custom_sampler"
            ;;
        "EXCHANGE")
            SA_NAME="Ex"
            SA_ARGS="--no-custom_sampler --exchange_sampler"
            ;;
        "HAM")
            SA_NAME="Ham"
            SA_ARGS="--no-custom_sampler --ham_sampler"
            ;;
        "EXACT")
            SA_NAME="Exact"
            SA_ARGS="--no-custom_sampler --exact_sampler"
            ;;
    esac
    SAMPLER_COMMON_ARGS="--nchains=${NCHAINS} --nchains_diag=${NCHAINS_DIAG} --nsamples=${NSAMPLES} --nsamples_diag=${NSAMPLES_DIAG}"
    SAMPLER="${SA_NAME}nc${NCHAINS}ncd${NCHAINS_DIAG}ns${NSAMPLES}nsd${NSAMPLES_DIAG}"
    SAMPLER_ARGS="${SA_ARGS} ${SAMPLER_COMMON_ARGS}"
    
    DECREASELR=${DECREASELR:-False}
    if [ "$DECREASELR" = "True" ]; then
        SAMPLER_ARGS="${SAMPLER_ARGS} --decrease_lr"
    fi
    
    echo "$SAMPLER_ARGS"
}

function set_optimizer_args() {
    LR=${LR:-0.01}
    NITERS=${NITERS:-2000}
    NITERSLOAD=${NITERSLOAD:-0}
    NITERS_CONTINUE=${NITERS_CONTINUE:-0}
    PRECONDITIONER=${PRECONDITIONER:-False}

    OUTFILE_SUFFIX=""
    CONTINUE_ARGS=""
    if [ "$NITERS_CONTINUE" -gt 0 ]; then
        OUTFILE_SUFFIX="_continue${NITERS_CONTINUE}"
        CONTINUE_ARGS="--niters_continue=${NITERS_CONTINUE}"
        
        LR_CONTINUE=${LR_CONTINUE:-0}
        if (( $(echo "$LR_CONTINUE > 0" | bc -l) )); then
            CONTINUE_ARGS="${CONTINUE_ARGS} --lr_continue=${LR_CONTINUE}"
        fi
        
        DIAGSHIFT_CONTINUE=${DIAGSHIFT_CONTINUE:-0}
        if (( $(echo "$DIAGSHIFT_CONTINUE > 0" | bc -l) )); then
            CONTINUE_ARGS="${CONTINUE_ARGS} --diag_shift_continue=${DIAGSHIFT_CONTINUE}"
        fi
        if [ "$INCR_SAMPLES" = "True" ]; then
            CONTINUE_ARGS="${CONTINUE_ARGS} --increase_samples"
        fi
    fi

    LR_CONTINUE=${LR_CONTINUE:-0}
    if (( $(echo "$LR_CONTINUE > 0" | bc -l) )); then
        CONTINUE_ARGS="${CONTINUE_ARGS} --lr_continue=${LR_CONTINUE}"
    fi
    
    DIAGSHIFT_CONTINUE=${DIAGSHIFT_CONTINUE:-0}
    if (( $(echo "$DIAGSHIFT_CONTINUE > 0" | bc -l) )); then
        CONTINUE_ARGS="${CONTINUE_ARGS} --diag_shift_continue=${DIAGSHIFT_CONTINUE}"
    fi

    if [ "$PRECONDITIONER" = "True" ]; then
        DIAGSHIFT=${DIAGSHIFT:-0.01}
        OP_PREFIX="SRlr${LR}diagshift${DIAGSHIFT}"
        OP_ARGS="--lr=${LR} --diag_shift=${DIAGSHIFT} --use_sr"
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


function set_variation_state_pure_args() {
    # Add general arguments
    CPLX=${CPLX:-1}
    if [ "$CPLX" -gt 0 ]; then
        GENERAL_ARGS="--dtype=float64"
    else
        GENERAL_ARGS="--dtype=complex128"
    fi
    
    MACHINE=${MACHINE:-"cpu"}
    if [ "$MACHINE" = "cpu" ]; then
        GENERAL_ARGS="${GENERAL_ARGS} --cpu"
    else
        GENERAL_ARGS="${GENERAL_ARGS} --no-cpu"
    fi

    LOGMODE=${LOGMODE:-"False"}
    if [ "$LOGMODE" = "True" ]; then
        GENERAL_ARGS="${GENERAL_ARGS} --log_mode"
    fi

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

    # Add evaluate mode argument
    EVAL_MODE=${EVAL_MODE:-False}
    NSAMPLES_EVAL=${NSAMPLES_EVAL:-8192}
    NCHUNKS_EVAL=${NCHUNKS_EVAL:-NCHUNKS}

    VQS_ARGS="${GENERAL_ARGS} ${FILENAME_ARG} ${CHUNK_SIZE_ARG}"
    echo "$VQS_ARGS"
}


function set_variation_state_mixed_args() {
    GENERAL_ARGS="--dtype=float64"
    
    MACHINE=${MACHINE:-"cpu"}
    if [ "$MACHINE" = "cpu" ]; then
        GENERAL_ARGS="${GENERAL_ARGS} --cpu"
    else
        GENERAL_ARGS="${GENERAL_ARGS} --no-cpu"
    fi

    LOGMODE=${LOGMODE:-"False"}
    if [ "$LOGMODE" = "True" ]; then
        GENERAL_ARGS="${GENERAL_ARGS} --log_mode"
    fi
    
    if [ "$MONITOR_FREEENERGY" = "True" ]; then
        GENERAL_ARGS="${GENERAL_ARGS} --monitor_freeenergy"
    fi

    # Add filename argument
    FILENAME_ARG=""
    if [ ! -z "$FILENAME" ]; then
    FILENAME_ARG="--filename='${FILENAME}'"
    fi

    # Add chunk_size argument
    NCHUNKS=${NCHUNKS:-0}
    CHUNK_SIZE_ARG=""
    if [ "$NCHUNKS" -gt 0 ]; then
        CHUNK_SIZE_ARG="--chunk_size_grad=${NCHUNKS}"
    fi

    VQS_ARGS="${GENERAL_ARGS} ${FILENAME_ARG} ${CHUNK_SIZE_ARG}"
    echo "$VQS_ARGS"
}

function set_mode_pure_args() {
    MODE="GS"

    EVAL_ARGS=""
    if [ "$EVAL_MODE" = "True" ]; then
        MODE="${MODE}EVAL"
        EVAL_ARGS="--evaluate_mode --chunk_size_eval=${NCHUNKS_EVAL} --nsamples_eval=${NSAMPLES_EVAL}"
    fi
    MODE_ARGS="${MODE_ARGS} ${EVAL_ARGS}"

    echo "$MODE_ARGS"
}

function set_mode_mixed_args() {
    # Add mode argument
    BETA_MODE=${BETA_MODE:-"TEN"}  # Add this line to set default BETA_MODE

    if [ "$BETA_MODE" = "TEN" ]; then
        TEN_BETA_PREVIOUS=${TEN_BETA_PREVIOUS:-0}
        TEN_BETA=$TASK_ID
        MODE="TenBETA${TEN_BETA}"
        MODE_ARGS="--beta_mode --ten_beta=${TEN_BETA} --ten_beta_previous=${TEN_BETA_PREVIOUS}"
    else
        HUNDRED_BETA_PREVIOUS=${HUNDRED_BETA_PREVIOUS:-0}
        HUNDRED_BETA=$TASK_ID
        MODE="HundredBETA${HUNDRED_BETA}"
        MODE_ARGS="--beta_mode --hundred_beta=${HUNDRED_BETA} --hundred_beta_previous=${HUNDRED_BETA_PREVIOUS}"
    fi

    # Add evaluate argument
    EVAL_MODE=${EVAL_MODE:-False}
    NSAMPLES_DIAG_EVAL=${NSAMPLES_DIAG_EVAL:-8192}
    NCHUNKS_EVAL=${NCHUNKS_EVAL:-NCHUNKS}
    NCHUNKS_ENTROPY_EVAL=${NCHUNKS_ENTROPY_EVAL:-NCHUNKS_EVAL}
    EVAL_ARGS=""
    if [ "$EVAL_MODE" = "True" ]; then
        MODE="${MODE}EVAL"
        EVAL_ARGS="--evaluate_mode --chunk_size_eval=${NCHUNKS_EVAL} --chunk_size_entropy_eval=${NCHUNKS_ENTROPY_EVAL} --nsamples_diag_eval=${NSAMPLES_DIAG_EVAL}"
    fi
    MODE_ARGS="${MODE_ARGS} ${EVAL_ARGS}"

    echo "$MODE_ARGS"
}


function set_model_pure_args() {
    MODEL=${MODEL:-"RBM"}
    
    case "$MODEL" in
        "RBM")
            ALPHALOAD=${ALPHALOAD:-0}
            MODEL_SUFFIX="a${ALPHA}"
            MODEL_ARGS="RBM --vb --hb --alpha_rbm=${ALPHA} --alpha_rbm_load_from=${ALPHALOAD}"
            ;;
        "MPS")
            DLOAD=${DLOAD:-0}
            MODEL_SUFFIX="bd${D}"
            MODEL_ARGS="MPS --bond_dim_mps=${D} --bond_dim_mps_load_from=${DLOAD}"
            ;;
        "LiftedSBS")
            DLOAD=${DLOAD:-0}
            MODEL_SUFFIX="bd${D}"
            MODEL_ARGS="LiftedSBS --bond_dim_liftedsbs=${D} --bond_dim_liftedsbs_load_from=${DLOAD}"
            ;;
        "SnakeSBS")
            DLOAD=${DLOAD:-0}
            MODEL_SUFFIX="s${NUM_STRS}bd${D}"
            MODEL_ARGS="SnakeSBS --bond_dim_snakesbs=${D} --num_strings_snakesbs=${NUM_STRS} --bond_dim_snakesbs_load_from=${DLOAD}"
            ;;
        "PEPS")
            DLOAD=${DLOAD:-0}
            C=${C:-2}
            MODEL_SUFFIX="bd${D}c${C}"
            MODEL_ARGS="PEPS --bond_dim_peps=${D} --c_peps=${C} --bond_dim_peps_load_from=${DLOAD}"
            ;;
        "PEPSExact")
            DLOAD=${DLOAD:-0}
            MODEL_SUFFIX="bd${D}"
            MODEL_ARGS="PEPSExact --bond_dim_peps_exact=${D} --bond_dim_peps_exact_load_from=${DLOAD}"
            ;;
        "EPS")
            w=${w:-2}
            s=${s:-1}
            d=${d:-1}
            MODEL_SUFFIX="w${w}s${s}d${d}"
            MODEL_ARGS="EPS --width=${w} --stride=${s} --dilation=${d}"
            ;;
    esac
    echo "$MODEL_ARGS"
}

function set_model_mixed_args() {
    MODEL=${MODEL:-"MPDO"}

    # Add load from smaller model argument
    case "$MODEL" in
        "NDM")
            ALPHALOAD=${ALPHALOAD:-0}
            BETALOAD=${BETALOAD:-0}
            MODEL_SUFFIX="a${ALPHA}b${BETA}"
            MODEL_ARGS="NDM --vb --hb --ab --alpha_ndm=${ALPHA} --beta_ndm=${BETA} --alpha_ndm_load_from=${ALPHALOAD} --beta_ndm_load_from=${BETALOAD}"
            ;;
        "MPDO")
            DLOAD=${DLOAD:-0}
            MODEL_SUFFIX="bd${D}kd2"
            MODEL_ARGS="--kraus_dim=2 MPDO --bond_dim_mpdo=${D} --bond_dim_mpdo_load_from=${DLOAD}"
            ;;
        "LiftedSBDO")
            DLOAD=${DLOAD:-0}
            MODEL_SUFFIX="bd${D}kd2"
            MODEL_ARGS="--kraus_dim=2 LiftedSBDO --bond_dim_liftedsbdo=${D} --bond_dim_liftedsbdo_load_from=${DLOAD}"
            ;;
        "SnakeSBDO")
            DLOAD=${DLOAD:-0}
            MODEL_SUFFIX="s${NUM_STRS}bd${D}kd2"
            MODEL_ARGS="--kraus_dim=2 SnakeSBDO --bond_dim_snakesbdo=${D} --num_strings_snakesbdo=${NUM_STRS} --bond_dim_snakesbdo_load_from=${DLOAD}"
            ;;
        "PEPDO")
            DLOAD=${DLOAD:-0}
            C=${C:-2}
            MODEL_SUFFIX="bd${D}kd2c${C}"
            MODEL_ARGS="--kraus_dim=2 PEPDO --bond_dim_pepdo=${D} --c_pepdo=${C} --bond_dim_pepdo_load_from=${DLOAD}"
            ;;
        "PEPDOExact")
            DLOAD=${DLOAD:-0}
            MODEL_SUFFIX="bd${D}kd2"
            MODEL_ARGS="--kraus_dim=2 PEPDOExact --bond_dim_pepdo_exact=${D} --bond_dim_pepdo_exact_load_from=${DLOAD}"
            ;;
        "EPDO")
            w=${w:-2}
            s=${s:-1}
            d=${d:-1}
            kraus_dim=${kraus_dim:-2}
            MODEL_SUFFIX="w${w}s${s}d${d}kd${kraus_dim}"
            MODEL_ARGS="--kraus_dim=${kraus_dim} EPDO --width=${w} --stride=${s} --dilation=${d}"
            ;;
    esac
    echo "$MODEL_ARGS"
}

function set_output_filename() {
    ID=${JOB_ID:-$JID}
    MACHINE=${MACHINE:-"cpu"}
    OUTFILE="Log/${ID}_Ham${PROBLEM}N${N}_Mode${MODE}_Model${MODEL}${MODEL_SUFFIX}_Sampler${SAMPLER}_Optimizer${OP}${OUTFILE_SUFFIX}_${SLURM_NTASKS}${MACHINE}"
    SLURM_JOB_OUTPUT="${OUTFILE}.out"
    SLURM_JOB_ERROR="${OUTFILE}.err"

    echo "$OUTFILE"
}


