# Function to submit a job

submit_job() {
    local ALPHA=$1
    local BETA=$2
    local COMMON_NAME="$(basename $0)(${HAM},${BC}"
    local JOBNAME="${COMMON_NAME},ALPHA=BETA=${ALPHA})"
    if [[ -z "${prev_job_id}" ]] || [[ "${prev_job_id}" -eq 0 ]]; then
        local job_id=$(sbatch --parsable --job-name=${JOBNAME} --export=ALL ${COMMON_SPEC} $SCRIPT_NAME)
    else
        local job_id=$(sbatch --dependency=afterok:${prev_job_id} --parsable --job-name=${JOBNAME} --export=ALL ${COMMON_SPEC} $SCRIPT_NAME)
    fi
    echo ${job_id}
    sleep 1
    return ${job_id}
}

# Function to submit a job with loading from smaller model
submit_job_load() {
    local ALPHA=$1
    local BETA=$2
    local ALPHALOAD=$3
    local BETALOAD=$4
    local NITERS=$5
    local NITERSLOAD=$6
    export ALPHALOAD
    export BETALOAD
    export NITERS
    export NITERSLOAD
    local prev_job_id=$(submit_job $ALPHA $BETA)
    export ALPHALOAD=0
    export BETALOAD=0
    export NITERSLOAD=0
    submit_job_eval $ALPHA $BETA ${prev_job_id}
}

# Function to submit a job with continue mode
submit_job_continue() {
    local ALPHA=$1
    local BETA=$2
    local NITERS_CONTINUE=$3
    export NITERS_CONTINUE
    local prev_job_id=$(submit_job $ALPHA $BETA)
    export NITERS_CONTINUE=0
    submit_job_eval $ALPHA $BETA ${prev_job_id}
}

# Function to submit a job in evaluation mode
submit_job_eval() {
    local ALPHA=$1
    local BETA=$2
    local prev_job_id=$3
    local COMMON_NAME="$(basename $0)(${HAM},${BC}"
    local JOBNAME="${COMMON_NAME},ALPHA=BETA=${ALPHA})"
    export EVAL_MODE=True
    if [[ -z "${prev_job_id}" ]] || [[ "${prev_job_id}" -eq 0 ]]; then
        sbatch --job-name="eval_${JOBNAME}" --export=ALL ${COMMON_SPEC} $SCRIPT_NAME
    else
        sbatch --dependency=afterok:${prev_job_id} --job-name="eval_${JOBNAME}" --export=ALL ${COMMON_SPEC} $SCRIPT_NAME
    fi
    export EVAL_MODE=False
}