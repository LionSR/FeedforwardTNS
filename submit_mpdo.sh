# Function to submit a job
submit_job() {
    local D=$1
    local COMMON_NAME="$(basename $0)(${HAM},${BC}"
    local JOBNAME="${COMMON_NAME},D=${D})"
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
    local D=$1
    local DLOAD=$2
    local NITERS=$3
    local NITERSLOAD=$4
    export DLOAD
    export NITERS
    export NITERSLOAD
    local prev_job_id=$(submit_job $D)
    sleep 1
    export DLOAD=0
    export NITERSLOAD=0
    submit_job_eval $D ${prev_job_id}
}

# Function to submit a job with continue mode
submit_job_continue() {
    local D=$1
    local NITERS_CONTINUE=$2
    export NITERS_CONTINUE
    local prev_job_id=$(submit_job $D)
    export NITERS_CONTINUE=0
    sleep 1
    submit_job_eval $D ${prev_job_id}
}

# Function to submit a job in evaluation mode
submit_job_eval() {
    local D=$1
    local prev_job_id=$2
    local COMMON_NAME="$(basename $0)(${HAM},${BC}"
    local JOBNAME="${COMMON_NAME},D=${D})"
    export EVAL_MODE=True
    if [[ -z "${prev_job_id}" ]] || [[ "${prev_job_id}" -eq 0 ]]; then
        sbatch --job-name="eval_${JOBNAME}" --export=ALL ${COMMON_SPEC} $SCRIPT_NAME
    else
        sbatch --dependency=afterok:${prev_job_id} --job-name="eval_${JOBNAME}" --export=ALL ${COMMON_SPEC} $SCRIPT_NAME
    fi
    export EVAL_MODE=False
}