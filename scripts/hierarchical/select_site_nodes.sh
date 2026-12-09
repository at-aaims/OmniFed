# Select this facility's hosts.
# Source from a facility script: select_site_nodes OFFSET
#
# The 7-node Frontier job does not set these variables. Host 0 is the server.
# Facility 1 uses offset 1. Facility 2 uses offset 4. Each facility gets 3 hosts.
#
# A facility on its own passes:
#   SERVER_HOST       hostname or IP of the server
#   FACILITY_NODELIST optional comma-separated or Slurm host list
# If FACILITY_NODELIST is unset and SERVER_HOST is set, every host in this
# allocation is the facility. The count is however many hosts that is.
select_site_nodes() {
    local offset="$1"
    local -a site

    if [ -n "${FACILITY_NODELIST:-}" ]; then
        if [ -z "${SERVER_HOST:-}" ]; then
            echo "FACILITY_NODELIST is set. Export SERVER_HOST to the server hostname or IP." >&2
            exit 1
        fi
        mapfile -t site < <(scontrol show hostnames "$FACILITY_NODELIST")
    elif [ -n "${SERVER_HOST:-}" ]; then
        mapfile -t site < <(scontrol show hostnames "$SLURM_JOB_NODELIST")
    else
        local -a all
        mapfile -t all < <(scontrol show hostnames "$SLURM_JOB_NODELIST")
        local n="${#all[@]}"
        local count=3
        local need=$((offset + count))
        if [ "$n" -lt "$need" ]; then
            echo "Got ${n} nodes. The combined job needs at least ${need}, with the server on host 0." >&2
            echo "For this facility alone, export SERVER_HOST and FACILITY_NODELIST." >&2
            exit 1
        fi
        SERVER_HOST="${all[0]}"
        export SERVER_HOST
        mapfile -t site < <(printf '%s\n' "${all[@]:offset:count}")
    fi

    if [ "${#site[@]}" -lt 1 ]; then
        echo "This facility has no hosts." >&2
        exit 1
    fi
    SITE_NODE_COUNT="${#site[@]}"
    export SITE_NODE_COUNT
    SLURM_NODELIST="$(IFS=,; echo "${site[*]}")"
    export SLURM_NODELIST
}
