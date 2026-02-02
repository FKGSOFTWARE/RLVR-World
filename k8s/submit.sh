#!/bin/bash
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

usage() {
    echo "Usage: $0 <job-type>"
    echo ""
    echo "Job types:"
    echo "  convert  - Run data conversion (LeRobot -> NPZ)"
    echo "  train    - Run RLVR-World training"
    echo ""
    echo "Examples:"
    echo "  $0 convert"
    echo "  $0 train"
}

if [ $# -lt 1 ]; then
    usage
    exit 1
fi

JOB_TYPE="$1"

case "${JOB_TYPE}" in
    convert)
        echo "Submitting data conversion job..."
        oc create -f "${SCRIPT_DIR}/rlvr-so100-convert.yaml"
        ;;
    train)
        echo "Submitting training job..."
        oc create -f "${SCRIPT_DIR}/rlvr-so100-train.yaml"
        ;;
    *)
        echo "Unknown job type: ${JOB_TYPE}"
        usage
        exit 1
        ;;
esac

echo ""
echo "Job submitted. Monitor with:"
echo "  oc get pods -n pgr25florent"
echo "  oc logs -f <pod-name> -n pgr25florent"
