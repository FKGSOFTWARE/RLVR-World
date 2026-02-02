#!/bin/bash
set -e

REGISTRY="${REGISTRY:-docker.io}"
ORG="${ORG:-fkgsoftware}"
IMAGE_NAME="rlvr-so100"
VERSION="${VERSION:-v1}"

FULL_TAG="${REGISTRY}/${ORG}/${IMAGE_NAME}:${VERSION}"

echo "Building Docker image: ${FULL_TAG}"

cd "$(dirname "$0")/.."

docker build \
    -f docker/Dockerfile.rlvr-so100 \
    -t "${FULL_TAG}" \
    .

echo ""
echo "Build complete: ${FULL_TAG}"
echo ""
echo "To push to registry:"
echo "  docker push ${FULL_TAG}"
