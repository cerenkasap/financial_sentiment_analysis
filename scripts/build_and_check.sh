#!/usr/bin/env bash
# Build the image (which trains the model), then test the API and page, and run the quality gate.
# Usage: scripts/build_and_check.sh IMAGE VERSION
# Leaves the model files in ./image-artifacts, so a release ships exactly what was checked.
set -euo pipefail

image=$1
version=$2
container=finsent-check
python=.venv/bin/python

docker buildx build --load --build-arg MODEL_VERSION="$version" -t "$image" .

docker rm -f "$container" >/dev/null 2>&1 || true
docker run -d --name "$container" -p 8000:8000 "$image"
trap 'docker logs "$container" | tail -40; docker rm -f "$container" >/dev/null' EXIT

curl --retry 15 --retry-delay 2 --retry-all-errors -fsS localhost:8000/health
curl -fsS localhost:8000/predict -H 'content-type: application/json' -d @tests/example_request.json
curl -fsS localhost:8000/metrics | grep '^finsent_sentences_total{label="negative"} 1.0'
curl -fsS localhost:8000/ | grep -q 'Good news or bad news?'

# The newest release holds the metrics to beat. Before the first release there are none.
released=$(mktemp)
latest=$(gh release list --limit 1 --json tagName --jq '.[0].tagName // ""')
if [ -n "$latest" ]; then
  gh release download "$latest" --pattern metrics.json --output "$released" --clobber
fi
docker exec -i "$container" $python -m finsent.gate --released - <"$released"

# The same model also has to load on ARM servers. Training is cached, so only the API is rebuilt.
docker run --rm --privileged tonistiigi/binfmt --install arm64 >/dev/null
docker buildx build --load --platform linux/arm64 --build-arg MODEL_VERSION="$version" \
  -t finsent-arm64 .
docker run --rm --platform linux/arm64 finsent-arm64 .venv/bin/finsent predict "Profit fell"

rm -rf image-artifacts
docker cp "$container:/app/artifacts" image-artifacts
