#!/usr/bin/env bash
# Put a released model online on the server that runs Book Finder. Run it on that server.
#   deploy/deploy.sh sentiment.example.com             newest release
#   deploy/deploy.sh sentiment.example.com model-v3    a chosen release, to roll back
set -euo pipefail

domain=${1:?usage: deploy.sh DOMAIN [VERSION]}
export VERSION=${2:-latest}
book_finder=${BOOK_FINDER_DIR:-$HOME/book-finder}
sites=$book_finder/deploy/sites
here=$(cd "$(dirname "$0")" && pwd)

if [ ! -d "$sites" ]; then
  echo "Update Book Finder first: $book_finder/deploy/deploy.sh" >&2
  exit 1
fi

docker compose -f "$here/docker-compose.yml" up -d

echo "Waiting for the model to load"
for attempt in $(seq 30); do
  if docker compose -f "$here/docker-compose.yml" exec -T sentiment .venv/bin/python -c \
    "import urllib.request as u; print(u.urlopen('http://localhost:8000/health').read().decode())" \
    2>/dev/null; then
    break
  fi
  if [ "$attempt" = 30 ]; then
    docker compose -f "$here/docker-compose.yml" logs --tail 30
    exit 1
  fi
  sleep 2
done

cat >"$sites/sentiment.caddy" <<SITE
$domain {
	encode gzip
	# Live metrics stay private.
	respond /metrics 404
	request_body {
		max_size 100KB
	}
	reverse_proxy sentiment:8000
}
SITE

caddy() {
  (cd "$book_finder" && docker compose -f docker-compose.yml -f docker-compose.prod.yml \
    exec -T caddy caddy "$@" --config /etc/caddy/Caddyfile)
}
# A bad file would stop Caddy, and Book Finder with it, at the next restart. Remove it instead.
if ! caddy validate; then
  rm "$sites/sentiment.caddy"
  echo "Caddy rejected the site file, so it was removed. Book Finder is unaffected." >&2
  exit 1
fi
caddy reload
echo "Live at https://$domain (the first HTTPS certificate can take a minute)"
