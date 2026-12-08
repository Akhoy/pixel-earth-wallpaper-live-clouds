#!/usr/bin/env bash
# Publish one pipeline's files to the gh-pages branch (GitHub Pages) without touching the other pipelines' files.
#
# usage: scripts/publish_pages.sh SITE_DIR PATH [PATH ...]
#   Each PATH (a file or a folder, relative to the site root) is replaced by SITE_DIR/PATH; if SITE_DIR has no
#   such path it is deleted from the site.  Everything else on gh-pages is carried over unchanged.
#
#   NASA clouds:  scripts/publish_pages.sh site root.json nasa
#   EU clouds:    scripts/publish_pages.sh site root_eu.json eu
#   Storms:       scripts/publish_pages.sh site storm_locations storm_locations.compressed storms.json storms_preview.png
#
# The site is published as ONE commit with no history (old versions are 10-15 MB each and would otherwise pile up
# past GitHub Pages' 1 GB limit).  If another pipeline published in the meantime, the push is refused and this
# retries on top of the new state.
set -euo pipefail
SITE="$(cd "$1" && pwd)"; shift
BRANCH="${PAGES_BRANCH:-gh-pages}"
git config user.name "github-actions[bot]"
git config user.email "41898282+github-actions[bot]@users.noreply.github.com"

for attempt in 1 2 3 4 5; do
  git fetch -q --depth 1 origin "$BRANCH"
  tip=$(git rev-parse FETCH_HEAD)
  wt=$(mktemp -d)
  git worktree add -q --detach "$wt" "$tip"
  for p in "$@"; do
    rm -rf "${wt:?}/$p"
    if [ -e "$SITE/$p" ]; then mkdir -p "$(dirname "$wt/$p")"; cp -R "$SITE/$p" "$wt/$p"; fi
  done
  touch "$wt/.nojekyll"
  git -C "$wt" add -A
  tree=$(git -C "$wt" write-tree)
  git worktree remove --force "$wt"
  if [ "$tree" = "$(git rev-parse "$tip^{tree}")" ]; then echo "nothing changed"; exit 0; fi
  new=$(git commit-tree "$tree" -m "publish: $* ($(date -u +%Y%m%dT%H%MZ))")
  if git push -q --force-with-lease="refs/heads/$BRANCH:$tip" origin "$new:refs/heads/$BRANCH"; then
    echo "published $* as $new"; exit 0
  fi
  echo "gh-pages moved while publishing (attempt $attempt); retrying" >&2
  sleep $((attempt * 5))
done
echo "could not publish after 5 attempts" >&2; exit 1
