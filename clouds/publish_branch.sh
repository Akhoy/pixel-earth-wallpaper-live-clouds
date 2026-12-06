#!/usr/bin/env bash
# Publish freshly built feed files onto this branch, served to the phone from
#   https://raw.githubusercontent.com/<owner>/<repo>/<branch>/root.json   (and storm_locations, versions/...)
#
# usage: clouds/publish_branch.sh clouds|storms SITE_DIR
#   clouds: replaces root.json + versions/ (only the newest version is kept)
#   storms: replaces storm_locations, storm_locations.compressed, storms.json, storms_preview.png
#
# The feed files live in ONE commit on top of the code, titled "data: ...".  Each run builds a new data commit on
# the newest code commit and force-pushes it, so the old data commit drops out of the history and the branch does
# not grow by ~10 MB every 3 hours.  If the branch moved meanwhile (the other workflow published), it retries.
set -euo pipefail
KIND="$1"; SITE="$(cd "$2" && pwd)"
BRANCH="${BRANCH:-${GITHUB_REF_NAME:-eumetsat}}"
git config user.name "github-actions[bot]"
git config user.email "41898282+github-actions[bot]@users.noreply.github.com"

for attempt in 1 2 3 4 5; do
  git fetch -q --depth 2 origin "$BRANCH"
  tip=$(git rev-parse FETCH_HEAD)
  if git log -1 --format=%s "$tip" | grep -q '^data: '; then base=$(git rev-parse "$tip^"); else base=$tip; fi

  wt=$(mktemp -d)
  git worktree add -q --detach "$wt" "$tip"
  case "$KIND" in
    clouds)
      rm -rf "$wt/versions" "$wt/root.json"
      cp -R "$SITE/versions" "$SITE/root.json" "$wt/"
      msg="clouds $(ls "$SITE/versions" | tail -1)" ;;
    storms)
      for f in storm_locations storm_locations.compressed storms.json storms_preview.png; do
        if [ -f "$SITE/$f" ]; then cp "$SITE/$f" "$wt/"; fi
      done
      msg="storms $(date -u +%Y%m%dT%H%MZ)" ;;
    *) echo "unknown kind $KIND" >&2; exit 2 ;;
  esac
  git -C "$wt" add -A
  tree=$(git -C "$wt" write-tree)
  git worktree remove --force "$wt"

  # one data commit: the code at $base plus every feed file (the other kind's files are carried over from $tip)
  new=$(git commit-tree "$tree" -p "$base" -m "data: $msg")
  if git push -q --force-with-lease="refs/heads/$BRANCH:$tip" origin "$new:refs/heads/$BRANCH"; then
    echo "published $msg as $new on $BRANCH"; exit 0
  fi
  echo "branch moved while publishing (attempt $attempt); retrying" >&2
  sleep $((attempt * 5))
done
echo "could not publish after 5 attempts" >&2; exit 1
