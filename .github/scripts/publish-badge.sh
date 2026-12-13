#!/usr/bin/env bash
# Puts one badge file (Shields.io endpoint JSON) on the "badges" branch, which
# the README's badges read, keeping the other badges' files there.
#   publish-badge.sh <file.json> <name on the branch>
# Needs GITHUB_TOKEN with contents: write. Two workflows can publish at the same
# time, so a rejected push is retried on top of the other one.
set -euo pipefail
src=$(realpath "$1")
name=$2
remote="https://x-access-token:${GITHUB_TOKEN}@github.com/${GITHUB_REPOSITORY}.git"

dir=$(mktemp -d)
cd "$dir"
git init -q -b badges
git config user.name "github-actions[bot]"
git config user.email "41898282+github-actions[bot]@users.noreply.github.com"
git remote add origin "$remote"

for attempt in 1 2 3 4 5; do
  if git fetch -q --depth 1 origin badges 2>/dev/null; then
    git reset -q --hard FETCH_HEAD
  fi
  cp "$src" "$name"
  git add "$name"
  if git diff --cached --quiet; then
    echo "$name is unchanged"
    exit 0
  fi
  git commit -qm "$name for ${GITHUB_SHA::7}"
  if git push -q origin HEAD:badges; then
    echo "Published $name"
    exit 0
  fi
  echo "Push rejected (attempt $attempt); retrying on top of the latest badges branch"
  sleep $((attempt * 3))
done
echo "Could not publish $name" >&2
exit 1
