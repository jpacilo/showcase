#!/bin/sh
# Publish one subproject to its Hugging Face Space.
#   ./deploy.sh understanding-search             push the committed version
#   ./deploy.sh understanding-search --dry-run   show what would be pushed
# Extra arguments go to git push. The first push to a Space created on the
# website needs --force, because the Space starts with its own commit.
set -eu
cd "$(dirname "$0")"

project=${1:?usage: ./deploy.sh <project> [git push options]}
project=${project%/}
shift
config=$project/config/site.yaml
[ -f "$config" ] || { echo "no $config" >&2; exit 1; }
if [ -n "$(git status --porcelain -- "$project")" ]; then
    echo "$project has uncommitted changes; commit them first" >&2
    exit 1
fi

# user and space from the huggingface: block
get() { awk -v k="$1:" '/^[^ #]/ { in_hf = ($1 == "huggingface:") } in_hf && $1 == k { print $2 }' "$config"; }
url=https://huggingface.co/spaces/$(get user)/$(get space)

commit=$(git subtree split -q --prefix="$project" HEAD)
echo "$project ($commit) -> $url"
git push "$@" "$url" "$commit:refs/heads/main"
