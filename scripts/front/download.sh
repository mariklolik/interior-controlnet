set -eu
umask 077
dir="$1/_system/archives"
mkdir -p "$dir"
src="$(realpath "$(dirname "$0")/SHA256SUMS")"
cd "$dir"
rev=e38da7afbe04ac5e561ce8148dcf1ec9f295502e
repo=JIAQI-CHEN/3D-Front
curl -fsSL "https://huggingface.co/api/datasets/$repo/tree/$rev" -o ../tree.json
jq -r '.[]|select(.path|startswith("3D-"))|[.lfs.oid,.path]|join("  ")' ../tree.json > SHA256SUMS
cmp "$src" SHA256SUMS
while read -r hash file; do
    if test -f "$file"; then
        echo "$hash  $file" | sha256sum -c -
    else
        curl -fsSL --retry 4 -C - "https://huggingface.co/datasets/$repo/resolve/$rev/$file" -o "$file.part"
        echo "$hash  $file.part" | sha256sum -c -
        mv "$file.part" "$file"
    fi
done < SHA256SUMS
