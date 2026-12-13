#!/bin/zsh
set -euo pipefail

root_dir="${0:A:h:h}"
download_dir="$root_dir/data/twente_rgb"
chunk_dir="$download_dir/chunks"
output_file="$download_dir/Videos_anonymized.rar"
single_partial="$download_dir/Videos_anonymized.single.partial"
source_url="https://zenodo.org/records/6644593/files/Videos_anonymized.rar?download=1"
expected_size=17770674024
expected_md5="aba38a34afb7d2e3ba1a5e9f76e06fa7"
chunk_count=64
parallel_jobs=16
chunk_size=$(( (expected_size + chunk_count - 1) / chunk_count ))

mkdir -p "$chunk_dir"

if [[ -f "$output_file" && ! -f "$single_partial" ]]; then
  current_size=$(stat -f%z "$output_file")
  if (( current_size < expected_size )); then
    mv "$output_file" "$single_partial"
  fi
fi

export download_dir chunk_dir source_url expected_size chunk_count chunk_size

seq 0 $((chunk_count - 1)) | xargs -P "$parallel_jobs" -n 1 zsh -c '
  index=$1
  start=$(( index * chunk_size ))
  end=$(( start + chunk_size - 1 ))
  if (( end >= expected_size )); then
    end=$(( expected_size - 1 ))
  fi
  expected_part_size=$(( end - start + 1 ))
  part_file=$(printf "%s/chunk_%03d.part" "$chunk_dir" "$index")
  temp_file="$part_file.tmp"
  if [[ -f "$part_file" ]] && (( $(stat -f%z "$part_file") == expected_part_size )); then
    exit 0
  fi
  rm -f "$temp_file"
  curl -L --fail --silent --show-error --retry 20 --retry-delay 3 --retry-all-errors \
    --range "$start-$end" --output "$temp_file" "$source_url"
  actual_size=$(stat -f%z "$temp_file")
  if (( actual_size != expected_part_size )); then
    print -u2 "Chunk $index size mismatch: $actual_size != $expected_part_size"
    exit 1
  fi
  mv "$temp_file" "$part_file"
' twente_chunk

rm -f "$output_file.assembling"
for index in $(seq 0 $((chunk_count - 1))); do
  part_file=$(printf "%s/chunk_%03d.part" "$chunk_dir" "$index")
  cat "$part_file" >> "$output_file.assembling"
done

assembled_size=$(stat -f%z "$output_file.assembling")
if (( assembled_size != expected_size )); then
  print -u2 "Assembled size mismatch: $assembled_size != $expected_size"
  exit 1
fi

actual_md5=$(md5 -q "$output_file.assembling")
if [[ "$actual_md5" != "$expected_md5" ]]; then
  print -u2 "MD5 mismatch: $actual_md5 != $expected_md5"
  exit 1
fi

mv "$output_file.assembling" "$output_file"
print "Twente RGB download complete"
print "File: $output_file"
print "Size: $assembled_size"
print "MD5: $actual_md5"
