#!/bin/zsh
set -euo pipefail

root_dir="${0:A:h:h}"
download_dir="$root_dir/data/twente_sensor/Subj05"
chunk_dir="$download_dir/chunks"
output_file="$download_dir/Subj05.rar"
source_url="https://zenodo.org/api/records/7422031/files/Subj05.rar/content"
expected_size=2127238846
expected_md5="fa7c259751f81449f2d6284d3fbd9781"
chunk_count=32
parallel_jobs=16
chunk_size=$(( (expected_size + chunk_count - 1) / chunk_count ))

mkdir -p "$chunk_dir"
export chunk_dir source_url expected_size chunk_count chunk_size

seq 0 $((chunk_count - 1)) | xargs -P "$parallel_jobs" -n 1 zsh -c '
  index=$1
  start=$(( index * chunk_size ))
  end=$(( start + chunk_size - 1 ))
  if (( end >= expected_size )); then end=$(( expected_size - 1 )); fi
  expected_part_size=$(( end - start + 1 ))
  part_file=$(printf "%s/chunk_%03d.part" "$chunk_dir" "$index")
  temp_file="$part_file.tmp"
  if [[ -f "$part_file" ]] && (( $(stat -f%z "$part_file") == expected_part_size )); then exit 0; fi
  rm -f "$temp_file"
  curl -L --fail --silent --show-error --retry 20 --retry-delay 3 --retry-all-errors \
    --range "$start-$end" --output "$temp_file" "$source_url"
  actual_size=$(stat -f%z "$temp_file")
  if (( actual_size != expected_part_size )); then
    print -u2 "Chunk $index size mismatch: $actual_size != $expected_part_size"
    exit 1
  fi
  mv "$temp_file" "$part_file"
' twente_subj05_chunk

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
print "Twente Subj05 download complete"
print "File: $output_file"
print "Size: $assembled_size"
print "MD5: $actual_md5"
