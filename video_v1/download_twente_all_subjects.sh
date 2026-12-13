#!/bin/zsh
set -euo pipefail

root_dir="${0:A:h:h}"
manifest="$root_dir/data/twente_sensor/DOWNLOAD_MANIFEST_v1.csv"
record_id=7422031
chunk_count=32
parallel_jobs=32

tail -n +2 "$manifest" | while IFS=, read -r subject filename expected_size expected_md5 split; do
  download_dir="$root_dir/data/twente_sensor/$subject"
  output_file="$download_dir/$filename"
  chunk_dir="$download_dir/chunks_download_v1"
  source_url="https://zenodo.org/api/records/$record_id/files/$filename/content"

  if [[ -f "$output_file" ]]; then
    actual_size=$(stat -f%z "$output_file")
    actual_md5=$(md5 -q "$output_file")
    if (( actual_size == expected_size )) && [[ "$actual_md5" == "$expected_md5" ]]; then
      print "[$subject] already verified ($actual_size bytes)"
      continue
    fi
  fi

  print "[$subject] downloading $filename ($expected_size bytes, split=$split)"
  mkdir -p "$chunk_dir"
  chunk_size=$(( (expected_size + chunk_count - 1) / chunk_count ))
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
  ' twente_subject_chunk

  assembling="$output_file.assembling"
  rm -f "$assembling"
  for index in $(seq 0 $((chunk_count - 1))); do
    part_file=$(printf "%s/chunk_%03d.part" "$chunk_dir" "$index")
    command cat "$part_file" >> "$assembling"
  done
  assembled_size=$(stat -f%z "$assembling")
  actual_md5=$(md5 -q "$assembling")
  if (( assembled_size != expected_size )); then
    print -u2 "[$subject] size mismatch: $assembled_size != $expected_size"
    exit 1
  fi
  if [[ "$actual_md5" != "$expected_md5" ]]; then
    print -u2 "[$subject] MD5 mismatch: $actual_md5 != $expected_md5"
    exit 1
  fi
  mv "$assembling" "$output_file"
  rm -rf "$chunk_dir"
  print "[$subject] verified: size=$assembled_size md5=$actual_md5"
done

print "All Twente subject archives downloaded and verified."
