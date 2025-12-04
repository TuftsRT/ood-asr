#!/bin/bash

start=$SECONDS
set -e
shopt -s expand_aliases 

AUDIO_PATH=""

while [[ "$1" == --* ]]; do
    case "$1" in
        --audio_dir_path)     
            if [[ -n "$2" && "$2" != --* ]]; then
                AUDIO_PATH="$2"
                shift 2
            else
                echo "Error: --audio_dir_path requires a value."
                exit 1
            fi
            ;;
        --help)
            echo "Usage: $0 --audio_dir_path <path>"
            echo "  --audio_dir_path <path>  Path to the audio file (required)"
            echo "  --help               Show this help message"
            exit 0
            ;;
        *)
            echo "Unknown option: $1"
            echo "Use --help for usage information"
            exit 1
            ;;
    esac
done

if [[ -z "$AUDIO_PATH" ]]; then
    echo "Error: --audio_dir_path is required"
    echo "Use --help for usage information"
    exit 1
fi

echo "Starting ASR process..."
echo "Audio path: $AUDIO_PATH"

echo "Loading modules..."
# module load modtree/deprecated
module load singularity
module load ai-tools
module load asr
module load ffmpeg/7.0.2

alias asr-python='singularity exec --nv /cluster/tufts/apps/container/ai/images/pnadel_asr\:0.0.2.sif python'

echo "Modules loaded. Beginning ASR..."
asr-python /cluster/tufts/tuftsai/apps/asr/scripts/run_asr.py --audio_dir_path "$AUDIO_PATH" || {
    echo "Error: ASR failed"
    exit 1
}

duration=$(( SECONDS - start  ))
duration_in_min=$(( duration/60  ))
echo "ASR Process finished in $duration_in_min minutes!"
