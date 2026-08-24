from asr import TranscribeDiarize
import os
import argparse
import glob
from tqdm import tqdm
import subprocess

parser = argparse.ArgumentParser(description="This automated speech recognition (ASR) transcribes .wav files into .txt files.")
parser.add_argument("--audio_dir_path", type=str, help="Path to the directory of .wav files.")
args = parser.parse_args()

def main():
    input_dir = args.audio_dir_path
    if not input_dir.endswith("/"):
        input_dir += "/"
        
    for file in os.listdir(input_dir):
        if not file.endswith(".wav"):
            fn_no_ext, ext = os.path.splitext(file)
            subprocess.run(["ffmpeg", "-i", os.path.join(input_dir, file), "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", os.path.join(input_dir, fn_no_ext+".wav")])
            
    wav_files = glob.glob(f"{input_dir}*wav")

    for wav_file in tqdm(wav_files, total=len(wav_files), desc="Transcribing audio"):
        transcriber = TranscribeDiarize(
            "/cluster/tufts/tuftsai/models/whisper_compatible.pt", 
            "/cluster/tufts/tuftsai/models/pyannote_speaker-diarization-3.1/config.yaml", 
            wav_file
        )

        transcript = transcriber.run()
        output_dir = input_dir + "asr_output" 
        os.makedirs(output_dir, exist_ok=True)
        with open(f"{output_dir}/{wav_file.split('/')[-1].replace('.wav', '.txt')}", 'w', encoding='utf-8') as f:
            f.write(transcript)

if __name__ == "__main__":
    main()