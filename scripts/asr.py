import whisper
import torch
import soundfile as sf
from pyannote.audio import Pipeline
import re
import glob
import warnings
from tqdm import tqdm
import os
warnings.filterwarnings('ignore')

class TranscribeDiarize:
    def __init__(self, whisper_name, diarization_name, audio_path):
        self.whisper_name = whisper_name
        self.diarization_name = diarization_name
        self.audio_path = audio_path
        self.device = "cuda:0" if torch.cuda.is_available() else "cpu"

    def transcribe(self):
        # data, _ = sf.read(self.audio_path)
        print("Whisper loaded")
        model = whisper.load_model(self.whisper_name)
        result = model.transcribe(self.audio_path) #(torch.Tensor(data))
        return result

    def diarize(self):
        pipeline = Pipeline.from_pretrained(self.diarization_name)
        pipeline = pipeline.to(torch.device(self.device))
        print("Pyannote loaded")
        dia = pipeline(self.audio_path)
        return dia

    def join_timestamps(self, timestamps):
        joined_timestamps = []
        current_speaker = None
        current_run_start = None
        current_run_end = None

        for timestamp in timestamps:
            time_range = re.search(r'\[.*\]', timestamp).group(0).replace('[', '').replace(']', '').replace(' ', '')
            speaker = timestamp.split(' ')[-1]
            start_time, end_time = time_range.split('-->')
            start_time, end_time, speaker = start_time.strip().split('.')[0], end_time.strip().split('.')[0], speaker.strip()

            if speaker != current_speaker:
                if current_speaker is not None:
                    joined_timestamps.append((current_speaker, current_run_start, current_run_end))
                current_speaker = speaker
                current_run_start = start_time
                current_run_end = end_time
            else:
                current_run_end = end_time

        if current_speaker is not None:
            joined_timestamps.append((current_speaker, current_run_start, current_run_end))

        return joined_timestamps

    def timestamp_to_seconds(self, timestamp):
        hours, minutes, seconds = map(int, timestamp.split(':'))
        total_seconds = hours * 3600 + minutes * 60 + seconds
        return total_seconds

    def join(self, dia_str, result):
        res = self.join_timestamps(dia_str)
        speaker_dict = {}
        for i, r in enumerate(result['segments']):
            for tup in res:
                if (abs(self.timestamp_to_seconds(tup[1]) - int(r['start'])) <=1) or (self.timestamp_to_seconds(tup[1]) < int(r['end']) and self.timestamp_to_seconds(tup[2]) > int(r['start'])):
                    speaker_dict[f"{r['text']}_{i}"] = (tup[0], tup[1], tup[2])
        return speaker_dict

    def build_transcript(self, dia_str, result):
        speaker_dict = self.join(dia_str, result)
        transcript = ''
        current_speaker = None
        for k, v in speaker_dict.items():
            if current_speaker == v[0]:
                current_speaker = v[0]
                transcript += k.split('_')[0]
            else:
                transcript += f'\n{v[0]}: {k.split("_")[0]}'
                current_speaker = v[0]
        return transcript.strip()

    def run(self):
        result = self.transcribe()
        dia = self.diarize()
        dia_str = str(dia).split('\n')
        transcript = self.build_transcript(dia_str, result)
        return transcript

# def main():
#     input_dir = "./test_inputs"
#     wav_files = glob.glob(f"{input_dir}/*wav")

#     for wav_file in tqdm(wav_files, total=len(wav_files), desc="Transcribing audio"):
#         transcriber = TranscribeDiarize(
#             "/cluster/tufts/tuftsai/models/whisper_compatible.pt", 
#             "/cluster/tufts/tuftsai/models/pyannote_speaker-diarization-3.1/config.yaml", 
#             wav_file
#         )

#         transcript = transcriber.run()
#         output_dir = input_dir + "_outputs" 
#         os.makedirs(output_dir, exist_ok=True)
#         with open(f"{output_dir}/{wav_file.split('/')[-1].replace('.wav', '.txt')}", 'w') as f:
#             f.write(transcript)

# if __name__ == "__main__":
#     main()