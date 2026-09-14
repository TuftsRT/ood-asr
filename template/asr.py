import whisper
import torch
import soundfile as sf
from pyannote.audio import Pipeline
import warnings
warnings.filterwarnings('ignore')

class TranscribeDiarize:
    def __init__(self, whisper_name, diarization_name, language):
        self.device = "cuda" if torch.backends.mps.is_available() else "cpu"
        print(f"Using {self.device} as device.")

        self.whisper_name = whisper_name
        self.whisper_model = whisper.load_model(self.whisper_name)

        self.diarization_name = diarization_name
        self.diarization_pipe = Pipeline.from_pretrained(
            self.diarization_name,
            token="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",
        ).to(torch.device(self.device))

        self.language = language

    def transcribe(self, audio_path):
        result = self.whisper_model.transcribe(
            audio_path, 
            language=self.language,
            task="transcribe",
            condition_on_previous_text=False,
        )
        return result

    def diarize(self, audio_path):
        data, sr = sf.read(audio_path, dtype="float32", always_2d=True)
        waveform = torch.from_numpy(data.T).contiguous()
        return self.diarization_pipe({"waveform": waveform, "sample_rate": sr})
    
    def join_timestamps(self, timestamps):
        joined_timestamps = []
        current_speaker = None
        current_run_start = None
        current_run_end = None

        for timestamp, speaker in timestamps.items():
            start_time, end_time = timestamp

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

    def join(self, timestamps, result):
        joined_timestamps = self.join_timestamps(timestamps)
        speaker_dict = {}
        for i, r in enumerate(result['segments']):
            for tup in joined_timestamps:
                if (abs(tup[1]) - int(r['start']) <=1) or (tup[1] < int(r['end'])) and (tup[2] > int(r['start'])):
                    speaker_dict[f"{r['text']}_{i}"] = (tup[0], tup[1], tup[2])
        return speaker_dict

    def build_transcript(self, timestamps, result):
        speaker_dict = self.join(timestamps, result)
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

    def run(self, audio_path):
        result = self.transcribe(audio_path)
        dia = self.diarize(audio_path)
        timestamps = {}
        for turn, speaker in dia.speaker_diarization:
            timestamps[(turn.start, turn.end)] = speaker
        transcript = self.build_transcript(timestamps, result)
        return transcript
