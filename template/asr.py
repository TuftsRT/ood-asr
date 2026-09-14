from asr import TranscribeDiarize
import os
import argparse
import glob
from tqdm import tqdm
import subprocess
import streamlit as st

LANGUAGES = {
    "en": "english",
    "zh": "chinese",
    "de": "german",
    "es": "spanish",
    "ru": "russian",
    "ko": "korean",
    "fr": "french",
    "ja": "japanese",
    "pt": "portuguese",
    "tr": "turkish",
    "pl": "polish",
    "ca": "catalan",
    "nl": "dutch",
    "ar": "arabic",
    "sv": "swedish",
    "it": "italian",
    "id": "indonesian",
    "hi": "hindi",
    "fi": "finnish",
    "vi": "vietnamese",
    "he": "hebrew",
    "uk": "ukrainian",
    "el": "greek",
    "ms": "malay",
    "cs": "czech",
    "ro": "romanian",
    "da": "danish",
    "hu": "hungarian",
    "ta": "tamil",
    "no": "norwegian",
    "th": "thai",
    "ur": "urdu",
    "hr": "croatian",
    "bg": "bulgarian",
    "lt": "lithuanian",
    "la": "latin",
    "mi": "maori",
    "ml": "malayalam",
    "cy": "welsh",
    "sk": "slovak",
    "te": "telugu",
    "fa": "persian",
    "lv": "latvian",
    "bn": "bengali",
    "sr": "serbian",
    "az": "azerbaijani",
    "sl": "slovenian",
    "kn": "kannada",
    "et": "estonian",
    "mk": "macedonian",
    "br": "breton",
    "eu": "basque",
    "is": "icelandic",
    "hy": "armenian",
    "ne": "nepali",
    "mn": "mongolian",
    "bs": "bosnian",
    "kk": "kazakh",
    "sq": "albanian",
    "sw": "swahili",
    "gl": "galician",
    "mr": "marathi",
    "pa": "punjabi",
    "si": "sinhala",
    "km": "khmer",
    "sn": "shona",
    "yo": "yoruba",
    "so": "somali",
    "af": "afrikaans",
    "oc": "occitan",
    "ka": "georgian",
    "be": "belarusian",
    "tg": "tajik",
    "sd": "sindhi",
    "gu": "gujarati",
    "am": "amharic",
    "yi": "yiddish",
    "lo": "lao",
    "uz": "uzbek",
    "fo": "faroese",
    "ht": "haitian creole",
    "ps": "pashto",
    "tk": "turkmen",
    "nn": "nynorsk",
    "mt": "maltese",
    "sa": "sanskrit",
    "lb": "luxembourgish",
    "my": "myanmar",
    "bo": "tibetan",
    "tl": "tagalog",
    "mg": "malagasy",
    "as": "assamese",
    "tt": "tatar",
    "haw": "hawaiian",
    "ln": "lingala",
    "ha": "hausa",
    "ba": "bashkir",
    "jw": "javanese",
    "su": "sundanese",
    "yue": "cantonese",
}

WHISPER_PATH = "/cluster/tufts/tuftsai/models/whisper_compatible.pt"
PYANNOTE_PATH = "/cluster/tufts/tuftsai/models/pyannote_speaker-diarization-community-1/config.yaml"

st.title("Automated Speech Recognition")
st.write("""
This application is designed to faciliate researchers who would like to automatically transcribe auto files from interviews or archival sources.
This tool uses [OpenAI's Whisper Turbo](https://huggingface.co/openai/whisper-large-v3-turbo) for audio transcription and [pyannote's speaker-diarization-community-1](https://huggingface.co/pyannote/speaker-diarization-community-1) for diarization.
You can get started by uploading your audio files below.
""".strip())
st.warning("This application uses artificial intelligence (AI). AI-generated content may be incorrect, biased, incomplete, or misleading. Always review, verify, and edit AI output before use. Do not input, upload, or otherwise disclose restricted data into AI tools without formal approval. Consult the [Generative AI Usage Guidelines](https://ovpe.tufts.edu/initiatives/ai/ai-guidelines/) and [Guidance for Using AI at Tufts](https://it.tufts.edu/ai/guidance-using-ai-tufts) for institutional policy and best practices.")

subprocess.run(["mkdir", "-p", "/tmp/asr"])
language = st.selectbox("Choose the language for your audio files.", LANGUAGES.keys(), index=None, format_func=lambda x:LANGUAGES[x].capitalize())

@st.cache_resource
def get_transcriber(language):
    try:
        return TranscribeDiarize(WHISPER_PATH, PYANNOTE_PATH, language=language)
    except Exception as e:
        st.error(e)

def convert_to_str(transcripts):
    output = ""
    for k,v in transcripts.items():
        output += "="*20
        output += "\n"
        output += k
        output += "\n"
        output += "="*20
        output += "\n"
        output += v
        output += "\n"*2
    return output

if language is None:
    st.warning("Choose a language to get started.")
else:
    transcriber = get_transcriber(language)
    audio_files = st.file_uploader("Choose some audio files", accept_multiple_files=True, type=["wav", "mp3", "m4a", "flac", "ogg"])
    start_transcription = st.button("Start transcription")

    if start_transcription:
        transcripts = {}
        for audio_file in audio_files:
            src = os.path.join("/tmp/asr", audio_file.name)
            with open(src, "wb") as f:
                f.write(audio_file.getbuffer())

            stem, ext = os.path.splitext(audio_file.name)
            if ext.lower() != ".wav":
                dst = os.path.join("/tmp/asr", stem + ".wav")
                subprocess.run(["ffmpeg", "-y", "-i", src, "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", dst], check=True)
            else:
                dst = src

            with st.spinner(f"Processing {audio_file.name}... please wait."):
                transcript = transcriber.run(dst)
                transcripts[audio_file.name] = transcript

        st.success("Transcription complete. Download the results below.")
        st.download_button(
            label="Download text",
            data=convert_to_str(transcripts),
            file_name="transcriptions.txt",
            mime="text"
        )