
import streamlit as st
import os
import tempfile
import asyncio
import subprocess
import shutil
import time
import numpy as np
import librosa
import yt_dlp
import webvtt
from pathlib import Path
os.system("apt-get update && apt-get install -y ffmpeg")

# --- External Libraries ---
import edge_tts
from deep_translator import GoogleTranslator
from faster_whisper import WhisperModel
from pydub import AudioSegment

# --- CONFIGURATION ---
# Removed hardcoded WHISPER_MODEL_SIZE to make it dynamic

# --- VOICE MAPPING ---
VOICE_MAP = {
    "English":  {"male": "en-US-ChristopherNeural", "female": "en-US-AnaNeural"},
    "Hindi":    {"male": "hi-IN-MadhurNeural",      "female": "hi-IN-SwaraNeural"},
    "Marathi":  {"male": "mr-IN-ManoharNeural",     "female": "mr-IN-AarohiNeural"},
    "Spanish":  {"male": "es-ES-AlvaroNeural",      "female": "es-ES-ElviraNeural"},
    "French":   {"male": "fr-FR-HenriNeural",       "female": "fr-FR-DeniseNeural"},
    "German":   {"male": "de-DE-KillianNeural",     "female": "de-DE-KatjaNeural"},
    "Tamil":    {"male": "ta-IN-ValluvarNeural",    "female": "ta-IN-PallaviNeural"},
    "Telugu":   {"male": "te-IN-MohanNeural",       "female": "te-IN-ShrutiNeural"},
    "Japanese":   {"male": "ja-JP-KeitaNeural",      "female": "ja-JP-NanamiNeural"},
    "Korean":     {"male": "ko-KR-InJoonNeural",     "female": "ko-KR-SunHiNeural"},
    "Italian":    {"male": "it-IT-DiegoNeural",      "female": "it-IT-ElsaNeural"},
    "Portuguese": {"male": "pt-BR-AntonioNeural",    "female": "pt-BR-FranciscaNeural"}
}

TRANS_MAP = {
    "English": "en", "Hindi": "hi", "Marathi": "mr", 
    "Spanish": "es", "French": "fr", "German": "de",
    "Tamil": "ta", "Telugu": "te","Japanese": "ja",
    "Korean": "ko","Italian": "it","Portuguese": "pt"
}

class Segment:
    def __init__(self, start, end, text):
        self.start = start
        self.end = end
        self.text = text

# --- HELPER FUNCTIONS ---

@st.cache_resource
def load_whisper_model(model_size):
    # int8 quantization helps keep memory usage lower even for large models
    return WhisperModel(model_size, device="cpu", compute_type="int8")

def get_video_duration(video_path):
    cmd = [
        "ffprobe", "-v", "error", "-show_entries", "format=duration", 
        "-of", "default=noprint_wrappers=1:nokey=1", video_path
    ]
    try:
        return float(subprocess.check_output(cmd).strip())
    except:
        return 0.0

def download_video(url, output_dir):
    ydl_opts = {
        'format': 'best[ext=mp4]/best',
        'outtmpl': os.path.join(output_dir, '%(title)s.%(ext)s'),
        'noplaylist': True,
        'quiet': True,
        'no_warnings': True,
        # Subtitle download removed to prevent HTTP 429 errors
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        ydl.extract_info(url, download=True)
        
    files = [os.path.join(output_dir, f) for f in os.listdir(output_dir) if os.path.isfile(os.path.join(output_dir, f))]
    video_files = [f for f in files if f.endswith('.mp4') or f.endswith('.mkv') or f.endswith('.webm')]
    if not video_files: raise FileNotFoundError("Download failed.")
    
    v_path = max(video_files, key=os.path.getsize)
    return v_path

def detect_gender_pitch(audio_segment_path):
    try:
        y, sr = librosa.load(audio_segment_path, sr=None, duration=1.0)
        
        # piptrack returns pitch and magnitude at each frame
        pitches, magnitudes = librosa.piptrack(y=y, sr=sr)
        
        # Instead of averaging all pitches (which includes harmonics), 
        # we select the pitch with the highest magnitude for each time frame.
        p_indices = magnitudes.argmax(axis=0)
        
        # Extract valid pitches (filtering out silence/noise)
        valid_pitches = []
        for i in range(magnitudes.shape[1]):
            index = p_indices[i]
            if magnitudes[index, i] > np.max(magnitudes) * 0.05: # Low threshold for silence
                pitch = pitches[index, i]
                # Filter reasonable human voice range (50Hz to 400Hz)
                if 50 < pitch < 400:
                    valid_pitches.append(pitch)
        
        if not valid_pitches:
            return "male" # Default to male if unclear
            
        # Use median instead of mean to be robust against outliers
        avg_pitch = np.median(valid_pitches)
        
        # Male fundamental freq: ~85-180Hz
        # Female fundamental freq: ~165-255Hz
        # Threshold at 170Hz to correctly classify deeper male voices
        return "female" if avg_pitch > 170 else "male"
    except:
        return "male"

def change_speed_pitch_corrected(sound, speed_factor, temp_dir):
    in_path = os.path.join(temp_dir, "temp_speed_in.wav")
    out_path = os.path.join(temp_dir, "temp_speed_out.wav")
    sound.export(in_path, format="wav")
    cmd = ["ffmpeg", "-i", in_path, "-filter:a", f"atempo={speed_factor}", "-vn", out_path, "-y", "-loglevel", "error"]
    subprocess.run(cmd, check=True)
    if os.path.exists(out_path): return AudioSegment.from_wav(out_path)
    return sound

async def generate_tts_segment(text, voice, output_filename):
    communicate = edge_tts.Communicate(text, voice)
    await communicate.save(output_filename)

async def process_segments(segments, source_lang_code, target_lang_name, voice_mode, total_duration, temp_dir, original_audio_path):
    target_code = TRANS_MAP[target_lang_name]
    try:
        translator = GoogleTranslator(source=source_lang_code, target=target_code)
    except:
        translator = GoogleTranslator(source='auto', target=target_code)
    
    original_audio_full = None
    if voice_mode == "Auto (Detect per sentence)":
        original_audio_full = AudioSegment.from_wav(original_audio_path)
    
    final_audio = AudioSegment.silent(duration=int(total_duration * 1000))
    progress_bar = st.progress(0)
    total_len = len(segments)
    last_detected_gender = "male" 

    for i, seg in enumerate(segments):
        start_ms = int(seg.start * 1000)
        end_ms = int(seg.end * 1000)
        if i < total_len - 1:
            next_start = int(segments[i+1].start * 1000)
            available_dur = next_start - start_ms 
        else:
            available_dur = int(total_duration * 1000) - start_ms

        # --- TRANSLATION LOGIC WITH RETRY ---
        trans_text = ""
        if source_lang_code == target_code:
            trans_text = seg.text
        else:
            # Retry mechanism for translation
            for attempt in range(3):
                try:
                    trans_text = translator.translate(seg.text)
                    if trans_text:
                        break
                except Exception as e:
                    time.sleep(1) # Wait a bit before retrying
                    continue
            
            # Fallback if translation fails completely
            if not trans_text:
                trans_text = seg.text

        if not trans_text or not trans_text.strip(): continue

        gender_to_use = "male"
        if voice_mode == "Male (Force)": gender_to_use = "male"
        elif voice_mode == "Female (Force)": gender_to_use = "female"
        else:
            if (end_ms - start_ms) > 500 and original_audio_full:
                slice_path = os.path.join(temp_dir, f"slice_{i}.wav")
                chunk = original_audio_full[start_ms:end_ms]
                chunk.export(slice_path, format="wav")
                last_detected_gender = detect_gender_pitch(slice_path)
                if os.path.exists(slice_path): os.remove(slice_path)
            gender_to_use = last_detected_gender

        selected_voice = VOICE_MAP[target_lang_name][gender_to_use]
        seg_filename = os.path.join(temp_dir, f"seg_{i}.mp3")
        await generate_tts_segment(trans_text, selected_voice, seg_filename)
        
        if os.path.exists(seg_filename):
            seg_audio = AudioSegment.from_file(seg_filename)
            curr_len = len(seg_audio)
            if curr_len > available_dur:
                factor = curr_len / available_dur
                factor = min(factor, 1.7)
                seg_audio = change_speed_pitch_corrected(seg_audio, factor, temp_dir)
                if len(seg_audio) > available_dur: seg_audio = seg_audio[:available_dur]
            final_audio = final_audio.overlay(seg_audio, position=start_ms)
            if os.path.exists(seg_filename): os.remove(seg_filename)
            progress_bar.progress((i + 1) / total_len)

    return final_audio

# --- STREAMLIT UI ---
st.set_page_config(page_title="Speech to Speech Streaming ", page_icon="🎥", layout="wide")
st.title("🎥 Speech to Speech Streaming ")

with st.sidebar:
    st.header("Settings")
    target_language = st.selectbox("Output Language", list(VOICE_MAP.keys()))
    voice_mode = st.radio("Voice Style", ["Male (Force)", "Female (Force)", "Auto (Detect per sentence)"])
    
    st.divider()
    st.subheader("Advanced Settings")
    
    # ADDED LARGE-V3 options
    model_size = st.selectbox(
        "Whisper Model Size", 
        ["base", "small", "medium", "large-v3", "distil-large-v2"], 
        index=1, 
        help="Use 'large-v3' for best Hindi/Marathi accuracy. It will be slower."
    )
    
    st.divider()

st.subheader("1. Source Input")
input_type = st.radio("Choose Input Type:", ["Upload Video File", "YouTube URL"], horizontal=True)

if 'yt_video_path' not in st.session_state: st.session_state['yt_video_path'] = None

video_path = None

if input_type == "Upload Video File":
    uploaded_file = st.file_uploader("Upload MP4", type=["mp4"])
    if uploaded_file:
        tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
        tfile.write(uploaded_file.read())
        video_path = tfile.name
        
        # CENTERED VIDEO PREVIEW (Smaller)
        col1, col2, col3 = st.columns([3, 2, 3])
        with col2:
            st.video(video_path)

elif input_type == "YouTube URL":
    url = st.text_input("Paste YouTube Link")
    if url:
        if st.button("📥 Download"):
            with st.spinner("Downloading..."):
                try:
                    temp_dl_dir = tempfile.mkdtemp()
                    v_path = download_video(url, temp_dl_dir)
                    if v_path and os.path.exists(v_path):
                        st.session_state['yt_video_path'] = v_path
                        st.success("Download Complete!")
                        # CENTERED VIDEO PREVIEW (Smaller)
                        col1, col2, col3 = st.columns([3, 2, 3])
                        with col2:
                            st.video(v_path)
                    else: st.error("Download failed.")
                except Exception as e: st.error(f"Error: {e}")
        
        if st.session_state.get('yt_video_path'):
            video_path = st.session_state['yt_video_path']
            # Re-display video if persistent in session state and no other action occurring
            if not st.button("Refresh Video", key="refresh_vid"): 
                col1, col2, col3 = st.columns([3, 2, 3])
                with col2:
                    st.video(video_path)


# Processing
if video_path and os.path.exists(video_path):
    st.subheader("2. Processing")
    if st.button("🚀 Start Dubbing"):
        with tempfile.TemporaryDirectory() as proc_dir:
            status = st.status("Initializing...", expanded=True)
            try:
                status.write("Extracting Audio...")
                audio_path = os.path.join(proc_dir, "original.wav")
                subprocess.run(f'ffmpeg -i "{video_path}" -vn -acodec pcm_s16le -ar 44100 -ac 2 "{audio_path}" -y -loglevel error', shell=True)
                
                # Whisper Logic (Only option now)
                status.write(f"🎧 Transcribing Audio (Whisper {model_size})...")
                # Add check to warn user about download time for large models
                if "large" in model_size:
                    status.write("⚠️ Downloading/Loading Large Model (This may take a while first time)...")
                
                whisper = load_whisper_model(model_size)
                segs_gen, info = whisper.transcribe(audio_path, word_timestamps=False)
                segments = list(segs_gen)
                detected_lang = info.language
                status.write(f"Detected Audio Language: {detected_lang.upper()}")

                status.write(f"Generating Audio ({voice_mode})...")
                dur = get_video_duration(video_path)
                final_audio = asyncio.run(process_segments(
                    segments, detected_lang, target_language, voice_mode, dur, proc_dir, audio_path
                ))
                
                status.write("Merging Video...")
                dub_path = os.path.join(proc_dir, "dub.wav")
                final_audio.export(dub_path, format="wav")
                out_path = os.path.join(proc_dir, "final_dubbed.mp4")
                subprocess.run(f'ffmpeg -i "{video_path}" -i "{dub_path}" -c:v copy -map 0:v:0 -map 1:a:0 -shortest "{out_path}" -y -loglevel error', shell=True)
                
                status.update(label="✅ Conversion Complete!", state="complete", expanded=False)
                st.success("Done!")
                
                # CENTERED OUTPUT VIDEO (Smaller)
                col1, col2, col3 = st.columns([3, 2, 3])
                with col2:
                    st.video(out_path)
                
                with open(out_path, "rb") as f:
                    st.download_button("Download Final Video", f.read(), "HQ_dubbed.mp4", "video/mp4")
            except Exception as e:
                st.error(f"Error: {e}")