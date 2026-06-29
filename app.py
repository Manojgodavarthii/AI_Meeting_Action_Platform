import sys
import pkgutil
import importlib.util

# Monkeypatch pkgutil.get_loader for Python 3.14 compatibility with Flask/Werkzeug
def _get_loader(name):
    try:
        spec = importlib.util.find_spec(name)
        return spec.loader if spec is not None else None
    except Exception:
        return None
pkgutil.get_loader = _get_loader

import torch
import whisper
import numpy as np
import re
import os
import datetime
from flask import Flask, render_template, request
from werkzeug.utils import secure_filename

app = Flask(__name__)
app.secret_key = "echoaction_secret_key"

# Ensure uploads directory exists
UPLOAD_FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'uploads')
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Configure ffmpeg path
ffmpeg_local_path = os.path.join(os.environ.get("USERPROFILE", ""), "Downloads", "ffmpeg-8.1.1-essentials_build", "bin")
if os.path.exists(ffmpeg_local_path):
    os.environ["PATH"] = ffmpeg_local_path + os.pathsep + os.environ["PATH"]
else:
    os.environ["PATH"] = r"C:\Users\godav\Downloads\ffmpeg-8.1.1-full_build.exp\ffmpeg-8.1.1-full_build\bin" + os.pathsep + os.environ["PATH"]


# Configure CUDA device if available, otherwise CPU
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

# Load Whisper model (medium) at startup
print("Loading Whisper medium model...")
model = whisper.load_model("medium").to(device)
print("Whisper medium model loaded successfully.")

# Allowed files helper
ALLOWED_EXTENSIONS = {
    'txt', 
    # Audio formats
    'mp3', 'wav', 'm4a', 'ogg', 'webm', 'flac',
    # Video formats
    'mp4', 'mkv', 'avi', 'mov', 'flv', 'wmv', 'm4v', 'mpeg', 'mpg'
}

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def load_audio_for_transcription(filepath):
    try:
        audio = whisper.load_audio(filepath)
    except Exception as exc:
        raise RuntimeError(f"Could not decode audio file: {exc}") from exc

    if audio is None:
        raise ValueError("Audio file produced no audio data.")

    if getattr(audio, "size", 0) == 0:
        raise ValueError("Audio file contains no samples.")

    if getattr(audio, "ndim", 1) != 1:
        audio = np.ravel(audio)

    if not np.isfinite(audio).all():
        raise ValueError("Audio waveform contains invalid values.")

    return audio

# Summary extraction
def generate_summary(text):
    sentences = re.split(r'[.!?]', text)
    sentences = [s.strip() for s in sentences if s.strip()]
    summary = ". ".join(sentences[:3])
    if summary and not summary.endswith('.'):
        summary += '.'
    return summary

# Month mapper
def month_name_to_num(name):
    months = {
        'jan': 1, 'january': 1,
        'feb': 2, 'february': 2,
        'mar': 3, 'march': 3,
        'apr': 4, 'april': 4,
        'may': 5,
        'jun': 6, 'june': 6,
        'jul': 7, 'july': 7,
        'aug': 8, 'august': 8,
        'sep': 9, 'september': 9,
        'oct': 10, 'october': 10,
        'nov': 11, 'november': 11,
        'dec': 12, 'december': 12
    }
    name_lower = name.lower()
    return months.get(name_lower[:3]) or months.get(name_lower)

# Robust date parser (now defaults to current year if not specified)
def parse_date_from_text(text):
    current_year = datetime.datetime.now().year
    
    # 1. YYYY-MM-DD or YYYY/MM/DD
    match = re.search(r"\b(\d{4})[-/](\d{1,2})[-/](\d{1,2})\b", text)
    if match:
        year, month, day = int(match.group(1)), int(match.group(2)), int(match.group(3))
        if 1 <= month <= 12 and 1 <= day <= 31:
            return f"{year:04d}-{month:02d}-{day:02d}"

    # 2. MM/DD/YYYY or DD/MM/YYYY or MM-DD-YYYY or DD-MM-YYYY
    match = re.search(r"\b(\d{1,2})[-/](\d{1,2})[-/](\d{4})\b", text)
    if match:
        v1, v2, year = int(match.group(1)), int(match.group(2)), int(match.group(3))
        if v1 > 12:
            day, month = v1, v2
        elif v2 > 12:
            month, day = v1, v2
        else:
            month, day = v1, v2 # default to MM/DD/YYYY
        if 1 <= month <= 12 and 1 <= day <= 31:
            return f"{year:04d}-{month:02d}-{day:02d}"

    # 3. Textual dates WITH year: "December 25, 2026" or "25 Dec 2026"
    months_pattern = r"\b(january|february|march|april|may|june|july|august|september|october|november|december|jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)\b"
    # Pattern 3A: [Month] [Day] [Year]
    match = re.search(months_pattern + r"\s+(\d{1,2})(?:st|nd|rd|th)?\b,?\s*(\d{4})\b", text, re.IGNORECASE)
    if match:
        month_name = match.group(1)
        day = int(match.group(2))
        year = int(match.group(3))
        month = month_name_to_num(month_name)
        if month and 1 <= day <= 31:
            return f"{year:04d}-{month:02d}-{day:02d}"

    # Pattern 3B: [Day] [Month] [Year]
    match = re.search(r"\b(\d{1,2})(?:st|nd|rd|th)?\s+(?:of\s+)?" + months_pattern + r"\s*,?\s*(\d{4})\b", text, re.IGNORECASE)
    if match:
        day = int(match.group(1))
        month_name = match.group(2)
        year = int(match.group(3))
        month = month_name_to_num(month_name)
        if month and 1 <= day <= 31:
            return f"{year:04d}-{month:02d}-{day:02d}"

    # 4. Textual dates WITHOUT year: "December 25" or "25th Dec"
    # Pattern 4A: [Month] [Day]
    match = re.search(months_pattern + r"\s+(\d{1,2})(?:st|nd|rd|th)?\b", text, re.IGNORECASE)
    if match:
        month_name = match.group(1)
        day = int(match.group(2))
        month = month_name_to_num(month_name)
        if month and 1 <= day <= 31:
            return f"{current_year:04d}-{month:02d}-{day:02d}"

    # Pattern 4B: [Day] [Month]
    match = re.search(r"\b(\d{1,2})(?:st|nd|rd|th)?\s+(?:of\s+)?" + months_pattern + r"\b", text, re.IGNORECASE)
    if match:
        day = int(match.group(1))
        month_name = match.group(2)
        month = month_name_to_num(month_name)
        if month and 1 <= day <= 31:
            return f"{current_year:04d}-{month:02d}-{day:02d}"

    # 5. MM/DD or MM-DD without year (e.g. 12/25)
    match = re.search(r"\b(\d{1,2})[-/](\d{1,2})\b", text)
    if match:
        v1, v2 = int(match.group(1)), int(match.group(2))
        # Validate Month/Day combinations
        if 1 <= v1 <= 12 and 1 <= v2 <= 31:
            return f"{current_year:04d}-{v1:02d}-{v2:02d}"
        elif 1 <= v2 <= 12 and 1 <= v1 <= 31:
            return f"{current_year:04d}-{v2:02d}-{v1:02d}"

    return None

# Action Items extraction
def extract_action_items(text):
    keywords = [
        "complete",
        "submit",
        "prepare",
        "send",
        "finish",
        "update",
        "create",
        "review",
        "develop",
        "design",
        "implement"
    ]
    actions = []
    sentences = re.split(r'[.!?]', text)
    for sentence in sentences:
        sentence_str = sentence.strip()
        if not sentence_str:
            continue
        
        has_keyword = False
        for keyword in keywords:
            if keyword.lower() in sentence_str.lower():
                has_keyword = True
                break
        
        # Check if sentence has a parsed date
        formatted_date = parse_date_from_text(sentence_str)
        
        # Extract sentence if it has an action keyword OR has a date
        if has_keyword or formatted_date:
            priority = "Medium"
            high_keys = ["urgent", "critical", "asap", "must", "immediately", "high", "important"]
            low_keys = ["low", "later", "maybe", "sometime", "could", "nice to"]
            
            sentence_lower = sentence_str.lower()
            if any(k in sentence_lower for k in high_keys):
                priority = "High"
            elif any(k in sentence_lower for k in low_keys):
                priority = "Low"
            elif not has_keyword:
                # General deadline mention (no action verb) defaults to Low priority
                priority = "Low"
                
            actions.append({
                'text': sentence_str,
                'date': formatted_date,
                'priority': priority
            })
            
    return actions

# Deadlines extraction
def extract_deadlines(text):
    deadlines = []
    sentences = re.split(r'[.!?]', text)
    for sentence in sentences:
        parsed = parse_date_from_text(sentence)
        if parsed:
            deadlines.append(parsed)
    return list(dict.fromkeys(deadlines))

# Class Notes extraction
def extract_class_notes(text):
    sentences = re.split(r'[.!?]', text)
    concepts = []
    highlights = []
    assignments = []
    important_points = []
    study_notes = []
    
    concept_keywords = ["defined as", "refers to", "means", "known as", "concept of", "is when", "stands for", "is defined", "definition"]
    highlight_keywords = ["important to", "remember that", "key point", "focus on", "keep in mind", "note that", "essential to", "pay attention to"]
    assignment_keywords = ["homework", "assignment", "read", "study", "submit", "prepare", "exam", "quiz", "project", "review"]
    important_keywords = ["important", "remember", "must", "key", "essential", "critical", "crucial", "note", "always", "never"]
    
    for sentence in sentences:
        s_str = sentence.strip()
        if not s_str:
            continue
            
        s_lower = s_str.lower()
        
        # Check concepts
        if any(kw in s_lower for kw in concept_keywords):
            concepts.append(s_str)
        # Check highlights
        elif any(kw in s_lower for kw in highlight_keywords):
            highlights.append(s_str)
            
        # Check important points
        if any(kw in s_lower for kw in important_keywords):
            cleaned_pt = s_str
            if cleaned_pt.lower().startswith("professor:"):
                cleaned_pt = cleaned_pt[len("professor:"):].strip()
            if cleaned_pt:
                cleaned_pt = cleaned_pt[0].upper() + cleaned_pt[1:]
                important_points.append(cleaned_pt)
        
        # Check assignments
        if any(kw in s_lower for kw in assignment_keywords):
            date = parse_date_from_text(s_str)
            assignments.append({
                'text': s_str,
                'date': date,
                'priority': 'High' if 'exam' in s_lower or 'quiz' in s_lower else 'Medium'
            })
            
    # Generate Study Notes (Q&A/Fact summary guide)
    for concept in concepts:
        cleaned_c = concept
        if cleaned_c.lower().startswith("professor:"):
            cleaned_c = cleaned_c[len("professor:"):].strip()
            
        match_kw = None
        for kw in concept_keywords:
            if kw in cleaned_c.lower():
                match_kw = kw
                break
        
        if match_kw:
            parts = re.split(re.escape(match_kw), cleaned_c, flags=re.IGNORECASE)
            subject = parts[0].strip()
            definition = parts[1].strip()
            if len(subject) > 45:
                sub_parts = re.split(r'[.:]', subject)
                subject = sub_parts[-1].strip()
            subject = subject.strip(",. ")
            if subject:
                study_notes.append({
                    'type': 'qa',
                    'title': f"What is {subject[0].upper() + subject[1:]}?",
                    'content': f"{subject[0].upper() + subject[1:]} {match_kw} {definition}."
                })
        else:
            study_notes.append({
                'type': 'point',
                'content': cleaned_c
            })
            
    for hl in highlights:
        cleaned_hl = hl
        if cleaned_hl.lower().startswith("professor:"):
            cleaned_hl = cleaned_hl[len("professor:"):].strip()
        if cleaned_hl:
            study_notes.append({
                'type': 'fact',
                'title': "Study Fact",
                'content': cleaned_hl[0].upper() + cleaned_hl[1:]
            })
            
    # Fallback default facts if no study notes generated
    if not study_notes:
        for sentence in sentences:
            s_str = sentence.strip()
            if s_str and len(study_notes) < 3:
                cleaned = s_str
                if cleaned.lower().startswith("professor:"):
                    cleaned = cleaned[len("professor:"):].strip()
                if cleaned:
                    study_notes.append({
                        'type': 'fact',
                        'title': "General Lesson Detail",
                        'content': cleaned[0].upper() + cleaned[1:]
                    })
                    
    return {
        'concepts': concepts,
        'highlights': highlights,
        'assignments': assignments,
        'important_points': important_points,
        'study_notes': study_notes
    }


@app.route("/", methods=["GET", "POST"])
def index():
    summary = ""
    actions = []
    deadlines = []
    transcript = ""
    filename = ""
    error = None
    success = False
    mode = "meeting"
    class_notes = None

    if request.method == "POST":
        mode = request.form.get('mode', 'meeting')
        file = request.files.get('file')
        use_default = False
        
        if not file or file.filename == '':
            use_default = True
            
        if use_default:
            default_filename = 'lecture_transcript.txt' if mode == 'class' else 'meeting_transcript.txt'
            default_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), default_filename)
            if os.path.exists(default_path):
                try:
                    with open(default_path, 'r', encoding='utf-8', errors='ignore') as f:
                        meeting_text = f.read()
                    filename = default_filename
                    if meeting_text.strip():
                        transcript = meeting_text
                        summary = generate_summary(meeting_text)
                        deadlines = extract_deadlines(meeting_text)
                        if mode == 'class':
                            class_notes = extract_class_notes(meeting_text)
                            actions = class_notes['assignments']
                        else:
                            actions = extract_action_items(meeting_text)
                        success = True
                    else:
                        error = "Default transcript file is empty."
                except Exception as e:
                    error = f"Error reading default transcript: {str(e)}"
            else:
                error = "No file selected. Please select a transcript or audio file."
        elif file and allowed_file(file.filename):
            filename = file.filename
            ext = filename.rsplit('.', 1)[1].lower()
            meeting_text = ""
            
            if ext == 'txt':
                try:
                    meeting_text = file.read().decode('utf-8', errors='ignore')
                except Exception as e:
                    error = f"Error reading text file: {str(e)}"
                    return render_template("index.html", error=error)
            else:
                sec_filename = secure_filename(filename)
                filepath = os.path.join(app.config['UPLOAD_FOLDER'], sec_filename)
                file.save(filepath)
                
                try:
                    print(f"Transcribing audio file: {filepath}")
                    audio = load_audio_for_transcription(filepath)
                    result = model.transcribe(audio, fp16=False)
                    meeting_text = result.get("text", "")
                except Exception as e:
                    error_msg = str(e).lower()
                    if any(marker in error_msg for marker in [
                        "failed to load audio",
                        "invalid data found",
                        "non-zero exit status",
                        "reshape",
                        "zero elements",
                        "no audio data",
                        "no samples",
                        "could not decode audio",
                        "invalid values"
                    ]):
                        error = "Error transcribing audio: The uploaded file does not contain valid audio data or has no audible speech to transcribe. Please try a different file."
                    else:
                        error = f"Error transcribing audio: {e}"
                    return render_template("index.html", error=error)
                finally:
                    if os.path.exists(filepath):
                        os.remove(filepath)
            
            if meeting_text.strip():
                transcript = meeting_text
                summary = generate_summary(meeting_text)
                deadlines = extract_deadlines(meeting_text)
                if mode == 'class':
                    class_notes = extract_class_notes(meeting_text)
                    actions = class_notes['assignments']
                else:
                    actions = extract_action_items(meeting_text)
                success = True
            else:
                error = "The uploaded file contains no readable text or speech."
        else:
            error = "Invalid file type. Supported types: .txt, audio (.mp3, .wav, .m4a, .ogg, .flac, etc.), or video (.mp4, .mkv, .avi, .mov, etc.)"

    return render_template(
        "index.html",
        summary=summary,
        actions=actions,
        deadlines=deadlines,
        transcript=transcript,
        filename=filename,
        error=error,
        success=success,
        mode=mode,
        class_notes=class_notes
    )

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True, use_reloader=False)