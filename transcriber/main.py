import pyaudio
import typer
from rich.console import Console
import whisper
import warnings
import threading
import queue
import time
import numpy as np
from pydub import AudioSegment
import os
import json
from pathlib import Path

# Suppress the specific FutureWarning from Whisper
warnings.filterwarnings("ignore", message="You are using `torch.load` with `weights_only=False`.*")

app = typer.Typer(help="A simple, real-time terminal-based audio transcriber.")
console = Console()

# --- Configuration File for Bookmarks ---
CONFIG_DIR = Path.home() / ".transcriber"
CONFIG_FILE = CONFIG_DIR / "config.json"

# --- Audio Recording Settings ---
CHUNK = 1024
FORMAT = pyaudio.paInt16
CHANNELS = 1
RATE = 16000

# --- Global state ---
is_running = True

def validate_text(text: str) -> bool:
    """
    Filters out common Whisper hallucinations.
    """
    phrases_to_filter = [
        "Thanks for watching!",
        "Thanks for watching.",
        "Thank you for watching.",
        "Thank you for watching!",
        "Thank you.",
        "Thank you!",
    ]
    # #ian: This is a bit of a hack. I should probably use a more robust method for filtering out hallucinations.
    for phrase in phrases_to_filter:
        if phrase.lower() in text.lower():
            return False
    return True

def load_bookmarks():
    """Loads bookmarks from the config file."""
    if not CONFIG_FILE.exists():
        return {{}}
    with open(CONFIG_FILE, "r") as f:
        try:
            return json.load(f).get("bookmarks", {{}})
        except json.JSONDecodeError:
            return {{}}

def save_bookmarks(bookmarks):
    """Saves bookmarks to the config file."""
    CONFIG_DIR.mkdir(exist_ok=True)
    with open(CONFIG_FILE, "w") as f:
        json.dump({"bookmarks": bookmarks}, f, indent=4)

def record_audio(device_index: int, audio_queue: queue.Queue):
    """Captures audio from the microphone and puts it into a queue."""
    p = pyaudio.PyAudio()
    stream = p.open(
        format=FORMAT,
        channels=CHANNELS,
        rate=RATE,
        input=True,
        frames_per_buffer=CHUNK,
        input_device_index=device_index,
    )
    console.print("[bold green]Listening...[/bold green]")
    while is_running:
        audio_queue.put(stream.read(CHUNK))
    stream.stop_stream()
    stream.close()
    p.terminate()

def transcribe_audio(model_name: str, pause_threshold: float, energy_threshold: int, audio_queue: queue.Queue, text_queue: queue.Queue):
    """Transcribes audio from the queue using Whisper."""
    model = whisper.load_model(model_name)
    audio_buffer = b""
    silence_start_time = None

    while is_running:
        try:
            chunk = audio_queue.get(timeout=0.1)
            audio_buffer += chunk
            audio_data = np.frombuffer(chunk, dtype=np.int16)
            energy = np.abs(audio_data).mean()

            if energy < energy_threshold:
                if silence_start_time is None:
                    silence_start_time = time.time()
                elif time.time() - silence_start_time > pause_threshold:
                    if len(audio_buffer) > CHUNK * 5:
                        audio_segment = AudioSegment(
                            data=audio_buffer,
                            sample_width=pyaudio.PyAudio().get_sample_size(FORMAT),
                            frame_rate=RATE,
                            channels=CHANNELS,
                        )
                        temp_file_name = f"temp_{time.time()}.wav"
                        audio_segment.export(temp_file_name, format="wav")
                        result = model.transcribe(temp_file_name, fp16=False)
                        os.remove(temp_file_name)
                        text_queue.put(result["text"])
                    audio_buffer = b""
                    silence_start_time = None
            else:
                silence_start_time = None
        except queue.Empty:
            continue

def save_transcript(text: str, output_file: Path):
    """Appends the transcribed text to the output file."""
    with open(output_file, "a") as f:
        f.write(text + "\n")

@app.command(name="list-devices", help="Lists available audio input devices.")
def list_devices_command():
    p = pyaudio.PyAudio()
    console.print("[bold]Available audio devices:[/bold]")
    for i in range(p.get_device_count()):
        info = p.get_device_info_by_index(i)
        if info.get('maxInputChannels') > 0:
            console.print(f"  [green]Index {{i}}: {{info.get('name')}}[/green]")
    p.terminate()
    console.print("\nUse the index with the '--device' option in the 'run' command.")

@app.command(help="Starts the real-time transcription process.")
def run(
    model: str = typer.Option("medium", "--model", "-m", help="Whisper model to use (e.g., tiny, base, small, medium, large)."),
    device_index: int = typer.Option(None, "--device", "-d", help="Index of the audio device to use. See 'list-devices' command."),
    pause_threshold: float = typer.Option(2.0, "--pause", "-p", help="Seconds of silence to trigger a transcription."),
    energy_threshold: int = typer.Option(300, "--energy", "-e", help="Energy threshold for silence detection."),
    output_file: Path = typer.Option(None, "--output-file", "-o", help="Path to save the transcript."),
    bookmark_name: str = typer.Option(None, "--bookmark", "-b", help="Use a saved bookmark path to save the transcript."),
):
    global is_running
    is_running = True

    if bookmark_name:
        bookmarks = load_bookmarks()
        if bookmark_name in bookmarks:
            output_file = Path(bookmarks[bookmark_name])
        else:
            console.print(f"[bold red]Bookmark '{{bookmark_name}}' not found.[/bold red]")
            raise typer.Exit()

    if output_file:
        console.print(f"Saving transcript to: [cyan]{output_file}[/cyan]")
        output_file.parent.mkdir(parents=True, exist_ok=True)

    audio_queue = queue.Queue()
    text_queue = queue.Queue()

    console.print("[bold green]Starting real-time transcriber...[/bold green]")
    console.print(f"Using model: [cyan]{model}[/cyan]")
    console.print(f"Using device index: [cyan]{device_index or 'Default'}[/cyan]")
    console.print(f"Pause threshold: [cyan]{pause_threshold}s[/cyan]")
    console.print(f"Energy threshold: [cyan]{energy_threshold}[/cyan]")
    console.print("[yellow]Press Ctrl+C to stop.[/yellow]")

    record_thread = threading.Thread(target=record_audio, args=(device_index, audio_queue), daemon=True)
    transcribe_thread = threading.Thread(target=transcribe_audio, args=(model, pause_threshold, energy_threshold, audio_queue, text_queue), daemon=True)

    record_thread.start()
    transcribe_thread.start()

    try:
        while True:
            if not text_queue.empty():
                text = text_queue.get().strip()
                if text and validate_text(text):
                    console.print(f"[bright_white]{text}[/bright_white]")
                    if output_file:
                        save_transcript(text, output_file)
            time.sleep(0.1)
    except KeyboardInterrupt:
        console.print("\n[bold red]Stopping transcriber...[/bold red]")
        is_running = False
        record_thread.join()
        transcribe_thread.join()
        console.print("[bold red]Transcriber stopped.[/bold red]")

@app.command(name="add-bookmark", help="Saves a file path as a bookmark.")
def add_bookmark(name: str = typer.Argument(..., help="The name of the bookmark."), path: Path = typer.Argument(..., help="The file path to save.")):
    bookmarks = load_bookmarks()
    bookmarks[name] = str(path.resolve())
    save_bookmarks(bookmarks)
    console.print(f"[bold green]Bookmark '{name}' saved for path '{path.resolve()}'.[/bold green]")

@app.command(name="list-bookmarks", help="Lists all saved bookmarks.")
def list_bookmarks():
    bookmarks = load_bookmarks()
    if not bookmarks:
        console.print("[yellow]No bookmarks found.[/yellow]")
        return
    console.print("[bold]Saved bookmarks:[/bold]")
    for name, path in bookmarks.items():
        console.print(f"  [cyan]{name}[/cyan] -> [green]{path}[/green]")

@app.command(name="remove-bookmark", help="Removes a saved bookmark.")
def remove_bookmark(name: str = typer.Argument(..., help="The name of the bookmark to remove.")):
    bookmarks = load_bookmarks()
    if name in bookmarks:
        del bookmarks[name]
        save_bookmarks(bookmarks)
        console.print(f"[bold green]Bookmark '{name}' removed.[/bold green]")
    else:
        console.print(f"[bold red]Bookmark '{name}' not found.[/bold red]")

if __name__ == "__main__":
    app()