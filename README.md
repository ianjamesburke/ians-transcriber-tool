# Ian's Transcriber Tool

A simple transcriber utility I built to learn Typer basics and generate quick transcripts of recordings.

## Download & Install

```bash
git clone https://github.com/ianjamesburke/ians-transcriber-tool.git
cd ians-transcriber-tool
pip install -r requirements.txt
pip install -e .
```

## Usage

Start transcribing:
```bash
transcriber run
```

List audio devices:
```bash
transcriber list-devices
```

Save to file:
```bash
transcriber run --output-file transcript.txt
```
