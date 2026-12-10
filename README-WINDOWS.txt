BioLLM — Windows quick start
============================

1. Install Python 3.10 or newer from https://www.python.org/downloads/
   During setup, enable "Add Python to PATH".

2. Open Command Prompt in this folder and run:
   py -m venv .venv
   .venv\Scripts\activate
   py -m pip install -r requirements.txt

3. Start the app:
   py app.py

4. Open this address in your browser:
   http://127.0.0.1:7860

TESTING THE UI
--------------
Click "Test interface". A passed result confirms the web UI and its controls are
running. This does not mean a language model is connected.

CONNECTING A MODEL
------------------
Option A — OpenAI API
Set an API key in the same Command Prompt before starting the app:
   set OPENAI_API_KEY=your_api_key_here
   set OPENAI_MODEL=gpt-4.1-mini
   py app.py

The API key is private. Do not paste it into chat or commit it to GitHub.
API usage may incur charges. This uses the OpenAI API, not this ChatGPT session.

Option B — Local BioLLM
Place the actual BioLLM inference script at src\generate.py and its required
model files in the project. The UI will prefer the local generator automatically.

IMPORTANT REPOSITORY STATUS
---------------------------
The public GitHub repository checked on 2026-12-10 lists README.md and LICENSE,
not src\generate.py, model weights, or requirements.txt. Therefore local inference
cannot be verified from the public repository yet. The UI will report this honestly
instead of pretending to generate model answers.
