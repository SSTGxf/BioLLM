from pathlib import Path
import os
import subprocess
import sys

# Some environments set NO_PROXY with bracketed IPv6 entries that
# crash httpx, which Gradio imports at startup. Restricting
# NO_PROXY to localhost avoids that without touching the proxy
# itself. Harmless on Windows, where this is normally not set.
os.environ["NO_PROXY"] = "localhost,127.0.0.1"
os.environ["no_proxy"] = "localhost,127.0.0.1"

import gradio as gr

ROOT = Path(__file__).resolve().parent
GENERATOR = ROOT / "src" / "generate.py"
LOGO = ROOT / "assets" / "biollm-logo.svg"

CSS = r"""
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
:root{--bg:#080811;--panel:#11111f;--panel2:#171528;--line:rgba(167,139,250,.18);--purple:#a855f7;--violet:#7c3aed;--muted:#a6a3b8;--ink:#f5f3ff}
.gradio-container{max-width:1500px!important;background:radial-gradient(ellipse at 75% -15%,#241344 0%,#0d0b18 42%,#080811 78%)!important;color:var(--ink)!important;font-family:'DM Sans',sans-serif!important}
footer{display:none!important}
#topbar{border-bottom:1px solid var(--line);padding:8px 4px 14px;margin-bottom:24px}
#brand img{max-height:66px!important;width:auto!important}
.hero{padding:8px 0 22px}.hero .eyebrow{color:#c084fc;text-transform:uppercase;letter-spacing:2.5px;font-size:10px;font-weight:700}
.hero h1{font-family:Manrope,sans-serif;font-size:clamp(32px,4vw,48px);letter-spacing:-1.8px;margin:8px 0;color:#faf8ff}
.hero p{color:var(--muted);font-size:14px;max-width:650px;line-height:1.7}
#workspace{background:rgba(17,17,31,.84);border:1px solid var(--line);border-radius:22px;padding:18px;box-shadow:0 24px 80px rgba(0,0,0,.25)}
#chatbot{border:0!important;background:transparent!important}#chatbot .message{border-radius:16px!important}
#prompt textarea{background:#0d0b18!important;border:1px solid rgba(168,85,247,.34)!important;border-radius:14px!important;color:#f5f3ff!important}
button.primary{background:linear-gradient(110deg,#a855f7,#6d28d9)!important;color:white!important;border:0!important;font-weight:700!important}
button.secondary{background:#211a35!important;color:#e9ddff!important;border:1px solid var(--line)!important}
.panel{background:rgba(20,18,36,.82);border:1px solid var(--line);border-radius:16px;padding:16px;margin-bottom:13px}
.panel h3{color:#f5f3ff;font-family:Manrope,sans-serif;font-size:14px;margin:0 0 9px}.panel p,.panel li{color:var(--muted);font-size:12px;line-height:1.7}
.pill{display:inline-block;padding:5px 9px;border-radius:99px;background:rgba(168,85,247,.13);color:#d8b4fe;font-size:10px;font-weight:700;letter-spacing:.7px}
#status{color:#b9a6d9;font-size:11px;border-top:1px solid var(--line);padding-top:14px}
"""

SYSTEM_PROMPT = (
    "You are BioLLM's assistant. Help users learn biology, bioscience, biotechnology, "
    "and longevity science. Explain clearly, distinguish established evidence from "
    "hypotheses, acknowledge uncertainty, and do not provide diagnosis or treatment advice. "
    "You are an educational assistant, not a medical professional."
)


def call_local_model(prompt: str) -> str:
    native_run = os.getenv("BIOLLM_NATIVE_RUN", "").strip()
    if native_run:
        command = [sys.executable, str(ROOT / "src" / "train_rdna.py"), "generate",
                   "--run", native_run, "--prompt", f"Q: {prompt}\nA:", "--tokens", "32"]
    else:
        command = [sys.executable, str(GENERATOR), "--config",
                   os.getenv("BIOLLM_CONFIG", str(ROOT / "configs/sinclair.yaml")), "--prompt", prompt]
    if not native_run and not GENERATOR.is_file():
        raise RuntimeError(
            "The BioLLM local model is not present in this checkout. "
            "Add src/generate.py and its model files to enable local inference."
        )
    run = subprocess.run(
        command,
        cwd=str(ROOT), capture_output=True, text=True, timeout=180
    )
    if run.returncode != 0:
        detail = (run.stderr or run.stdout or f"Exit code {run.returncode}").strip()
        raise RuntimeError(detail[-2500:])
    answer = (run.stdout or "").strip()
    if not answer:
        raise RuntimeError("The local generator ran but returned no text. Check its logs.")
    return answer


def call_api_model(prompt: str, history):
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        return None
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise RuntimeError("Install the OpenAI client with: pip install openai") from exc
    model = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")
    client = OpenAI(api_key=api_key)
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for item in (history or [])[-16:]:
        if isinstance(item, dict) and item.get("role") in ("user", "assistant"):
            content = item.get("content", "")
            if isinstance(content, str) and content.strip():
                messages.append({"role": item["role"], "content": content})
    messages.append({"role": "user", "content": prompt})
    response = client.chat.completions.create(model=model, messages=messages, temperature=0.5)
    return response.choices[0].message.content or "The model returned an empty response."


def reply(message, history):
    prompt = (message or "").strip()
    history = history or []
    if not prompt:
        return "", history
    try:
        # Prefer the local BioLLM model when its inference script exists.
        answer = call_local_model(prompt) if GENERATOR.is_file() else call_api_model(prompt, history)
        if answer is None:
            answer = (
                "**The interface is working, but no model is connected yet.**\n\n"
                "To use an API-backed model, set `OPENAI_API_KEY` in your environment and "
                "install `openai`. To use your own trained BioLLM, add `src/generate.py` "
                "and its model files to this project. I won't invent an AI response while "
                "the model is disconnected."
            )
    except Exception as exc:
        answer = f"**Model connection error**\n\n```text\n{str(exc)}\n```"
    updated = history + [
        {"role": "user", "content": prompt},
        {"role": "assistant", "content": answer},
    ]
    return "", updated


def test_interface():
    native_run = os.getenv("BIOLLM_NATIVE_RUN", "").strip()
    local_ready = GENERATOR.is_file()
    api_ready = bool(os.getenv("OPENAI_API_KEY", "").strip())
    if native_run:
        model_status = "Native run configured; Vulkan adapter and checkpoint are checked at inference time."
    elif local_ready:
        model_status = "Local BioLLM generator found."
    elif api_ready:
        model_status = "OpenAI API key detected; API model can be called."
    else:
        model_status = "No model connected yet. Add local model files or configure an API key."
    return f"**UI test passed.** Gradio is running and the chat controls are wired.\n\n{model_status}"

with gr.Blocks(title="BioLLM") as demo:
    with gr.Row(elem_id="topbar", equal_height=True):
        with gr.Column(scale=5, elem_id="brand"):
            gr.Image(value=str(LOGO), show_label=False, container=False, interactive=False, height=68)
        with gr.Column(scale=2, min_width=170):
            gr.Markdown('<div style="text-align:right;padding-top:22px"><span class="pill">AI · BIOLOGY · RESEARCH</span></div>')

    gr.HTML("""<div class="hero"><div class="eyebrow">Ask · Learn · Explore</div><h1>Your ideas, in conversation.</h1><p>A focused AI workspace for biology, bioscience, biotechnology, and longevity research.</p></div>""")

    with gr.Row(equal_height=False):
        with gr.Column(scale=7, elem_id="workspace"):
            with gr.Row():
                gr.Markdown("**BioLLM Assistant**  <span style='color:#aaa3bd;font-size:12px'>· Ready to chat</span>")
                clear = gr.Button("Clear chat", size="sm", variant="secondary", scale=0)
            chat = gr.Chatbot(value=[], height=480, elem_id="chatbot", buttons=["copy", "copy_all"], placeholder="<div style='text-align:center;color:#a6a3b8;padding:48px 10px'><h2>Welcome to BioLLM</h2><p>Ask a question to start a conversation.</p></div>")
            with gr.Row():
                prompt = gr.Textbox(placeholder="Ask BioLLM anything...", show_label=False, lines=2, max_lines=5, elem_id="prompt", scale=8)
                send = gr.Button("Send ↗", variant="primary", scale=1, min_width=95)
            gr.Markdown("<div style='color:#938ba8;font-size:11px'>Enter to send · Shift + Enter for a new line</div>")
        with gr.Column(scale=3, min_width=230):
            gr.HTML("""<div class="panel"><h3>Explore</h3><p>Cell biology · Genetics · Neuroscience · Epigenetics · Stem cells · Aging science · Biochemistry</p></div><div class="panel"><h3>Models</h3><p><span class="pill">SINCLAIR</span><br>Learning and study assistant.</p><p><span style="color:#a6a3b8;font-size:10px;letter-spacing:1px">PLANNED</span><br>Yamanaka — deep research mode.</p></div><div class="panel"><h3>Connection check</h3><p>Run a quick test to confirm the interface is responding. Model connection is checked separately.</p></div>""")
            test = gr.Button("Test interface", variant="secondary")
            test_result = gr.Markdown()

    gr.Markdown("<div id='status'>Educational and research use only. BioLLM can make mistakes; verify important claims with reliable scientific sources. Not medical advice.</div>")

    send.click(reply, inputs=[prompt, chat], outputs=[prompt, chat])
    prompt.submit(reply, inputs=[prompt, chat], outputs=[prompt, chat])
    clear.click(lambda: ([], ""), outputs=[chat, prompt])
    test.click(test_interface, outputs=[test_result])

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7860, theme=gr.themes.Base(), css=CSS)
