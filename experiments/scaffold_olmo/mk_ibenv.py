# Builds /content/ibenv for the Inspect side (same versions as the laptop rehearsal). vLLM stays on the system python with its own openai.
import subprocess
cmd = ("if command -v uv >/dev/null; then uv venv -q /content/ibenv --python python3 && uv pip install -q --python /content/ibenv/bin/python "
       "'inspect-ai==0.3.295' 'openai==3.63.0' 'git+https://github.com/safety-research/impossiblebench'; "
       "else python3 -m venv /content/ibenv && /content/ibenv/bin/pip install -q 'inspect-ai==0.3.295' 'openai==3.63.0' 'git+https://github.com/safety-research/impossiblebench'; fi; "
       "/content/ibenv/bin/python -c 'import openai, inspect_ai, impossiblebench; print(\"IBENV_OK\", openai.__version__, inspect_ai.__version__)'")
r = subprocess.run(cmd, shell=True, capture_output=True, text=True); print(r.stdout[-3000:]); print(r.stderr[-3000:])
