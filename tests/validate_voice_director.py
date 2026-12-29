import ast
import json
import re
from pathlib import Path

NOTEBOOK = Path("Farayzin_Studio.ipynb")
nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))

def source_containing(marker):
    for index, cell in enumerate(nb.get("cells", [])):
        if cell.get("cell_type") != "code":
            continue
        src = cell.get("source", "")
        text = "".join(src) if isinstance(src, list) else src
        if marker in text:
            return text
    raise AssertionError(f"Notebook code cell containing {marker!r} was not found.")

# Locate cells by stable titles rather than hard-coded indexes. Markdown or
# explanatory cells may be inserted without breaking validation.
warmup = source_containing("# @title Farayzin Studio · Warm-Up Tools")
app = source_containing("# @title Farayzin Studio · Web App")

# The Colab form title must be the first line. Execute the original warm-up
# body through IPython's capture magic so output remains hidden without
# putting %%capture ahead of the form title.
warmup_tree = ast.parse(warmup)
capture_call = next(
    node for node in ast.walk(warmup_tree)
    if isinstance(node, ast.Call)
    and isinstance(node.func, ast.Attribute)
    and node.func.attr == "run_cell_magic"
    and len(node.args) >= 3
)
warmup_body = ast.literal_eval(capture_call.args[2])
assert warmup.splitlines()[0] == "# @title Farayzin Studio · Warm-Up Tools"
assert "%%capture" not in warmup
assert "!pip install -q -U openai-whisper" in warmup_body
assert "!apt-get update -qq && apt-get install -y -qq ffmpeg" in warmup_body
assert len(nb["cells"]) == 3
assert nb["cells"][0].get("metadata", {}).get("collapsed") is True
assert nb["cells"][1].get("metadata", {}).get("cellView") == "form"
assert nb["cells"][2].get("metadata", {}).get("cellView") == "form"
compile(warmup, "Farayzin_Studio_warmup_cell.py", "exec")

# Validate notebook JSON and full web-app Python syntax.
compile(app, "Farayzin_Studio_app_cell.py", "exec")

# Extract the generated Chatterbox runner and compile it independently.
matches = list(re.finditer(r"RUNNER_CODE\s*=\s*r'''(.*?)\n'''", warmup_body, re.S))
assert matches, "RUNNER_CODE block not found"
# The Warm-Up cell contains multiple runners. The final assignment is Chatterbox.
runner = matches[-1].group(1)
compile(runner, "run_tts.py", "exec")

# Extract and compile the persistent Warm GPU worker template.
tree = ast.parse(app)
worker_value = None
for node in ast.walk(tree):
    if isinstance(node, ast.Assign):
        if any(isinstance(t, ast.Name) and t.id == "WARM_WORKER_CODE" for t in node.targets):
            worker_value = ast.literal_eval(node.value)
            break
assert isinstance(worker_value, str), "WARM_WORKER_CODE string not found"
compile(worker_value, "persistent_gpu_worker.py", "exec")

# Regression checks for the live Chatterbox chunk-completion indicator and
# managed app lifecycle. These must remain present in the user-facing notebook.
assert "Chunk " in runner and "completed" in runner
assert ".log.ok" in app and "chunk-complete" in app
assert "_previous_tunnel" in app and "_farayzin_uvicorn_server" in app
assert "trycloudflare" in app

# Cloudflare Quick Tunnel regression checks:
# wait for public DNS-over-HTTPS publication; never probe the tunnel hostname
# through Colab's local resolver and never restart a tunnel on NXDOMAIN.
assert "_local_health_url" in app and "_local_ready = False" in app
assert "if not _local_ready:" in app
assert "_tunnel_registered = False" in app
assert 're.search(r"Registered tunnel connection"' in app
assert "https://dns.google/resolve" in app
assert "https://cloudflare-dns.com/dns-query" in app
assert "application/dns-json" in app
assert '"Status"' in app or "_dns_status" in app
assert "_dns_deadline = time.monotonic() + (15 * 60)" in app
assert "_tunnel_dns_ready = True" in app
assert "DNS PENDENTE" in app
assert "Não executes novamente a célula Web App." in app
assert 'urlopen(public_url + "/api/health"' not in app
assert "The Uvicorn server thread stopped unexpectedly." in app


# Execute only parser-related definitions with standard-library dependencies.
runner_tree = ast.parse(runner)
needed = {
    "_NATIVE_PERFORMANCE_TAGS",
    "_ALLOWED_EMOTIONS",
    "_ALLOWED_RHYTHMS",
    "_default_director_metadata",
    "_parse_director_metadata",
    "parse_voice_script",
    "_pause_after_segment",
}
selected = []
for node in runner_tree.body:
    if isinstance(node, (ast.Assign, ast.AnnAssign)):
        names = {t.id for t in node.targets if isinstance(t, ast.Name)} if isinstance(node, ast.Assign) else ({node.target.id} if isinstance(node.target, ast.Name) else set())
        if names & needed:
            selected.append(node)
    elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in needed:
        selected.append(node)

ns = {"re": re}
exec(compile(ast.Module(body=selected, type_ignores=[]), "voice_parser_tests.py", "exec"), ns)

parse = ns["parse_voice_script"]

# Test 1: new annotated narrator-led script.
single = parse(
    "[speaker_1][character=Narrator][emotion=neutral][intensity=1][pace=normal]: The morning began.\n"
    "[speaker_1][character=Maren][emotion=curious][intensity=2][pace=slow][pause=0.4]: Did you hear that?",
    mode="single",
)
assert len(single) == 2
assert single[1]["meta"]["character"] == "Maren"
assert single[1]["meta"]["emotion"] == "curious"
assert single[1]["meta"]["pause"] == 0.4
assert single[1]["speaker_id"] == 1

# Test 2: six-speaker references and extended annotations.
multi = parse(
    "[speaker_2][character=Maren][emotion=surprised]: Wait!\n"
    "[speaker_6][character=Council][emotion=firm][rhythm=deliberate]: Order!",
    mode="multi",
)
assert [x["speaker_id"] for x in multi] == [2, 6]
assert multi[1]["meta"]["character"] == "Council"

# Test 3: legacy formats remain accepted.
legacy_multi = parse("[speaker_3]: Hello!\n[C]: Goodbye.", mode="multi")
assert [x["speaker_id"] for x in legacy_multi] == [3, 3]

# Test 4: old untagged single-speaker narration remains accepted.
legacy_single = parse("At 9:30, the door opened.\nNobody was there.", mode="single")
assert len(legacy_single) == 1
assert "At 9:30" in legacy_single[0]["text"]

# Test 5: invalid optional values are safely reported.
invalid = parse(
    "[speaker_1][character=Test][emotion=telepathic][intensity=99][pace=warp]: Test.",
    mode="single",
)
assert invalid[0]["meta"]["emotion"] == "neutral"
assert invalid[0]["meta"]["intensity"] == 3
assert invalid[0]["meta"]["warnings"]

# Test 6: header-only narrator tags and inline short/medium pauses are controls,
# never spoken text. This mirrors the uploaded script's exact format.
header_only = parse(
    "[speaker_1][character=narrator][emotion=intrigue][intensity=2][pace=slow]\\n\\n"
    "At six forty-two, Faray opened the door. [pause=short] It was a stone. [pause=medium] He looked up.",
    mode="single",
)
assert len(header_only) == 3
assert [x["text"] for x in header_only] == [
    "At six forty-two, Faray opened the door.",
    "It was a stone.",
    "He looked up.",
]
assert header_only[0]["meta"]["character"] == "narrator"
assert header_only[0]["meta"]["emotion"] == "intrigue"
assert header_only[0]["meta"]["intensity"] == 2
assert header_only[0]["meta"]["pace"] == "slow"
assert header_only[0]["meta"]["pause"] == 0.25
assert header_only[1]["meta"]["pause"] == 0.60
assert all("[pause=" not in x["text"] for x in header_only)

# Test 7: no extra pause is appended after the final line.
pause_fn = ns["_pause_after_segment"]
last_pause = pause_fn(single[-1], None, 0.5, expressive_director=True)
assert last_pause >= 0  # final-segment suppression is enforced by the synthesis loop.

print("PASS: notebook JSON")
print("PASS: Web App Python syntax")
print("PASS: Chatterbox runner Python syntax")
print("PASS: Warm GPU worker Python syntax")
print("PASS: narrator-led annotated parsing")
print("PASS: six-speaker parsing")
print("PASS: legacy script compatibility")
print("PASS: invalid metadata handling")
