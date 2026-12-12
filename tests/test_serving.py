import asyncio
import json
import sys
from pathlib import Path

import httpx
import pytest

from quant_fr.client import percentile, stream_chat
from quant_fr.serve import PROFILES, ConfigError, build_command, server_env

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import check_api  # noqa: E402
import load_test  # noqa: E402


def env(**kw):
    return {"QUANT_FR_PROFILE": "qwen3-8b", "QUANT_FR_API_KEY": "secret", **kw}


def test_command_for_each_profile(tmp_path):
    for name, profile in PROFILES.items():
        (tmp_path / profile.directory).mkdir()
        (tmp_path / profile.directory / "config.json").write_text("{}")
        cmd = build_command(env(QUANT_FR_PROFILE=name, QUANT_FR_MODEL_DIR=str(tmp_path)))
        assert cmd[:3] == ["vllm", "serve", str(tmp_path / profile.directory)]
        assert cmd[cmd.index("--dtype") + 1] == "float16"
        assert cmd[cmd.index("--served-model-name") + 1] == f"quant-fr-{name}"
        assert "--enable-auto-tool-choice" in cmd
        assert cmd[cmd.index("--tool-call-parser") + 1] == ("mistral" if "ministral" in name else "hermes")
        if profile.thinking_key:
            kwargs = json.loads(cmd[cmd.index("--default-chat-template-kwargs") + 1])
            assert kwargs == {"enable_thinking": False}
        else:
            assert "--default-chat-template-kwargs" not in cmd


def test_thinking_and_extra_args():
    cmd = build_command(env(QUANT_FR_THINKING="1", QUANT_FR_EXTRA_ARGS="--seed 3"), check_files=False)
    assert json.loads(cmd[cmd.index("--default-chat-template-kwargs") + 1]) == {"enable_thinking": True}
    assert cmd[-2:] == ["--seed", "3"]


def test_configuration_errors(tmp_path):
    with pytest.raises(ConfigError, match="QUANT_FR_PROFILE"):
        build_command({"QUANT_FR_API_KEY": "k"}, check_files=False)
    with pytest.raises(ConfigError, match="API_KEY"):
        build_command(env(QUANT_FR_API_KEY=""), check_files=False)
    with pytest.raises(ConfigError, match="introuvable"):
        build_command(env(QUANT_FR_MODEL_DIR=str(tmp_path)))
    with pytest.raises(ConfigError):
        build_command(env(QUANT_FR_GPU_MEMORY="1.5"), check_files=False)
    build_command(env(QUANT_FR_API_KEY="", QUANT_FR_ALLOW_NO_API_KEY="1"), check_files=False)


def test_key_goes_through_environment_only():
    assert all("secret" not in a for a in build_command(env(), check_files=False))
    assert server_env(env())["VLLM_API_KEY"] == "secret"
    assert "VLLM_API_KEY" not in server_env(env(QUANT_FR_API_KEY="", VLLM_API_KEY="old"))


# --- Faux serveur compatible OpenAI, pour tester les clients sans GPU ---

def fake_server(fail: bool = False):
    def handler(request: httpx.Request) -> httpx.Response:
        if request.headers.get("authorization") != "Bearer k" and request.url.path.startswith("/v1"):
            return httpx.Response(401)
        if request.url.path == "/health":
            return httpx.Response(200)
        if request.url.path == "/metrics":
            return httpx.Response(200, text="vllm:num_requests_running 0\n")
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "quant-fr-qwen3-8b"}]})
        body = json.loads(request.content)
        if fail:
            return httpx.Response(500, text="panne")
        if body.get("stream"):
            chunks = [{"choices": [{"delta": {"content": w}}]} for w in ("Bonjour", " à", " tous")]
            chunks.append({"choices": [], "usage": {"completion_tokens": 3}})
            sse = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
            return httpx.Response(200, text=sse, headers={"content-type": "text/event-stream"})
        if body.get("tools"):
            call = {"function": {"name": "chercher_client", "arguments": '{"nom": "Transports Merlin"}'}}
            return httpx.Response(200, json={"choices": [{"message": {"content": None, "tool_calls": [call]}}]})
        if body.get("chat_template_kwargs"):
            return httpx.Response(200, json={"choices": [{"message": {"reasoning": "80 / 0,8", "content": "100 €"}}]})
        if body.get("response_format"):
            content = json.dumps({"nom": "Durand", "ville": "Lyon"})
        else:
            content = "Le contrat de travail fixe les droits et les devoirs du salarié et de l'employeur pour la durée de l'emploi."
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})
    return httpx.MockTransport(handler)


def test_stream_chat_measures_tokens_and_ttft():
    async def go():
        async with httpx.AsyncClient(transport=fake_server(), base_url="http://x", headers={"Authorization": "Bearer k"}) as c:
            return await stream_chat(c, "m", [{"role": "user", "content": "salut"}])
    res = asyncio.run(go())
    assert res.ok and res.text == "Bonjour à tous" and res.output_tokens == 3 and res.ttft is not None


def test_stream_chat_reports_http_errors():
    async def go():
        async with httpx.AsyncClient(transport=fake_server(fail=True), base_url="http://x",
                                     headers={"Authorization": "Bearer k"}) as c:
            return await stream_chat(c, "m", [{"role": "user", "content": "salut"}])
    res = asyncio.run(go())
    assert not res.ok and "500" in res.error


def test_load_level_counts_every_request():
    async def go():
        async with httpx.AsyncClient(transport=fake_server(), base_url="http://x", headers={"Authorization": "Bearer k"}) as c:
            return await load_test.run_level(c, "m", ["a", "b"], concurrency=3, n=7, max_tokens=8)
    level = asyncio.run(go())
    assert level["requests"] == 7 and level["errors"] == 0 and level["output_tokens_per_s"] > 0
    assert "| 3 |" in load_test.table([level])


def test_check_api_on_fake_server(monkeypatch):
    real = httpx.AsyncClient
    monkeypatch.setattr(check_api.httpx, "AsyncClient", lambda **kw: real(transport=fake_server(), **kw))
    results = asyncio.run(check_api.checks("http://x", "k", None))
    assert [ok for _, ok, _ in results] == [True] * len(results), results
    assert {name for name, _, _ in results} >= {"sortie JSON", "appel d'outil", "raisonnement", "streaming", "refus sans clé", "réponse en français"}


def test_percentile_and_french_detector():
    assert percentile([], 50) is None
    assert percentile([1.0, 2.0, 3.0, 4.0], 50) == 2.5
    assert check_api.looks_french("Le chat de la voisine est sur le toit pour la journée.")
    assert not check_api.looks_french("The cat is on the roof for the whole day today.")
