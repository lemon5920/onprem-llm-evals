"""What sampling defaults the server applies and what a request sends: the server manifest's
`model.generation_config`, and `--repetition-penalty` (1.05 by default since 2026-12-05; `server` sends none)."""

import json

import pytest

from onprem_llm_evals import chat, server_manifest

# Shaped like the generation_config.json of Qwen/Qwen2.5-7B-Instruct (repetition_penalty 1.05, as #25 quotes).
QWEN = {"bos_token_id": 151643, "pad_token_id": 151643, "do_sample": True, "eos_token_id": [151645, 151643],
        "repetition_penalty": 1.05, "temperature": 0.7, "top_p": 0.8, "top_k": 20, "transformers_version": "4.37.0"}
# What `GenerationConfig.to_diff_dict()` would keep of it: the fields unlike transformers' defaults.
QWEN_DIFF = {k: v for k, v in QWEN.items() if k not in ("transformers_version",)}


def hf_cache(tmp_path, monkeypatch, model="Qwen/Qwen2.5-7B-Instruct", generation=QWEN):
    repo = tmp_path / "hub" / ("models--" + model.replace("/", "--"))
    snapshot = repo / "snapshots" / "abc123"
    snapshot.mkdir(parents=True)
    (repo / "refs").mkdir()
    (repo / "refs" / "main").write_text("abc123")
    (snapshot / "config.json").write_text(json.dumps({"torch_dtype": "bfloat16"}))
    if generation is not None:
        (snapshot / "generation_config.json").write_text(json.dumps(generation))
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hub"))
    return snapshot


def test_vllm_defaults_are_the_diff_kept_to_sampling_fields_then_the_override(tmp_path):
    def diff(_):
        return QWEN_DIFF | {"max_new_tokens": 2048}
    assert server_manifest.vllm_server_defaults(tmp_path, {}, diff) == {
        "repetition_penalty": 1.05, "temperature": 0.7, "top_k": 20, "top_p": 0.8, "max_tokens": 2048}
    assert server_manifest.vllm_server_defaults(tmp_path, {"repetition_penalty": 1.0}, diff)["repetition_penalty"] == 1.0
    # --generation-config vllm: only the override.
    assert server_manifest.vllm_server_defaults(None, {}, diff) == {}
    assert server_manifest.vllm_server_defaults(None, {"top_k": 5}, diff) == {"top_k": 5}


def test_the_manifest_keeps_the_file_the_engine_reads_and_the_flags(tmp_path, monkeypatch):
    hf_cache(tmp_path, monkeypatch)
    monkeypatch.setattr(server_manifest, "_transformers_diff", lambda directory: QWEN_DIFF)
    argv = ["vllm", "serve", "Qwen/Qwen2.5-7B-Instruct", "--port", "8000"]
    described = server_manifest.describe_generation_config("vllm", "Qwen/Qwen2.5-7B-Instruct", argv)
    assert described["launch"] == {"generation_config": "auto", "override_generation_config": None}
    assert described["file"] == QWEN
    assert described["server_defaults"]["repetition_penalty"] == 1.05

    off = server_manifest.describe_generation_config(
        "vllm", "Qwen/Qwen2.5-7B-Instruct", [*argv, "--generation-config", "vllm",
                                              "--override-generation-config", '{"repetition_penalty": 1.0}'])
    assert off == {"launch": {"generation_config": "vllm", "override_generation_config": '{"repetition_penalty": 1.0}'},
                   "file": None, "server_defaults": {"repetition_penalty": 1.0}}


def test_the_manifest_says_why_when_it_cannot_work_the_defaults_out(tmp_path, monkeypatch):
    hf_cache(tmp_path, monkeypatch)
    argv = ["vllm", "serve", "m", "--port", "8000"]

    def no_transformers(directory):
        raise ImportError("transformers")
    monkeypatch.setattr(server_manifest, "_transformers_diff", no_transformers)
    described = server_manifest.describe_generation_config("vllm", "Qwen/Qwen2.5-7B-Instruct", argv)
    assert described["file"] == QWEN and "unknown" in described["server_defaults"]
    sglang = server_manifest.describe_generation_config("sglang", "Qwen/Qwen2.5-7B-Instruct", argv)
    assert sglang["file"] == QWEN and sglang["server_defaults"] == {"unknown": "not worked out for sglang"}
    bad = server_manifest.describe_generation_config("vllm", "Qwen/Qwen2.5-7B-Instruct",
                                                     [*argv, "--override-generation-config", "{not json"])
    assert "not JSON" in bad["server_defaults"]["unknown"]
    missing = server_manifest.describe_generation_config("vllm", "org/absent", argv)
    assert "not in local Hugging Face cache" in missing["file"]["unknown"]


def test_a_model_without_the_file_records_none_for_it(tmp_path, monkeypatch):
    hf_cache(tmp_path, monkeypatch, generation=None)
    monkeypatch.setattr(server_manifest, "_transformers_diff", lambda directory: {"bos_token_id": 1})
    described = server_manifest.describe_generation_config(
        "vllm", "Qwen/Qwen2.5-7B-Instruct", ["vllm", "serve", "m", "--port", "8000"])
    assert described["file"] is None and described["server_defaults"] == {}


def test_build_puts_it_under_the_model(tmp_path, monkeypatch):
    hf_cache(tmp_path, monkeypatch)
    monkeypatch.setattr(server_manifest, "_transformers_diff", lambda directory: QWEN_DIFF)
    manifest = server_manifest.build("vllm-cuda", "Qwen/Qwen2.5-7B-Instruct",
                                     ["vllm", "serve", "Qwen/Qwen2.5-7B-Instruct", "--port", "8000"])
    assert manifest["model"]["generation_config"]["server_defaults"]["repetition_penalty"] == 1.05
    assert manifest["model"]["snapshot"]["revision"] == "abc123"


def test_a_request_sends_repetition_penalty_only_when_given():
    assert chat.sampling_options(None) == {}
    assert chat.sampling_options(1.0) == {"repetition_penalty": 1.0}
    for bad in (0, float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="must be a positive finite number"):
            chat.sampling_options(bad)
    plain = chat.ChatRequest(model="m", messages=[], max_tokens=8, temperature=0.0, stream=True,
                             options=chat.sampling_options(None))
    assert plain.parameters() == chat.ChatRequest(model="m", messages=[], max_tokens=8, temperature=0.0,
                                                  stream=True).parameters()


@pytest.mark.parametrize("value, message", [
    ("0", "must be a positive finite number"),
    ("nan", "must be a positive finite number"),
    ("inf", "must be a positive finite number"),
    ("-inf", "must be a positive finite number"),
    ("abc", "expected a number or 'server'"),
])
def test_the_repetition_penalty_flag_takes_a_positive_number_or_server(capsys, value, message):
    from onprem_llm_evals.rag import cli as rag_cli
    with pytest.raises(SystemExit):
        rag_cli.main(["ask", "q", f"--repetition-penalty={value}"])  # = so that -inf is not read as an option
    assert message in capsys.readouterr().err
