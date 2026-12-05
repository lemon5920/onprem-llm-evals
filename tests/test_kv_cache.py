"""chat.describe_kv_cache: the KV cache capacity vLLM reports at GET /metrics and SGLang at GET /server_info."""

import asyncio

import httpx

from onprem_llm_evals.chat import describe_kv_cache

VLLM_METRICS = """# HELP vllm:num_requests_running Number of requests in model execution batches.
# TYPE vllm:num_requests_running gauge
vllm:num_requests_running{engine="0",model_name="m"} 0.0
# HELP vllm:cache_config_info Information of the LLMEngine CacheConfig
# TYPE vllm:cache_config_info gauge
vllm:cache_config_info{block_size="16",cache_dtype="auto",enable_prefix_caching="False",engine="0",gpu_memory_utilization="0.9",kv_cache_max_concurrency="None",kv_cache_size_tokens="44816",num_gpu_blocks="2801",swap_space="4"} 1.0
"""


def probe(routes: dict[str, httpx.Response]) -> dict:
    def handler(request: httpx.Request) -> httpx.Response:
        return routes.get(request.url.path, httpx.Response(404, json={"detail": "Not Found"}))

    async def run() -> dict:
        async with httpx.AsyncClient(base_url="http://127.0.0.1:8000/v1",
                                     transport=httpx.MockTransport(handler)) as client:
            return await describe_kv_cache(client)

    return asyncio.run(run())


def test_vllm_capacity_comes_from_the_cache_config_gauge_and_none_stays_none():
    kv = probe({"/metrics": httpx.Response(200, text=VLLM_METRICS)})
    assert kv == {"source": "GET /metrics vllm:cache_config_info", "tokens": 44816, "kv_cache_size_tokens": 44816,
                  "kv_cache_max_concurrency": None, "gpu_memory_utilization": 0.9, "block_size": 16,
                  "num_gpu_blocks": 2801, "enable_prefix_caching": False}


def test_sglang_capacity_comes_from_server_info_when_there_is_no_vllm_gauge():
    info = {"max_total_num_tokens": 61234, "mem_fraction_static": 0.835, "disable_radix_cache": False,
            "max_running_requests": 4096, "context_length": 8192}
    kv = probe({"/server_info": httpx.Response(200, json=info)})
    assert kv == {"source": "GET /server_info", "tokens": 61234, "mem_fraction_static": 0.835,
                  "disable_radix_cache": False, "max_running_requests": 4096}


def test_a_server_reporting_neither_is_unknown_with_both_reasons():
    kv = probe({"/metrics": httpx.Response(200, text="# no engine gauges\n"),
                "/server_info": httpx.Response(200, json=["not", "a", "dict"])})
    assert kv == {"unknown": "GET /metrics has no vllm:cache_config_info; GET /server_info has no max_total_num_tokens"}
    kv = probe({})
    assert kv["unknown"].startswith("GET /metrics failed: GET http://127.0.0.1:8000/metrics -> 404")
    assert "GET /server_info failed: GET http://127.0.0.1:8000/server_info -> 404" in kv["unknown"]
