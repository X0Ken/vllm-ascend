# DeepSeek V4.1 Flash on A3 with separate prefill and decode

This experimental path targets vLLM 0.34.0 with the matching Ascend plugin,
Mooncake and the W4A8 1214 checkpoint. The default CED role is off.
The example launches a partial prefill model and a full decode model.
Do not expose the prefill endpoint to clients. Its one output token is
an internal marker and must never be returned as generated text.

## Launch

Set VLLM_HOST_IP separately on each node to its routable transfer address.
Set VLLM_API_KEY from a shared secret file. Use the same key in the proxy.
Run from this directory in an environment with access to the model,
driver and assigned devices. Use --dry-run first to inspect the command.

For one 16-device node, start these processes in the same container with
all 16 devices available. Each role selects a disjoint group of eight.

```sh
python3 a3_pd.py --role prefill --model "$MODEL" --tp 8 --dp 1
python3 a3_pd.py --role decode --model "$MODEL" --tp 8 --dp 1
```

For two nodes, run prefill on one node and decode on the other with
--dp 2 for each. Each role then uses all 16 devices on its host. The HTTP
servers listen on loopback. Forward the remote decode port 18991 to the
proxy node over an authenticated tunnel. Mooncake requires direct network
connectivity between workers independent of the HTTP tunnel.

Set QC_PD_PROXY_CONFIG to the path of a private JSON file like this one.

```json
{
  "prefill_url": "http://127.0.0.1:18990",
  "decode_url": "http://127.0.0.1:18991",
  "key_file": "/run/secrets/api-key"
}
```

Run the proxy on the prefill host.

```sh
python3 -m uvicorn pd_proxy:app --host 127.0.0.1 --port 18992
```

The test client explicitly sets X-data-parallel-rank for each request,
round-robin across the two DP ranks on a two-node run. The proxy defaults
to rank zero if the header is absent. It forwards real transfer metadata
and reports prefill usage separately.

## Cache accounting

Both roles use the same reusable prefix boundary, the largest full 128-token
block ending before the last prompt token. For 102400 input tokens and a
97280-token shared prefix, prefill computes 4992 new tokens and decode
computes 128. Each role also pays for bounded sliding-window replay. Named
transfers exclude private SWA and draft state from the restored groups.
Validate cold and warm outputs against full-model token IDs and check
external cache hits before relying on performance numbers. The example
does not implement a production router, failover or admission control.
