# DeepSeek-V4.1-Flash-1017 on four DGX Sparks, switchless ring

One vLLM instance, tensor parallel across four NVIDIA DGX Sparks cabled as a QSFP ring with no switch. Full 1M context, 16 concurrent sequences, stock NCCL.

Status: one home cluster, one set of runs on 2026-12-13. Treat the numbers as a single data point.

## Hardware and software

| Item | Value |
|---|---|
| Nodes | 4 x DGX Spark (GB10, 128 GB unified memory) |
| Interconnect | 4 QSFP112 DAC cables, port 0 of each node to port 1 of the next, last back to first |
| Kernel / driver | 7.0.0-1027-nvidia / 580.196.07 |
| Tooling | [eugr/spark-vllm-docker](https://github.com/eugr/spark-vllm-docker) at `b99c9a2c31dfbae4c58b5dda368fea76aacdc9a4` |
| Image | `eugr/spark-vllm-b12x@sha256:19ab778dd57f019c44caf5df91a671cf688923d1ca9fa8ce92be0c9acb46d215` |
| vLLM in image | `0.1.dev21830+g8244d1c44.d20261102`, FlashInfer 0.7.1, NCCL 2.32.3, PyTorch 2.13.0+cu130 |
| Model | `deepseek-ai/DeepSeek-V4.1-Flash-1017` at `08c8657f02291e11b6f6b63e0e16014f8e748518` (510 GB download, 476 GB on disk per node) |

## Ring setup

Before starting: update all nodes to the same DGX OS level, remove any CX7 addresses left from an older cluster layout (for example an old `/etc/netplan/40-cx7.yaml`), and reboot with the final cabling in place.

On node 1, with management IPs listed in cable order:

```bash
git clone https://github.com/eugr/spark-vllm-docker.git && cd spark-vllm-docker
./setup-cluster.sh NODE1 NODE2 NODE3 NODE4 --topology ring --mtu 1500 --dry-run
./setup-cluster.sh NODE1 NODE2 NODE3 NODE4 --topology ring --mtu 1500
./setup-cluster.sh --doctor --dry-run
```

The helper writes `/etc/netplan/98-spark-vllm-docker.yaml` on each node (two /24 subnets per cable out of 10.20.0.0/16), sets up SSH between nodes, and saves these NCCL settings for the container:

```
NCCL_ALGO=Ring
NCCL_NET_PLUGIN=none
NCCL_IB_SUBNET_AWARE_ROUTING=1
NCCL_IB_MERGE_NICS=0
```

`NCCL_ALGO=Ring` matters: nodes 1 and 3 (and 2 and 4) have no direct link.

Checks that were done here:

- `lldpctl` on every node to confirm each cable lands on the expected neighbour and port.
- `ib_write_bw -R --report_gbits -D 4` on both rails of every cable, both directions. All 16 results were about 108.8 Gb/s. A rail near 13 Gb/s means the known low-speed state; power-cycle that node with the cables left in.

The link speed shown by `ethtool` (200000) does not reveal that state. Only a throughput test does.

## Serving

Copy `deepseek-v4.1-flash-1017-4x-ring.yaml` into `recipes/4x-spark-cluster/` of the tooling repo, then on node 1:

```bash
./build-and-copy.sh --exp-b12x -c --copy-parallel
./hf-download.sh -c --copy-parallel deepseek-ai/DeepSeek-V4.1-Flash-1017
./run-recipe.sh recipes/4x-spark-cluster/deepseek-v4.1-flash-1017-4x-ring.yaml
```

Stop with `./launch-cluster.sh stop`. The API is OpenAI-compatible on port 8000 of node 1.

Differences from the upstream `4x-spark-cluster/deepseek-v4.1-flash.yaml` recipe:

| Setting | Upstream | Here | Why |
|---|---|---|---|
| Model repo | `deepseek-ai/DeepSeek-V4.1-Flash` | `deepseek-ai/DeepSeek-V4.1-Flash-1017` | the two repos hold different weight files; 1017 is the later revision |
| `max_num_seqs` | 2 | 16 | serve many agents at once |
| `max_num_batched_tokens` | 4096 | 8192 | faster prefill when several long prompts arrive together |

Everything else is upstream: b12x linear, MoE and attention backends, DSpark speculative decoding with 7 draft tokens, Engram tables read from disk, prefix caching, automatic max model length.

At startup vLLM reported 16.6 GiB of KV cache per node, 13.6M tokens in total, and accepted the full 1,048,576 token context. Each node had 2 to 5 GB of memory free while serving. A cold start takes 10 to 25 minutes.

## API key and start on boot

`start.sh` and `deepseek-serve.service` run the recipe as a systemd service on node 1. Adjust the user name and paths, then:

```bash
mkdir -p ~/deepseek-serve && umask 077
python3 -c "import secrets;print('VLLM_API_KEY=sk-home-'+secrets.token_urlsafe(36))" > ~/deepseek-serve/api-key.env
cp start.sh ~/deepseek-serve/ && chmod 700 ~/deepseek-serve/start.sh
sudo cp deepseek-serve.service /etc/systemd/system/ && sudo systemctl daemon-reload
sudo systemctl enable --now deepseek-serve
```

The service waits until all four nodes answer over SSH with Docker running, then launches. vLLM reads the key from `VLLM_API_KEY` and requires it as a bearer token. The key is visible in process arguments on the nodes.

## Client notes

- Codex sends reasoning effort `medium`. This model accepts only `low`, `high`, `xhigh`, `max` or an integer and answers 400 otherwise. Map `medium` to an accepted value in the client or in a gateway in front of the server.
- Claude Code, Codex (with that mapping) and OpenCode each completed a real file-edit or tool-using task through a LiteLLM gateway in front of this server.

## Results

`bench.py` sends streaming chat requests with unique prompts, so nothing hits the prefix cache. Arguments: concurrency, approximate prompt tokens, max output tokens, `code` or `prose`.

Final configuration (16 sequences, 8192 batch):

| Test | Prompt tokens | Time to first token | Per stream | Total |
|---|---|---|---|---|
| 1 stream, code | 66 | 0.2 s | 66.4 tok/s | 65 tok/s |
| 8 streams, code | 66 | 0.9 s | 24.3 tok/s | 176 tok/s |
| 16 streams, code | 66 | 1.0 s | 16.0 tok/s | 230 tok/s |
| 8 streams, code | 15.6K each | 19.0 s median, 29.5 s max | 15.5 tok/s | 69 tok/s |
| 1 stream, code | 120K | 30.3 s | 66.2 tok/s | |

Same model with other settings, for comparison:

| Configuration | Test | Per stream | Total | Time to first token |
|---|---|---|---|---|
| 2 seqs, 4096 batch | 1 stream, code | 70.7 tok/s | 69 tok/s | 0.3 s |
| 2 seqs, 4096 batch | 1 stream, prose | 51.3 tok/s | 51 tok/s | 0.2 s |
| 2 seqs, 4096 batch | 2 streams, code | 51.8 tok/s | 92 tok/s | 0.5 s |
| 2 seqs, 4096 batch | 1 stream, 124K prompt | 68.3 tok/s | | 34.1 s |
| 2 seqs, 4096 batch | 1 stream, 388K prompt | 66.8 tok/s | | 127 s |
| 16 seqs, 4096 batch | 1 stream, code | 55.5 tok/s | 55 tok/s | 0.3 s |
| 16 seqs, 4096 batch | 4 streams, code | 35.5 tok/s | 132 tok/s | 0.6 s |
| 16 seqs, 4096 batch | 8 streams, code | 24.6 tok/s | 180 tok/s | 0.6 s |
| 16 seqs, 4096 batch | 16 streams, code | 15.7 tok/s | 228 tok/s | 0.8 s |
| 16 seqs, 4096 batch | 16 streams, prose | 12.8 tok/s | 196 tok/s | 0.7 s |
| 16 seqs, 4096 batch | 8 streams, 15.7K prompt each | 13.3 tok/s | 56 tok/s | 25.0 s median, 38.4 s max |

What the numbers say:

- Decode speed does not fall as the prompt grows. Prefill runs at about 3,000 to 4,000 tokens per second.
- Per stream speed drops as streams are added while the total keeps rising.
- Several cold long prompts arriving together are the slow case.

## Not covered

- No quality evaluation was run.
- Tool calling was checked with one request (two parallel calls came back correctly), not with an agent workload.
- No standalone nccl-tests run; the TP=4 model load was the NCCL test.
- MTU 9000 was not compared against 1500.

## Credit

The recipe file is a modified copy of `recipes/4x-spark-cluster/deepseek-v4.1-flash.yaml` from eugr/spark-vllm-docker, and the ring setup uses that project's helper scripts.

Licensed under MIT (see `LICENSE`), including eugr's copyright notice for the modified recipe.
