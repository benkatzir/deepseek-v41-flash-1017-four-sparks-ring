#!/bin/bash
# Starts the home DeepSeek server across the four-Spark ring. Run by deepseek-serve.service.
set -u
cd /home/ben/spark-vllm-docker
. /home/ben/deepseek-serve/api-key.env
# Wait until every node answers over SSH and has Docker running.
NODES=$(grep "^CLUSTER_NODES=" .env | cut -d= -f2 | tr "," " ")
for n in $NODES; do
  until ssh -o BatchMode=yes -o ConnectTimeout=5 "$n" "docker info >/dev/null 2>&1"; do echo "waiting for $n"; sleep 10; done
done
./launch-cluster.sh stop >/dev/null 2>&1 || true
exec ./run-recipe.sh recipes/4x-spark-cluster/deepseek-v4.1-flash-1017-default.yaml -e VLLM_API_KEY="$VLLM_API_KEY"
