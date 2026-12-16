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
# The recipe to serve is named in active-recipe (one line, relative to spark-vllm-docker).
RECIPE=$(cat /home/ben/deepseek-serve/active-recipe)
exec ./run-recipe.sh "$RECIPE" -e VLLM_API_KEY="$VLLM_API_KEY"
