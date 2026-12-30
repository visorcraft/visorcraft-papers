#!/bin/bash
# usage: containers.sh start|stop
MONGRELDB_BENCH_ROOT="${MONGRELDB_BENCH_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$MONGRELDB_BENCH_ROOT"
mkdir -p containers/pg containers/qdrant
case "$1" in
start)
  if docker container exists mdbbench_pg; then docker start mdbbench_pg; else
    docker run -d --name mdbbench_pg --cpus 8 --memory 8g --shm-size 1g -p 127.0.0.1:55440:5432 \
      -e POSTGRES_USER=postgres -e POSTGRES_HOST_AUTH_METHOD=trust -v $PWD/containers/pg:/var/lib/postgresql/data \
      docker.io/pgvector/pgvector:pg17 -c shared_buffers=2GB -c maintenance_work_mem=1GB -c max_connections=100; fi
  if docker container exists mdbbench_qdrant; then docker start mdbbench_qdrant; else
    docker run -d --name mdbbench_qdrant --cpus 8 --memory 8g -p 127.0.0.1:56433:6333 -p 127.0.0.1:56434:6334 \
      -v $PWD/containers/qdrant:/qdrant/storage docker.io/qdrant/qdrant:latest; fi
  for i in $(seq 60); do docker exec mdbbench_pg pg_isready -h 127.0.0.1 -U postgres >/dev/null 2>&1 && curl -sf localhost:56433/readyz >/dev/null && exit 0; sleep 1; done; exit 1;;
stop) docker stop mdbbench_pg mdbbench_qdrant;;
esac
