#!/bin/bash
MONGRELDB_BENCH_ROOT="${MONGRELDB_BENCH_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$MONGRELDB_BENCH_ROOT"
{
date -Is; uname -a; grep PRETTY /etc/os-release; lscpu | grep -E 'Model name|^CPU\(s\)'; free -g | head -2; nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
rustc -V; docker --version
echo "mongreldb tag v0.70.4 commit $(cat src/COMMIT)"
docker exec mdbbench_pg psql -U postgres -Atc "load 'vector'; select extversion, version() from pg_extension where extname='vector'; select name||'='||setting from pg_settings where name ~ '^hnsw|shared_buffers|maintenance_work_mem|synchronous_commit'"
curl -s localhost:56433; echo
docker inspect --format '{{.Name}} {{.ImageName}} {{.Image}} {{.ImageDigest}}' mdbbench_pg mdbbench_qdrant
.venv/bin/python -c "import sqlite3,sqlite_vec;c=sqlite3.connect(':memory:');c.enable_load_extension(True);sqlite_vec.load(c);print('sqlite',sqlite3.sqlite_version,'vec',c.execute('select vec_version()').fetchone()[0])"
grep -E '^(lancedb|pylance|qdrant-client|sqlite-vec|psycopg|pgvector|torch|sentence-transformers|numpy|pyarrow)==' results/pip_freeze.txt
"${LLAMA_SERVER_BIN:-llama-server}" --version 2>&1 | grep -E 'version|built'
sha256sum models/*.gguf
} > results/environment.txt 2>&1
