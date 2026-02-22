#!/bin/bash
# Wiki 版 E2HQA 生成脚本
# 依赖：MongoDB 已启动并导入 KILT 快照（见 e2hqa_generator_wiki.py 顶部注释）

BASE=/workspace/math_science_data_cloud/lyc/0221

python ${BASE}/generate_e2hqa_wiki.py \
    --seed ${BASE}/seed/seed.json \
    --output-data ${BASE}/output/hle_wiki_$(date +%m%d).jsonl \
    --output-trace ${BASE}/output/hle_wiki_$(date +%m%d)_trace.jsonl \
    --model doubao-seed-1-8-251228 \
    --max-workers 10 \
    --max-search-iterations 15 \
    --num-samples 200 \
    --mongo-uri ${MONGO_URI:-mongodb://localhost:27017}
