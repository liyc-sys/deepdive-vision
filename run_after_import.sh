#!/bin/bash
# 等待 mongoimport 完成，然后建索引并启动生成

export http_proxy="http://httpproxy.glm.ai:8888"
export https_proxy="http://httpproxy.glm.ai:8888"
export no_proxy="127.0.0.1,localhost,platform.glm.ai"

BASE=/workspace/math_science_data_cloud/lyc/0221
MONGO_URI=mongodb://127.0.0.1:27017
LOG=${BASE}/run_after_import.log

echo "[$(date)] 等待 mongoimport 完成..." | tee -a ${LOG}

# 等待 mongoimport 进程结束
while pgrep -f "mongoimport" > /dev/null 2>&1 || docker ps | grep -q "mongoimport"; do
    COUNT=$(docker exec kilt_mongo mongosh --quiet --eval \
        'db.getSiblingDB("kilt").knowledgesource.estimatedDocumentCount()' 2>/dev/null || echo "0")
    echo "[$(date)] 导入中... 已导入约 ${COUNT} 条" | tee -a ${LOG}
    sleep 30
done

# 再等一会确保完全写入
sleep 10

COUNT=$(docker exec kilt_mongo mongosh --quiet --eval \
    'db.getSiblingDB("kilt").knowledgesource.estimatedDocumentCount()' 2>/dev/null || echo "0")
echo "[$(date)] 导入完成，共 ${COUNT} 条文档" | tee -a ${LOG}

# 最终校验导入日志
tail -3 ${BASE}/mongoimport.log | tee -a ${LOG}

echo "[$(date)] 建索引..." | tee -a ${LOG}
docker exec kilt_mongo mongosh --eval \
    'db.getSiblingDB("kilt").knowledgesource.createIndex(
       { wikipedia_title: "text", text: "text" }, { background: true })' | tee -a ${LOG}
docker exec kilt_mongo mongosh --eval \
    'db.getSiblingDB("kilt").knowledgesource.createIndex({ wikipedia_id: 1 })' | tee -a ${LOG}
docker exec kilt_mongo mongosh --eval \
    'db.getSiblingDB("kilt").knowledgesource.createIndex({ wikipedia_title: 1 })' | tee -a ${LOG}
echo "[$(date)] 索引创建完成" | tee -a ${LOG}

echo "[$(date)] 测试 KILT 连接..." | tee -a ${LOG}
cd ${BASE}
python3 -c "
import os
os.environ['MONGO_URI'] = '${MONGO_URI}'
from kilt_query import KiltClient
c = KiltClient(mongo_uri='${MONGO_URI}')
res = c.kilt_search('Mandelbrot set', size=2)
hits = res.get('hits', {}).get('hits', [])
if hits:
    print('[OK] KILT 连接成功:', hits[0]['_source'].get('wikipedia_title'))
else:
    print('[WARN] 查询无结果')
" | tee -a ${LOG}

echo "[$(date)] 启动生成..." | tee -a ${LOG}
export MONGO_URI=${MONGO_URI}
mkdir -p ${BASE}/output

python3 ${BASE}/generate_e2hqa_wiki.py \
    --seed ${BASE}/seed/seed.json \
    --output-data ${BASE}/output/hle_wiki_$(date +%m%d).jsonl \
    --output-trace ${BASE}/output/hle_wiki_$(date +%m%d)_trace.jsonl \
    --model doubao-seed-1-8-251228 \
    --max-workers 10 \
    --max-search-iterations 15 \
    --num-samples 200 \
    --mongo-uri ${MONGO_URI} \
    2>&1 | tee -a ${LOG}

echo "[$(date)] 全部完成！" | tee -a ${LOG}
