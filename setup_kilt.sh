#!/bin/bash
# KILT 环境一键配置 + 运行脚本
# 包含：MongoDB 启动、数据下载导入、依赖安装、生成运行

set -e

export http_proxy="http://httpproxy.glm.ai:8888"
export https_proxy="http://httpproxy.glm.ai:8888"
export no_proxy="127.0.0.1,localhost,platform.glm.ai"

BASE=/workspace/math_science_data_cloud/lyc/0221
KILT_FILE=${BASE}/kilt_knowledgesource.json
MONGO_CONTAINER=kilt_mongo
MONGO_DATA_DIR=/workspace/math_science_data_cloud/lyc/mongo_data
MONGO_URI=mongodb://127.0.0.1:27017

echo "=========================================="
echo "Step 0: 安装 Python 依赖"
echo "=========================================="
pip install pymongo python-dotenv tqdm -q
echo "[OK] Python 依赖安装完成"

echo "=========================================="
echo "Step 1: 启动 MongoDB"
echo "=========================================="
mkdir -p ${MONGO_DATA_DIR}

if docker ps | grep -q ${MONGO_CONTAINER}; then
    echo "[SKIP] MongoDB 容器已在运行"
else
    if docker ps -a | grep -q ${MONGO_CONTAINER}; then
        echo "[INFO] 重启已有 MongoDB 容器"
        docker start ${MONGO_CONTAINER}
    else
        echo "[INFO] 创建并启动 MongoDB 容器"
        docker run -d \
            --name ${MONGO_CONTAINER} \
            -p 127.0.0.1:27017:27017 \
            -v ${MONGO_DATA_DIR}:/data/db \
            --restart unless-stopped \
            mongo:6
    fi
    echo "[INFO] 等待 MongoDB 启动..."
    sleep 10
fi
echo "[OK] MongoDB 已运行"

echo "=========================================="
echo "Step 2: 下载 KILT 快照 (~35GB)"
echo "=========================================="
if [ -f "${KILT_FILE}" ]; then
    echo "[SKIP] KILT 快照已存在: ${KILT_FILE}"
else
    echo "[INFO] 开始下载，预计需要较长时间..."
    wget -c \
        --no-check-certificate \
        -e use_proxy=yes \
        -e http_proxy=${http_proxy} \
        http://dl.fbaipublicfiles.com/KILT/kilt_knowledgesource.json \
        -O ${KILT_FILE}
    echo "[OK] 下载完成"
fi

echo "=========================================="
echo "Step 3: 安装 mongoimport 工具"
echo "=========================================="
if which mongoimport &>/dev/null; then
    echo "[SKIP] mongoimport 已安装"
else
    # 用 docker 内的 mongoimport（不需要本机安装）
    echo "[INFO] 将使用 docker exec 调用容器内的 mongoimport"
fi

echo "=========================================="
echo "Step 4: 导入 KILT 数据到 MongoDB"
echo "=========================================="
# 检查是否已经导入过（通过文档数量判断）
DOC_COUNT=$(docker exec ${MONGO_CONTAINER} mongosh --quiet --eval \
    'db.getSiblingDB("kilt").knowledgesource.estimatedDocumentCount()' 2>/dev/null || echo "0")

if [ "${DOC_COUNT}" -gt "1000" ] 2>/dev/null; then
    echo "[SKIP] MongoDB 中已有 ${DOC_COUNT} 条文档，跳过导入"
else
    echo "[INFO] 开始导入（预计 10-20 分钟）..."
    # 将文件挂载进容器导入
    docker run --rm \
        --network host \
        -v ${KILT_FILE}:/data/kilt_knowledgesource.json:ro \
        mongo:6 \
        mongoimport \
            --uri "${MONGO_URI}" \
            --db kilt \
            --collection knowledgesource \
            --file /data/kilt_knowledgesource.json
    echo "[OK] 数据导入完成"
fi

echo "=========================================="
echo "Step 5: 建索引"
echo "=========================================="
INDEX_COUNT=$(docker exec ${MONGO_CONTAINER} mongosh --quiet --eval \
    'db.getSiblingDB("kilt").knowledgesource.getIndexes().length' 2>/dev/null || echo "0")

if [ "${INDEX_COUNT}" -gt "2" ] 2>/dev/null; then
    echo "[SKIP] 索引已存在 (${INDEX_COUNT} 个)"
else
    echo "[INFO] 创建全文索引..."
    docker exec ${MONGO_CONTAINER} mongosh --eval \
        'db.getSiblingDB("kilt").knowledgesource.createIndex(
           { wikipedia_title: "text", text: "text" },
           { background: true }
         )'
    docker exec ${MONGO_CONTAINER} mongosh --eval \
        'db.getSiblingDB("kilt").knowledgesource.createIndex({ wikipedia_id: 1 })'
    docker exec ${MONGO_CONTAINER} mongosh --eval \
        'db.getSiblingDB("kilt").knowledgesource.createIndex({ wikipedia_title: 1 })'
    echo "[OK] 索引创建完成"
fi

echo "=========================================="
echo "Step 6: 测试 KILT 连接"
echo "=========================================="
cd ${BASE}
python3 -c "
import os
os.environ['MONGO_URI'] = '${MONGO_URI}'
from kilt_query import KiltClient
c = KiltClient(mongo_uri='${MONGO_URI}')
res = c.kilt_search('Mandelbrot set', size=2)
hits = res.get('hits', {}).get('hits', [])
if hits:
    print('[OK] KILT 连接成功，示例结果:', hits[0]['_source'].get('wikipedia_title'))
else:
    print('[WARN] 查询无结果，请检查数据是否导入')
"

echo "=========================================="
echo "Step 7: 启动生成"
echo "=========================================="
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
    --mongo-uri ${MONGO_URI}

echo "=========================================="
echo "全部完成！输出目录: ${BASE}/output/"
echo "=========================================="
