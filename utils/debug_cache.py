# utils/debug_cache.py
from utils.redis_client import get_redis_client

client = get_redis_client()
keys = client.keys("embedding:*")
print(f"🔍 Cached embeddings: {len(keys)}")
