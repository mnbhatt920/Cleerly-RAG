import redis
import hashlib
import json

def get_redis_client() -> redis.Redis:
    return redis.Redis(host="localhost", port=6379, decode_responses=True)

def test_redis_connection():
    client = get_redis_client()
    try:
        return client.ping()
    except redis.ConnectionError as e:
        print("Redis connection error:", e)
        return False

def hash_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()

def cache_set_embedding(text: str, embedding: list[float]) -> None:
    client = get_redis_client()
    key = f"embedding:{hash_text(text)}"
    client.set(key, json.dumps(embedding))

def cache_get_embedding(text: str) -> list[float] | None:
    client = get_redis_client()
    key = f"embedding:{hash_text(text)}"
    value = client.get(key)
    return json.loads(value) if value else None
