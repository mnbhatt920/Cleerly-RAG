import redis 

"""
client = redis.Redis(host='localhost', port=6379, db=0)
client.set('test_key', 'test_value')
print(client.get('test_key').decode('utf-8'))  # Should print 'test_value'
"""
from utils.redis_client import test_redis_connection

if test_redis_connection():
    print("✅ Redis connection successful")
else:
    print("❌ Redis connection failed")
    

