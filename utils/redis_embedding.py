import hashlib
import redis
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.core.settings import Settings

import pickle
from typing import List
import os 
from dotenv import load_dotenv
import tiktoken
from typing import Tuple



r = redis.Redis(host='localhost', port=6379, decode_responses=False)  # update host if running in Space
load_dotenv()
# Load environment variables
# Global embedding model version
openai_emb_model = os.getenv('EMBEDDING_MODEL')
openai_emb_provider = os.getenv('EMBEDDING_PROVIDER')
openai_emb_version = os.getenv('EMBEDDING_VERSION')
emb_openai_key = os.getenv('OPENAI_API_KEY')
hf_emb_provider = os.getenv('EMBEDDING_PROVIDER_HF', 'huggingface')  # default to Hugging Face if not set
hf_emb_model = os.getenv('EMBEDDING_MODEL_HF')
hf_emb_version = os.getenv('EMBEDDING_MODEL_HF_VERSION')



def get_token_count(text: str) -> int:
    """Returns the number of tokens in a given text."""
    encoder = tiktoken.encoding_for_model("cl100k_base")
    return len(encoder.encode(text))

def hash_text(text: str) -> str:
    return hashlib.sha256(text.encode('utf-8')).hexdigest()

def make_cache_key(embedding_model: Tuple, text: str) -> str:
    """
    Includes the model version in the cache key.
    """
    hash_val = hash_text(text)
    return f"embedding:{embedding_model[0]}:{embedding_model[1]}:{embedding_model[2]}:{hash_val}"

def get_cached_embedding(embedding_model: Tuple, text: str) -> List[float] | None:
    """
    Checks if the embedding for the given text is cached in Redis.
    Returns the embedding if found, otherwise None.
    """
    cached_key = make_cache_key(embedding_model, text)
    cached_embedding = r.get(cached_key) if cached_key else None
    return pickle.loads(cached_embedding) if cached_embedding else None

def select_embedding_model(token_count: int) -> OpenAIEmbedding | HuggingFaceEmbedding:
    """
    Selects the appropriate embedding model based on the environment variables.
    """
    if token_count > int(os.getenv('TOKEN_COUNT_THRESHOLD')):
        emb_provider = hf_emb_provider
        emb_model = hf_emb_model
        emb_version = hf_emb_version
        emb_call = HuggingFaceEmbedding(model=emb_model)
    else:
        emb_provider = openai_emb_provider
        emb_model = openai_emb_model
        emb_version = openai_emb_version
        emb_call = OpenAIEmbedding(api_key=emb_openai_key, model=emb_model)
        
    Settings.embed_model = emb_call
    
    return (emb_provider, emb_model, emb_version, emb_call)


def embed_texts_with_cache(texts: list[str]) -> list[float]:
    """
    Batch embeds texts, caching results in Redis with model-versioned keys.
    """
    return_embeddings = []
    uncached_texts = []
    
    total_texts = "/n".join(texts)
    token_count = get_token_count(total_texts)
    selected_model = select_embedding_model(token_count)


    for text in texts:
        embedding = get_cached_embedding(selected_model,text)
        if embedding:
            return_embeddings.append(pickle.loads(embedding))
        else:
            uncached_texts.append(text)
            #uncached_hashes.append(key)

    if uncached_texts:
        # Embed only uncached texts
        uncached_keys = [make_cache_key(selected_model, text) for text in uncached_texts]
        
        new_embeddings = selected_model[3].get_text_embeddings(uncached_texts, decode_responses=False)
        
        for key_to_cache, new_embedding in zip(uncached_keys, new_embeddings):
            r.set(key_to_cache, pickle.dumps(new_embedding))  # optionally set an expiration with `ex=86400`

        return_embeddings.extend(new_embeddings)

    return return_embeddings
