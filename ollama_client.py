"""
Thin wrapper around Ollama's HTTP API.

Every function raises OllamaError with a human-readable message instead of
letting raw connection/timeout exceptions bubble up to the UI, per the
assignment's error-handling requirement (never show a generic spinner forever).
"""
import time
import requests

import config


class OllamaError(Exception):
    """Raised for any Ollama connectivity / model problem, with a clear fix."""
    pass


def check_ollama_reachable():
    """Step 1 of the startup check: is the Ollama server even running?"""
    try:
        resp = requests.get(f"{config.OLLAMA_BASE_URL}/api/tags", timeout=5)
        resp.raise_for_status()
        return True
    except requests.exceptions.ConnectionError:
        raise OllamaError(
            f"Cannot connect to Ollama at {config.OLLAMA_BASE_URL}.\n\n"
            f"Fix: open a terminal and run:\n"
            f"    ollama serve\n"
            f"then retry."
        )
    except requests.exceptions.Timeout:
        raise OllamaError(
            f"Ollama at {config.OLLAMA_BASE_URL} did not respond within 5 seconds. "
            f"It may be starting up -- wait a few seconds and retry."
        )
    except Exception as e:
        raise OllamaError(f"Unexpected error reaching Ollama: {e}")


def _list_installed_models() -> list[str]:
    try:
        resp = requests.get(f"{config.OLLAMA_BASE_URL}/api/tags", timeout=5)
        resp.raise_for_status()
        return [m["name"] for m in resp.json().get("models", [])]
    except requests.exceptions.ConnectionError:
        raise OllamaError(
            f"Cannot connect to Ollama at {config.OLLAMA_BASE_URL}.\n\n"
            f"Fix: open a terminal and run:\n"
            f"    ollama serve\n"
            f"then retry."
        )
    except requests.exceptions.Timeout:
        raise OllamaError(
            f"Ollama at {config.OLLAMA_BASE_URL} did not respond within 5 seconds. "
            f"It may be starting up -- wait a few seconds and retry."
        )
    except Exception as e:
        raise OllamaError(f"Unexpected error reaching Ollama: {e}")


def resolve_model_name(model_name: str) -> str:
    """
    Map a config model name to the exact Ollama tag installed locally.
    e.g. 'embeddinggemma' -> 'embeddinggemma:300m-qat-q4_0'
    """
    tags = _list_installed_models()
    if model_name in tags:
        return model_name
    target_base = model_name.split(":")[0]
    matches = [t for t in tags if t.split(":")[0] == target_base]
    if not matches:
        raise OllamaError(
            f"Model '{model_name}' is not installed in Ollama.\n\n"
            f"Fix: run:\n"
            f"    ollama pull {model_name}\n\n"
            f"Currently installed models: {tags if tags else '(none)'}"
        )
    for tag in matches:
        if tag.endswith(":latest"):
            return tag
    return matches[0]


def check_model_exists(model_name: str):
    """Step 2: is the specific model pulled locally?"""
    try:
        resolve_model_name(model_name)
        return True
    except OllamaError:
        raise
    except Exception as e:
        raise OllamaError(f"Could not check installed models: {e}")


def test_embedding(model_name: str = None):
    """Step 3: can we actually generate a test embedding?"""
    model_name = model_name or config.EMBEDDING_MODEL
    resolved = resolve_model_name(model_name)
    try:
        resp = requests.post(
            f"{config.OLLAMA_BASE_URL}/api/embed",
            json={"model": resolved, "input": "connection test"},
            timeout=30,
        )
        resp.raise_for_status()
        embeddings = resp.json().get("embeddings") or []
        if not embeddings or not embeddings[0]:
            raise OllamaError(
                f"Ollama returned an empty embedding for model '{model_name}'. "
                f"The model may not support the embed endpoint."
            )
        return len(embeddings[0])
    except OllamaError:
        raise
    except requests.exceptions.Timeout:
        raise OllamaError(
            f"Embedding request to '{model_name}' timed out after 30s. "
            f"Check that the model is fully downloaded (ollama list)."
        )
    except Exception as e:
        raise OllamaError(f"Embedding test failed for model '{model_name}': {e}")


def get_embeddings(texts: list[str], model_name: str = None, batch_size: int = 16) -> list[list[float]]:
    """
    Generate embeddings for a list of texts. Sends batches to Ollama's /api/embed
    endpoint, which accepts multiple inputs per request. Ollama keeps the model
    resident in memory between calls, so it is not reloaded per request.
    """
    model_name = model_name or config.EMBEDDING_MODEL
    resolved = resolve_model_name(model_name)
    vectors = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        try:
            resp = requests.post(
                f"{config.OLLAMA_BASE_URL}/api/embed",
                json={"model": resolved, "input": batch, "keep_alive": config.LLM_KEEP_ALIVE},
                timeout=60,
            )
            resp.raise_for_status()
            batch_vectors = resp.json().get("embeddings")
            if not batch_vectors or len(batch_vectors) != len(batch):
                raise OllamaError(
                    f"Ollama returned {len(batch_vectors or [])} embeddings for "
                    f"{len(batch)} inputs."
                )
            vectors.extend(batch_vectors)
        except requests.exceptions.Timeout:
            raise OllamaError(
                f"Embedding request timed out after 60s while embedding a chunk. "
                f"Your laptop may be under heavy load -- close other apps and retry."
            )
        except OllamaError:
            raise
        except Exception as e:
            raise OllamaError(f"Embedding failed: {e}")
    return vectors


def _llm_is_loaded() -> bool:
    model_name = resolve_model_name(config.LLM_MODEL)
    try:
        resp = requests.get(f"{config.OLLAMA_BASE_URL}/api/ps", timeout=5)
        resp.raise_for_status()
        return any(m.get("name") == model_name for m in resp.json().get("models", []))
    except Exception:
        return False


def warm_up_llm(timeout: int = None):
    """Load the LLM into memory before generation (avoids cold-start timeouts)."""
    if _llm_is_loaded():
        return
    model_name = resolve_model_name(config.LLM_MODEL)
    timeout = timeout or config.LLM_TIMEOUT_SECONDS
    try:
        requests.post(
            f"{config.OLLAMA_BASE_URL}/api/generate",
            json={
                "model": model_name,
                "prompt": "",
                "stream": False,
                "keep_alive": config.LLM_KEEP_ALIVE,
                "options": {
                    "num_predict": 0,
                    "num_ctx": config.LLM_NUM_CTX,
                },
            },
            timeout=timeout,
        ).raise_for_status()
    except requests.exceptions.Timeout:
        raise OllamaError(
            f"Loading '{model_name}' into memory timed out after {timeout}s. "
            f"Close other apps and retry."
        )
    except Exception as e:
        raise OllamaError(f"Failed to load LLM '{model_name}': {e}")


def generate(prompt: str, system: str = None, temperature: float = None,
             max_tokens: int = None, timeout: int = None) -> str:
    """Call the configured LLM for generation."""
    model_name = resolve_model_name(config.LLM_MODEL)
    temperature = config.LLM_TEMPERATURE if temperature is None else temperature
    max_tokens = config.LLM_MAX_TOKENS if max_tokens is None else max_tokens
    timeout = config.LLM_TIMEOUT_SECONDS if timeout is None else timeout

    warm_up_llm(timeout=timeout)

    payload = {
        "model": model_name,
        "prompt": prompt,
        "system": system or "",
        "stream": False,
        "keep_alive": config.LLM_KEEP_ALIVE,
        "options": {
            "temperature": temperature,
            "num_predict": max_tokens,
            "num_ctx": config.LLM_NUM_CTX,
        },
    }
    start = time.time()
    try:
        resp = requests.post(
            f"{config.OLLAMA_BASE_URL}/api/generate",
            json=payload,
            timeout=timeout,
        )
        resp.raise_for_status()
        data = resp.json()
        elapsed = time.time() - start
        return data.get("response", "").strip(), elapsed
    except requests.exceptions.Timeout:
        raise OllamaError(
            f"Generation with '{model_name}' did not complete within {timeout}s. "
            f"Try a shorter question, or check Task Manager for CPU load."
        )
    except Exception as e:
        raise OllamaError(f"Generation failed: {e}")


def full_health_check():
    """Run all three startup checks in order; returns a list of (label, ok, detail)."""
    results = []
    try:
        check_ollama_reachable()
        results.append(("Ollama server reachable", True, config.OLLAMA_BASE_URL))
    except OllamaError as e:
        results.append(("Ollama server reachable", False, str(e)))
        return results  # no point checking models if server is down

    try:
        check_model_exists(config.LLM_MODEL)
        results.append((f"LLM model '{config.LLM_MODEL}' installed", True, ""))
    except OllamaError as e:
        results.append((f"LLM model '{config.LLM_MODEL}' installed", False, str(e)))

    try:
        check_model_exists(config.EMBEDDING_MODEL)
        results.append((f"Embedding model '{config.EMBEDDING_MODEL}' installed", True, ""))
    except OllamaError as e:
        results.append((f"Embedding model '{config.EMBEDDING_MODEL}' installed", False, str(e)))

    try:
        dim = test_embedding()
        results.append((f"Test embedding generated", True, f"dimension={dim}"))
    except OllamaError as e:
        results.append((f"Test embedding generated", False, str(e)))

    return results


if __name__ == "__main__":
    print("Running Ollama health check...\n")
    for label, ok, detail in full_health_check():
        status = "PASS" if ok else "FAIL"
        print(f"[{status}] {label}")
        if detail:
            print(f"       {detail}")
