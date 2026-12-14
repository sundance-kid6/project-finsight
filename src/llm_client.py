"""
LLM API Client Utility for Project FinSight.
Author: Antigravity Pair Programmer
Date: June 12, 2026

This module handles asynchronous request orchestration, payload serialization, 
and request streaming for the remote Ollama API. 

Features:
1. Environment-driven configuration pulling OLLAMA_BASE_URL and OLLAMA_MODEL from .env.
2. Strict connection parameter validation raising a human-readable ConnectionValidationError.
3. Asynchronous text generation, chat, and embeddings generation using httpx.AsyncClient.
4. Real-time token streaming using async generators.
"""

import os
import json
import logging
from typing import Any, AsyncGenerator, Dict, List, Optional, Union
import httpx

# Set up logging
logger = logging.getLogger("finsight.llm_client")
if not logger.handlers:
    handler = logging.StreamHandler()
    formatter = logging.Formatter(
        "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
    )
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)

# Load environment variables
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


class ConnectionValidationError(ValueError):
    """Exception raised when required environment keys or configurations are missing."""
    pass


class LLMClient:
    """
    A decoupled client to orchestrate remote LLM requests to the Ollama server.
    Implements asynchronous communication and token streaming.
    """

    def __init__(
        self,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
        api_key: Optional[str] = None,
    ):
        """
        Initializes the client. Performs configuration audits and sets up connection endpoints.
        
        Args:
            base_url: The URL to the Ollama endpoint (e.g. http://localhost:11434)
            model: The target LLM model name (e.g. gemma3:latest)
            api_key: The remote authorization bearer token
            
        Raises:
            ConnectionValidationError: If base_url or model name is missing.
        """
        self.base_url = base_url or os.getenv("OLLAMA_BASE_URL")
        self.model = model or os.getenv("OLLAMA_MODEL") or os.getenv("SMART_LLM_MODEL") or os.getenv("FAST_LLM_MODEL")
        self.api_key = api_key or os.getenv("OLLAMA_API_KEY")

        # Explicit configuration validation audit
        missing_keys = []
        if not self.base_url:
            missing_keys.append("OLLAMA_BASE_URL")
        if not self.model:
            missing_keys.append("OLLAMA_MODEL")

        if missing_keys:
            raise ConnectionValidationError(
                f"Initialization failed due to missing configuration parameters: {', '.join(missing_keys)}. "
                "Please configure these variables in your local environment or .env file before instantiating LLMClient."
            )

        logger.info(f"LLMClient initialized with endpoint: {self.base_url} and model: {self.model}")

    async def validate_connection(self) -> bool:
        """
        Pings the remote Ollama root endpoint to check server availability.
        
        Returns:
            True if connection is successful, False otherwise.
        """
        url = f"{self.base_url.rstrip('/')}/"
        headers = {}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                response = await client.get(url, headers=headers)
                if response.status_code == 200:
                    return True
                logger.warning(f"Ollama server health check returned status code: {response.status_code}")
                return False
        except Exception as e:
            logger.error(f"Failed to connect to Ollama server at {self.base_url}: {e}")
            return False

    async def generate(
        self, prompt: str, system_prompt: Optional[str] = None, **kwargs
    ) -> str:
        """
        Asynchronously sends a single generation request (completion) to the Ollama API.
        
        Args:
            prompt: User prompt text
            system_prompt: System role instructions (optional)
            **kwargs: Extra parameters passed to the model options (e.g. temperature=0.7)
        Returns:
            The complete response string
        """
        url = f"{self.base_url.rstrip('/')}/api/generate"
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False
        }
        if system_prompt:
            payload["system"] = system_prompt
        if kwargs:
            payload["options"] = kwargs

        async with httpx.AsyncClient(timeout=60.0) as client:
            response = await client.post(url, json=payload, headers=headers)
            if response.status_code != 200:
                raise RuntimeError(f"Ollama API request failed with status {response.status_code}: {response.text}")
            data = response.json()
            return data.get("response", "")

    async def generate_stream(
        self, prompt: str, system_prompt: Optional[str] = None, **kwargs
    ) -> AsyncGenerator[str, None]:
        """
        Asynchronously streams token chunks from the Ollama generation API.
        
        Args:
            prompt: User prompt text
            system_prompt: System role instructions (optional)
            **kwargs: Extra parameters passed to the model options
        Yields:
            Token text chunks
        """
        url = f"{self.base_url.rstrip('/')}/api/generate"
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": True
        }
        if system_prompt:
            payload["system"] = system_prompt
        if kwargs:
            payload["options"] = kwargs

        async with httpx.AsyncClient(timeout=60.0) as client:
            async with client.stream("POST", url, json=payload, headers=headers) as response:
                if response.status_code != 200:
                    error_text = await response.aread()
                    raise RuntimeError(
                        f"Ollama API streaming failed with status {response.status_code}: {error_text.decode('utf-8', errors='ignore')}"
                    )

                async for line in response.aiter_lines():
                    if not line:
                        continue
                    try:
                        data = json.loads(line)
                        chunk = data.get("response", "")
                        if chunk:
                            yield chunk
                        if data.get("done", False):
                           break
                    except json.JSONDecodeError as e:
                        logger.warning(f"Failed to parse JSON stream chunk: {line}. Error: {e}")

    async def chat(self, messages: List[Dict[str, str]], **kwargs) -> str:
        """
        Asynchronously sends a chat dialogue request to the Ollama API.
        
        Args:
            messages: List of dialog messages, e.g. [{'role': 'user', 'content': 'Hello'}]
            **kwargs: Extra parameters passed to the model options
        Returns:
            The final assistant reply text
        """
        url = f"{self.base_url.rstrip('/')}/api/chat"
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False
        }
        if kwargs:
            payload["options"] = kwargs

        async with httpx.AsyncClient(timeout=60.0) as client:
            response = await client.post(url, json=payload, headers=headers)
            if response.status_code != 200:
                raise RuntimeError(f"Ollama API request failed with status {response.status_code}: {response.text}")
            data = response.json()
            return data.get("message", {}).get("content", "")

    async def chat_stream(
        self, messages: List[Dict[str, str]], **kwargs
    ) -> AsyncGenerator[str, None]:
        """
        Asynchronously streams token chunks from the Ollama chat API.
        
        Args:
            messages: List of dialog messages
            **kwargs: Extra parameters passed to the model options
        Yields:
            Token text chunks
        """
        url = f"{self.base_url.rstrip('/')}/api/chat"
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        payload = {
            "model": self.model,
            "messages": messages,
            "stream": True
        }
        if kwargs:
            payload["options"] = kwargs

        async with httpx.AsyncClient(timeout=60.0) as client:
            async with client.stream("POST", url, json=payload, headers=headers) as response:
                if response.status_code != 200:
                    error_text = await response.aread()
                    raise RuntimeError(
                        f"Ollama API streaming failed with status {response.status_code}: {error_text.decode('utf-8', errors='ignore')}"
                    )

                async for line in response.aiter_lines():
                    if not line:
                        continue
                    try:
                        data = json.loads(line)
                        chunk = data.get("message", {}).get("content", "")
                        if chunk:
                            yield chunk
                        if data.get("done", False):
                            break
                    except json.JSONDecodeError as e:
                        logger.warning(f"Failed to parse JSON stream chunk: {line}. Error: {e}")

    async def embed(
        self, input_data: Union[str, List[str]]
    ) -> Union[List[float], List[List[float]]]:
        """
        Asynchronously generates vector embeddings using the Ollama Embed API.
        Supports both single text items and list-based inputs.
        
        Args:
            input_data: A string or list of strings to embed
        Returns:
            A list of floats (for a single string) or a list of list of floats
        """
        url = f"{self.base_url.rstrip('/')}/api/embed"
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        payload = {
            "model": self.model,
            "input": input_data
        }

        async with httpx.AsyncClient(timeout=60.0) as client:
            response = await client.post(url, json=payload, headers=headers)

            # Fallback for older legacy Ollama versions that lack /api/embed
            if response.status_code == 404:
                legacy_url = f"{self.base_url.rstrip('/')}/api/embeddings"
                if isinstance(input_data, str):
                    legacy_payload = {"model": self.model, "prompt": input_data}
                    res = await client.post(legacy_url, json=legacy_payload, headers=headers)
                    if res.status_code != 200:
                        raise RuntimeError(f"Ollama legacy embeddings API failed: {res.text}")
                    return res.json().get("embedding", [])
                else:
                    import asyncio
                    tasks = []
                    for txt in input_data:
                        legacy_payload = {"model": self.model, "prompt": txt}
                        tasks.append(client.post(legacy_url, json=legacy_payload, headers=headers))
                    responses = await asyncio.gather(*tasks)
                    results = []
                    for res in responses:
                        if res.status_code != 200:
                            raise RuntimeError(f"Ollama legacy embeddings API failed: {res.text}")
                        results.append(res.json().get("embedding", []))
                    return results

            if response.status_code != 200:
                raise RuntimeError(f"Ollama embeddings API failed with status {response.status_code}: {response.text}")

            data = response.json()
            embeddings = data.get("embeddings", [])

            # Unpack singleton lists for convenience if a single string was supplied
            if isinstance(input_data, str) and len(embeddings) == 1:
                return embeddings[0]

            return embeddings
