"""
LLM Client with retry mechanism and parallel execution support.
Supports both sync and async modes.
"""

from dataclasses import dataclass
from typing import Optional, List, Dict, Any, Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
import time
import asyncio
import openai
from tenacity import (
    retry,
    stop_after_attempt,
    wait_exponential,
    retry_if_exception_type
)
from tenacity import AsyncRetrying


@dataclass
class LLMConfig:
    """LLM configuration."""
    name: str
    api_base: str
    api_key: str
    temperature: float = 0.0
    max_tokens: int = 1024
    timeout: int = 60


class LLMClient:
    """LLM client with retry and parallel execution capabilities."""

    def __init__(self, config: LLMConfig, retry_config: Optional[Dict] = None):
        """
        Initialize LLM client.

        Args:
            config: LLM configuration
            retry_config: Retry configuration (max_retries, retry_delay, etc.)
        """
        self.config = config
        self.retry_config = retry_config or {
            'max_retries': 3,
            'retry_delay': 1.0,
            'exponential_backoff': True
        }

        # Sync client
        self.client = openai.OpenAI(
            api_key=config.api_key,
            base_url=config.api_base,
            timeout=config.timeout
        )

        # Async client
        self.async_client = openai.AsyncOpenAI(
            api_key=config.api_key,
            base_url=config.api_base,
            timeout=config.timeout
        )

    def call(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None
    ) -> str:
        """
        Single LLM call with automatic retry on failures.

        Args:
            system_prompt: System prompt
            user_prompt: User prompt
            temperature: Optional temperature override
            max_tokens: Optional max tokens override

        Returns:
            LLM response text
        """
        @retry(
            stop=stop_after_attempt(self.retry_config.get('max_retries', 3)),
            wait=wait_exponential(
                multiplier=self.retry_config.get('retry_delay', 1.0),
                min=1,
                max=10
            ) if self.retry_config.get('exponential_backoff', True) else None,
            retry=retry_if_exception_type((
                openai.RateLimitError,
                openai.APIConnectionError,
                openai.APITimeoutError
            ))
        )
        def _make_request():
            response = self.client.chat.completions.create(
                model=self.config.name,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=temperature if temperature is not None else self.config.temperature,
                max_tokens=max_tokens if max_tokens is not None else self.config.max_tokens
            )
            return response.choices[0].message.content

        return _make_request()

    async def async_call(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        retry_count: int = 0
    ) -> str:
        """
        Async LLM call with automatic retry on failures.

        Args:
            system_prompt: System prompt
            user_prompt: User prompt
            temperature: Optional temperature override
            max_tokens: Optional max tokens override
            retry_count: Current retry count (for tracking)

        Returns:
            LLM response text
        """
        max_retries = self.retry_config.get('max_retries', 3)
        retry_delay = self.retry_config.get('retry_delay', 1.0)

        try:
            response = await self.async_client.chat.completions.create(
                model=self.config.name,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=temperature if temperature is not None else self.config.temperature,
                max_tokens=max_tokens if max_tokens is not None else self.config.max_tokens
            )
            return response.choices[0].message.content

        except (openai.RateLimitError, openai.APIConnectionError, openai.APITimeoutError) as e:
            if retry_count < max_retries:
                # Exponential backoff
                wait_time = retry_delay * (2 ** retry_count) if self.retry_config.get('exponential_backoff', True) else retry_delay
                wait_time = min(wait_time, 10)  # Cap at 10 seconds
                await asyncio.sleep(wait_time)
                return await self.async_call(
                    system_prompt, user_prompt, temperature, max_tokens, retry_count + 1
                )
            else:
                raise

    def batch_call(
        self,
        requests: List[Dict[str, str]],
        max_workers: int = 5,
        progress_callback: Optional[Callable[[int, int], None]] = None
    ) -> List[Dict[str, Any]]:
        """
        Parallel batch LLM calls.

        Args:
            requests: List of request dicts with 'system_prompt' and 'user_prompt'
            max_workers: Number of parallel workers
            progress_callback: Optional callback(completed, total) for progress tracking

        Returns:
            List of result dicts with 'idx', 'success', 'response'/'error'
        """
        results = []

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            # Submit all requests
            future_to_idx = {
                executor.submit(
                    self.call,
                    req["system_prompt"],
                    req["user_prompt"],
                    req.get("temperature"),
                    req.get("max_tokens")
                ): idx
                for idx, req in enumerate(requests)
            }

            # Collect results as they complete
            for future in as_completed(future_to_idx):
                idx = future_to_idx[future]
                try:
                    response = future.result()
                    results.append({
                        "idx": idx,
                        "success": True,
                        "response": response
                    })
                except Exception as e:
                    results.append({
                        "idx": idx,
                        "success": False,
                        "error": str(e)
                    })

                # Call progress callback
                if progress_callback:
                    progress_callback(len(results), len(requests))

        # Sort by original index
        results.sort(key=lambda x: x["idx"])
        return results


if __name__ == "__main__":
    # Test LLM client (requires API key)
    import os

    api_key = os.getenv("DEEPSEEK_API_KEY")
    if not api_key:
        print("DEEPSEEK_API_KEY not set, skipping test")
    else:
        config = LLMConfig(
            name="deepseek-chat",
            api_base="https://api.deepseek.com/v1",
            api_key=api_key,
            temperature=0.0
        )

        client = LLMClient(config)

        # Test single call
        print("Testing single call...")
        response = client.call(
            system_prompt="You are a helpful assistant.",
            user_prompt="Say hello in one word."
        )
        print(f"Response: {response}")

        # Test batch call
        print("\nTesting batch call...")
        requests = [
            {"system_prompt": "You are a helpful assistant.", "user_prompt": f"Count to {i}"}
            for i in range(1, 4)
        ]
        results = client.batch_call(requests, max_workers=2)
        for result in results:
            if result['success']:
                print(f"Request {result['idx']}: {result['response'][:50]}...")
            else:
                print(f"Request {result['idx']} failed: {result['error']}")
