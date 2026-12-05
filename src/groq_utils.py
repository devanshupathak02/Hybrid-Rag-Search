import time
import random


def call_with_retry(fn, max_retries=3, base_delay=2):
    """Retries a Groq API call with exponential backoff + jitter on failure.
    fn: a zero-argument callable wrapping the actual client.chat.completions.create(...) call.
    """
    for attempt in range(max_retries):
        try:
            return fn()
        except Exception as e:
            is_last = attempt == max_retries - 1
            if is_last:
                raise
            delay = base_delay * (2 ** attempt) + random.uniform(0, 1)
            print(f"Groq call failed ({type(e).__name__}: {e}), retrying in {delay:.1f}s "
                  f"(attempt {attempt + 1}/{max_retries})...")
            time.sleep(delay)