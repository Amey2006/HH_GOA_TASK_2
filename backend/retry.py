"""
retry.py
--------
A minimal retry-with-exponential-backoff helper. Deliberately not pulling in
`tenacity` as a dependency for something this small -- one function, easy to
read, easy for judges to audit.
"""
import time
from typing import Callable, TypeVar

T = TypeVar("T")


def retry_call(
    fn: Callable[[], T],
    max_retries: int = 2,
    backoff_seconds: float = 0.4,
    retry_on: tuple = (Exception,),
    on_retry: Callable[[int, Exception], None] = None,
) -> T:
    """
    Calls fn() and retries on failure with exponential backoff.
    Raises the last exception if all attempts fail.
    """
    attempt = 0
    while True:
        try:
            return fn()
        except retry_on as e:  # noqa: BLE001 - intentionally broad, caller narrows via retry_on
            attempt += 1
            if attempt > max_retries:
                raise
            if on_retry:
                on_retry(attempt, e)
            time.sleep(backoff_seconds * (2 ** (attempt - 1)))
