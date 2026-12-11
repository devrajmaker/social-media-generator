import time
from functools import wraps
from typing import Callable, TypeVar, Any


T = TypeVar("T")


def aws_retry(
    max_attempts: int = 3,
    base_delay: float = 1.0
):
    """
    Simple retry decorator for temporary AWS failures.
    """
    def decorator(func: Callable[..., T]) -> Callable[..., T]:
        @wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> T:
            last_error = None

            for attempt in range(1, max_attempts + 1):
                try:
                    return func(*args, **kwargs)

                except Exception as exc:
                    last_error = exc

                    if attempt == max_attempts:
                        break

                    sleep_time = base_delay * attempt
                    print(
                        f"Retrying {func.__name__}. "
                        f"Attempt {attempt}/{max_attempts}. "
                        f"Reason: {exc}"
                    )
                    time.sleep(sleep_time)

            raise last_error

        return wrapper

    return decorator