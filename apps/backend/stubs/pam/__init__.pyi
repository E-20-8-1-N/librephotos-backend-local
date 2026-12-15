from collections.abc import Callable

class PamAuthenticator:
    pam_start: Callable[[bytes, bytes, object, object], int]
    code: int
    reason: str
    def authenticate(
        self,
        username: str,
        password: str,
        service: str = ...,
        *,
        resetcreds: bool = ...,
    ) -> bool: ...

pam = PamAuthenticator
