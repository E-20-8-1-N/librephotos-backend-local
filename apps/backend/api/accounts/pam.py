from ctypes import CDLL, c_char_p, c_int, c_void_p
from pathlib import Path

from django_pam.auth.backends import PAMBackend as DjangoPAMBackend
from pam import pam

from api.accounts.pam_config import PAM_DIRECTORY


def configured_pam(directory: Path) -> pam:
    client = pam()
    configuration = str(directory.resolve(strict=True)).encode()
    start = CDLL("libpam.so.0").pam_start_confdir
    start.argtypes = [c_char_p, c_char_p, c_void_p, c_char_p, c_void_p]
    start.restype = c_int

    def start_in_directory(
        service: bytes, username: bytes, conversation: object, handle: object
    ) -> int:
        return int(start(service, username, conversation, configuration, handle))

    client.pam_start = start_in_directory
    return client


class PAMBackend(DjangoPAMBackend):
    def __init__(self) -> None:
        self._pam = configured_pam(PAM_DIRECTORY) if PAM_DIRECTORY.is_dir() else pam()
