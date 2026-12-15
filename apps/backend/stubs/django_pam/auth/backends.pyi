from django.contrib.auth.backends import ModelBackend
from pam import pam

class PAMBackend(ModelBackend):
    _pam: pam
