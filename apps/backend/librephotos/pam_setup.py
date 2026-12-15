from __future__ import annotations

import logging
import sys

from api.accounts.pam_config import prepare_pam_config

logger = logging.getLogger(__name__)


def main() -> int:
    try:
        prepare_pam_config()
    except OSError, ValueError:
        logger.exception("Could not prepare the container PAM configuration")
        return 1
    logger.info("Container PAM configuration is ready")
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    sys.exit(main())
