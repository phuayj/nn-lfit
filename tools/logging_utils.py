import logging


def configure_logging(verbose: int) -> logging.Logger:
    """
    Configure application-wide logging based on verbosity.

    :param verbose: verbosity flag from CLI arguments
    :return: configured root logger
    """
    if verbose <= 0:
        level = logging.WARNING
    elif verbose == 1:
        level = logging.INFO
    else:
        level = logging.DEBUG

    logger = logging.getLogger()
    if logger.handlers:
        logger.setLevel(level)
    else:
        logging.basicConfig(
            level=level,
            format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        )
    return logger
