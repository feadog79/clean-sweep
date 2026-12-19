"""Application entry point (`uv run clean-sweep` for GUI, or `clean-sweep record ...`)."""

from __future__ import annotations

import logging
import sys


def main(argv: list[str] | None = None) -> int:
    from clean_sweep import __version__
    from clean_sweep.platform_utils import (
        APP_NAME,
        apply_dark_appearance,
        configure_app_logging,
        get_app_data_dir,
        install_exception_hook,
    )

    args = list(sys.argv[1:] if argv is None else argv)
    if args:
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        )
        from clean_sweep.cli import main as cli_main

        return cli_main(args)

    get_app_data_dir(migrate_legacy=True)
    configure_app_logging(app_version=__version__)

    from PySide6.QtWidgets import QApplication
    from clean_sweep.gui.brand import get_app_icon
    from clean_sweep.gui.main_window import MainWindow

    app = QApplication(sys.argv)
    app.setApplicationName(APP_NAME)
    app.setApplicationVersion(__version__)
    app.setWindowIcon(get_app_icon())
    apply_dark_appearance(app)
    window = MainWindow()
    install_exception_hook(parent_getter=lambda: window)
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
