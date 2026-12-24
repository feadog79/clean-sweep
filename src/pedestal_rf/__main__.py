"""Application entry point (`uv run pedestal-rf` for GUI, or `pedestal-rf record ...`)."""

from __future__ import annotations

import logging
import sys


def main(argv: list[str] | None = None) -> int:
    from pedestal_rf import __version__
    from pedestal_rf.platform_utils import (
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
        from pedestal_rf.cli import main as cli_main

        return cli_main(args)

    get_app_data_dir(migrate_legacy=True)
    configure_app_logging(app_version=__version__)

    from PySide6.QtWidgets import QApplication
    from pedestal_rf.gui.brand import get_app_icon
    from pedestal_rf.gui.main_window import MainWindow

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
