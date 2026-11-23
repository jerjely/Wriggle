"""PyInstaller entry script. freeze_support() must run first so worker processes
start correctly inside the frozen app."""
import multiprocessing
import sys

if __name__ == "__main__":
    multiprocessing.freeze_support()
    from wormtrack.app import main
    sys.exit(main())
