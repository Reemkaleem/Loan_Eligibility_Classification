from dotenv import load_dotenv
import pathlib
import os
ROOT = pathlib.Path(__file__).resolve().parents[2]
load_dotenv(dotenv_path=ROOT / ".env")
