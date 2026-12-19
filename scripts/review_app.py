#!/usr/bin/env python3
"""Start the local extraction/reference review interface. Never trains a model."""
import argparse
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from docforge.review_app import build_app

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',help='Optional extraction-only invoice adapter directory')
    parser.add_argument('--port',type=int,default=7860)
    args = parser.parse_args()
    build_app(args.checkpoint).queue().launch(server_name='127.0.0.1',server_port=args.port,share=False,inbrowser=False)
