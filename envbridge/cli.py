import argparse
import json
import sys
from . import TARGETS, convert


def main():
    parser=argparse.ArgumentParser(description="Convert a Python notebook for another runtime.")
    parser.add_argument("notebook")
    parser.add_argument("--to",choices=TARGETS,required=True)
    parser.add_argument("--output")
    parser.add_argument("--data-root")
    parser.add_argument("--work-root")
    parser.add_argument("--gpu",choices=["keep","auto"],default="keep")
    parser.add_argument("--json",action="store_true")
    args=parser.parse_args()
    try:
        report=convert(args.notebook,args.to,output=args.output,data_root=args.data_root,work_root=args.work_root,gpu=args.gpu)
    except (ValueError,OSError,KeyError,TypeError) as e:
        parser.exit(1,f"EnvBridge: {e}\n")
    if args.json: print(json.dumps(report,indent=2))
    else:
        print("Saved",report["output"])
        for row in report["cells"]:
            for note in row["notes"]: print(f"Cell {row['cell']}  {note}")
    return 0
