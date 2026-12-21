import argparse
import json
from pathlib import Path
from services.analytics_service.phishing_detector import inspect_message


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Offline EML review")
    parser.add_argument("messages", type=Path, nargs="+")
    args = parser.parse_args()
    for index, path in enumerate(args.messages, 1):
        with path.open('rb') as handle:
            report = inspect_message(handle.read(5_000_001))
        print(json.dumps({"message": index, **report}))
