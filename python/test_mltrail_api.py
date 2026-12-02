"""Predict a JSON file of molecules through the ML_Hub_API and write the answers as JSON.

Input: a JSON array of objects, each with a string `mol_id` and `mol_smi` — the API's own request
shape. Output: the same array, in the same order, each object plus `ppty_predicted` (raw units, or
the probability of the positive class) and `ppty_confidence`. A molecule that the model cannot
score gets null on both keys.

    python python/test_mltrail_api.py -i mols.json -o preds.json --key px_whispers
    curl -s http://127.0.0.1:8060/models       # the keys that the API serves

The API runs as the systemd service `ml-hub-api`. This script only calls it.
"""
import argparse
import json
import sys
import time
import urllib.error
import urllib.request

API_URL   = "http://127.0.0.1:8060"
MAX_BATCH = 1000      # molecules per request; the API answers 413 above this
TIMEOUT   = 300       # seconds per request


def post(url, body, timeout=TIMEOUT):
    """POST `body` as JSON to `url` and return the parsed answer; stop with the reason on a failure."""
    req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        raise SystemExit(f"HTTP {e.code} from {url}: {e.read().decode()[:300]}")
    except urllib.error.URLError as e:
        raise SystemExit(f"no answer from {url} ({e.reason}); check `systemctl status ml-hub-api`")


def predict(mols, key, url=API_URL, timeout=TIMEOUT):
    """Predict every molecule with the model `key`, in batches of MAX_BATCH; keeps the input order."""
    out = []
    for i in range(0, len(mols), MAX_BATCH):
        out += post(f"{url}/models/{key}/predict", mols[i:i + MAX_BATCH], timeout)
    return out


def main():
    p = argparse.ArgumentParser(description="Predict a JSON file of molecules through the ML_Hub_API.")
    p.add_argument("-i", "--input", required=True, help="JSON array of {mol_id, mol_smi} objects")
    p.add_argument("-o", "--output", help="JSON file to write (default: stdout)")
    p.add_argument("--key", default="px_whispers", help="the model key to predict with (default: px_whispers)")
    p.add_argument("--url", default=API_URL, help=f"API base URL (default: {API_URL})")
    p.add_argument("--timeout", type=int, default=TIMEOUT, help=f"seconds per request (default: {TIMEOUT})")
    args = p.parse_args()

    # read the molecules and predict them
    with open(args.input) as f:
        mols = json.load(f)
    if not isinstance(mols, list):
        raise SystemExit(f"{args.input}: the file must hold a JSON array of {{mol_id, mol_smi}} objects")
    start = time.time()
    preds = predict(mols, args.key, args.url, args.timeout)

    # write the answers, and a count line that carries no structure
    text = json.dumps(preds, indent=2)
    if args.output:
        with open(args.output, "w") as f:
            f.write(text + "\n")
    else:
        print(text)
    nulls = sum(o["ppty_predicted"] is None for o in preds)
    print(f"{args.key}: {len(preds)} molecules, {nulls} null, {time.time() - start:.1f}s", file=sys.stderr)


if __name__ == "__main__":
    main()
