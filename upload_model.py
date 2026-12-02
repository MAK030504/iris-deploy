"""Upload the local Iris model artifact to a private S3 bucket."""
import sys

import boto3
from botocore.exceptions import ClientError

# Replace with your confirmed globally unique bucket name before running.
BUCKET_NAME = "ml-iris-model-mak030504"
MODEL_FILE = "iris_model.pkl"
OBJECT_KEY = "iris_model.pkl"


def main() -> int:
    try:
        with open(MODEL_FILE, "rb") as fh:
            data = fh.read()
    except FileNotFoundError:
        print(
            f"Error: {MODEL_FILE} not found. Run train_model.py in this venv first.",
            file=sys.stderr,
        )
        return 1

    if BUCKET_NAME == "REPLACE_WITH_YOUR_BUCKET_NAME":
        print(
            "Error: set BUCKET_NAME in upload_model.py to your confirmed bucket name.",
            file=sys.stderr,
        )
        return 1

    client = boto3.client("s3")
    try:
        client.put_object(Bucket=BUCKET_NAME, Key=OBJECT_KEY, Body=data)
    except ClientError as exc:
        print(f"Error uploading to s3://{BUCKET_NAME}/{OBJECT_KEY}: {exc}", file=sys.stderr)
        return 1

    print(f"Uploaded {MODEL_FILE} to s3://{BUCKET_NAME}/{OBJECT_KEY}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())