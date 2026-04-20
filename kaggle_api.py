#!/usr/bin/env python3
"""Kaggle API wrapper using Bearer token authentication."""

import requests
import json
import os

KAGGLE_TOKEN = os.environ.get("KAGGLE_API_TOKEN", "KGAT_811c3f08ffb7d4fdc1e238d6b0745898")
BASE_URL = "https://www.kaggle.com/api/v1"

def get_headers():
    return {"Authorization": f"Bearer {KAGGLE_TOKEN}"}

def list_competitions(sort_by="latestDeadline"):
    """List available competitions."""
    url = f"{BASE_URL}/competitions/list"
    params = {"sortBy": sort_by}
    response = requests.get(url, headers=get_headers(), params=params)
    response.raise_for_status()
    return response.json()

def download_competition_files(competition, path="."):
    """Download competition files."""
    url = f"{BASE_URL}/competitions/data/download/{competition}"
    response = requests.get(url, headers=get_headers(), stream=True)
    response.raise_for_status()

    filename = f"{path}/{competition}.zip"
    with open(filename, 'wb') as f:
        for chunk in response.iter_content(chunk_size=8192):
            f.write(chunk)
    return filename

def submit(competition, file_path, message=""):
    """Submit to a competition."""
    url = f"{BASE_URL}/competitions/submissions/url/{competition}"

    # Get submission URL
    response = requests.post(url, headers=get_headers(), json={"fileName": os.path.basename(file_path)})
    response.raise_for_status()
    submission_url = response.json().get("createUrl")

    # Upload file
    with open(file_path, 'rb') as f:
        upload_response = requests.put(submission_url, data=f)
        upload_response.raise_for_status()

    # Complete submission
    complete_url = f"{BASE_URL}/competitions/submissions/submit/{competition}"
    complete_response = requests.post(complete_url, headers=get_headers(), json={
        "blobFileTokens": response.json().get("token"),
        "submissionDescription": message
    })
    complete_response.raise_for_status()
    return complete_response.json()

if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: kaggle_api.py [list|download|submit] [args...]")
        sys.exit(1)

    cmd = sys.argv[1]

    if cmd == "list":
        comps = list_competitions()
        for c in comps[:15]:
            print(f"{c['ref'].split('/')[-1]}: {c.get('reward', 'N/A')}")

    elif cmd == "download":
        if len(sys.argv) < 3:
            print("Usage: kaggle_api.py download <competition>")
            sys.exit(1)
        competition = sys.argv[2]
        path = sys.argv[3] if len(sys.argv) > 3 else "."
        filename = download_competition_files(competition, path)
        print(f"Downloaded to {filename}")

    elif cmd == "submit":
        if len(sys.argv) < 4:
            print("Usage: kaggle_api.py submit <competition> <file> [message]")
            sys.exit(1)
        competition = sys.argv[2]
        file_path = sys.argv[3]
        message = sys.argv[4] if len(sys.argv) > 4 else "Submission"
        result = submit(competition, file_path, message)
        print(result)
