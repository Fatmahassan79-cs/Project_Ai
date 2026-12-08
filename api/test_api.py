"""Small client to test the running API.
Usage (the server must be running):
    python api/test_api.py path/to/image.jpg [model_name]
"""
import sys
import requests

URL = "http://127.0.0.1:8000"

print("Health:", requests.get(f"{URL}/health").json())
print("Models:", requests.get(f"{URL}/models").json())

if len(sys.argv) > 1:
    params = {"model_name": sys.argv[2]} if len(sys.argv) > 2 else {}
    with open(sys.argv[1], "rb") as f:
        r = requests.post(f"{URL}/predict", files={"file": f}, params=params)
    print("Status:", r.status_code)
    print(r.json())
