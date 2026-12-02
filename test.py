import requests

BASE_URL = "https://api.erasmusgeneration.org/api/v1"  # production

headers = {
    "X-API-Key": "812a43cbfaa00ec7a461f9bc065768e3",
}

# List events (the docs describe this as "all events given a date")
response = requests.get(
    f"{BASE_URL}/platforms",
    headers=headers,
    timeout=10,
)

response.raise_for_status()

payload = response.json()
print(payload)
if payload.get("success"):
    for event in payload["data"]:
        print(event["name"], event["slug"], event["url"])

