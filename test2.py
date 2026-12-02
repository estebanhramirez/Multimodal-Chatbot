import requests
from datetime import datetime, timedelta, timezone



BASE_URL = "https://apis.orbi.io/v1/departments"  # production

headers = {
    "x-api-key": "2cfa3e1f-955c-4110-9cfc-ff4c8bb90218",
    "accept": "application/json"
}

start = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
from_ms = int(start.timestamp() * 1000)

# List events (the docs describe this as "all events given a date")
response = requests.get(
    f"{BASE_URL}/activities",
    headers=headers,
    params={"from": from_ms, "interval": "day"},
    timeout=10,
)

response.raise_for_status()

payload = response.json()
print(payload)
if payload.get("success"):
    for event in payload["data"]:
        print(event["name"], event["slug"], event["url"])

