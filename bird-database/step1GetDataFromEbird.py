import requests
import json
import os
"""
Before running you need to get an EBird key from  https://ebird.org/api/keygen (free to sign up)

run
export EBIRD_API_KEY="your_key_here"
"""

EBIRD_API_KEY = os.environ["EBIRD_API_KEY"]
BASE_URL = "https://api.ebird.org/v2"

def get_taxonomy():
    """Fetch full eBird taxonomy (~17,000 species)"""
    url = f"{BASE_URL}/ref/taxonomy/ebird"
    headers = {"X-eBirdApiToken": EBIRD_API_KEY}
    params = {"fmt": "json", "locale": "en"}
    
    response = requests.get(url, headers=headers, params=params)
    return response.json()

def get_recent_sightings(region_code="US", max_results=500):
    """Fetch recent sightings with GPS coordinates"""
    url = f"{BASE_URL}/data/obs/{region_code}/recent"
    headers = {"X-eBirdApiToken": EBIRD_API_KEY}
    params = {"maxResults": max_results, "includeProvisional": True}
    
    response = requests.get(url, headers=headers, params=params)
    return response.json()

# Download and save
print("Fetching taxonomy...")
taxonomy = get_taxonomy()

print("Fetching sightings...")
sightings = get_recent_sightings("US", 500)

with open("ebird_taxonomy.json", "w") as f:
    json.dump(taxonomy, f)

with open("ebird_sightings.json", "w") as f:
    json.dump(sightings, f)

print(f"Saved {len(taxonomy)} species and {len(sightings)} sightings")