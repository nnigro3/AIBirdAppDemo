import wikipedia
import requests
import json
import os
import time

EBIRD_API_KEY = os.environ["EBIRD_API_KEY"]
BASE_URL = "https://api.ebird.org/v2"

def get_taxonomy():
    url = f"{BASE_URL}/ref/taxonomy/ebird"
    headers = {"X-eBirdApiToken": EBIRD_API_KEY}
    params = {"fmt": "json", "locale": "en"}
    response = requests.get(url, headers=headers, params=params)
    return response.json()

def get_recent_sightings(region_code="US", max_results=500):
    url = f"{BASE_URL}/data/obs/{region_code}/recent"
    headers = {"X-eBirdApiToken": EBIRD_API_KEY}
    params = {"maxResults": max_results, "includeProvisional": True}
    response = requests.get(url, headers=headers, params=params)
    return response.json()

def is_true_species(common_name):
    """Filter out hybrids, subspecies, domestics, slash entries, and catch-alls."""
    skip_keywords = ["hybrid", " x ", " sp.", "Domestic", "/"]
    if any(kw.lower() in common_name.lower() for kw in skip_keywords):
        return False
    # Also skip subspecies/regional variants with parentheticals
    if "(" in common_name:
        return False
    return True

def get_appearance_description(common_name, scientific_name):
    """Try multiple search strategies to find a Wikipedia description."""
    base_name = common_name.split("(")[0].strip()
    genus = scientific_name.split()[0] if scientific_name else ""

    attempts = [
        base_name,
        base_name + " bird",
        scientific_name,
        genus + " bird",   # fallback to genus-level article
    ]

    for query in attempts:
        try:
            results = wikipedia.search(query, results=3)
            for result in results:
                try:
                    page = wikipedia.page(result, auto_suggest=False)
                    sentences = page.summary.split(". ")[:3]
                    desc = ". ".join(sentences) + "."
                    if len(desc) > 50:
                        return desc
                except Exception:
                    continue
            time.sleep(0.1)
        except Exception:
            time.sleep(0.2)
            continue

    return f"{common_name} - no description available"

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

# true_species = [s for s in taxonomy[:200] if is_true_species(s["comName"])]
true_species = [s for s in taxonomy if is_true_species(s["comName"])]
print(f"Processing {len(true_species)} true species (filtered out hybrids/subspecies)\n")

enriched = []
for i, species in enumerate(true_species):
    print(f"[{i+1}/{len(true_species)}] {species['comName']}...")
    desc = get_appearance_description(species["comName"], species["sciName"])
    enriched.append({
        "species_code":    species["speciesCode"],
        "common_name":     species["comName"],
        "scientific_name": species["sciName"],
        "order":           species["order"],
        "family":          species.get("familyComName", ""),
        "description":     desc
    })

with open("birds_enriched.json", "w") as f:
    json.dump(enriched, f, indent=2)

found = sum(1 for b in enriched if "no description available" not in b["description"])
print(f"\nDone! {found}/{len(true_species)} true species have descriptions.")