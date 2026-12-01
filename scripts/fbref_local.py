"""
Extraction FBref depuis son propre ordinateur (plan B si FBref bloque Google Colab).

Télécharge les tableaux joueurs « Big 5 » de FBref (saisons 2017-18 à 2026-27) et les écrit dans MongoDB Atlas,
dans les mêmes collections que le notebook 01 (raw_fbref_standard, raw_fbref_shooting, raw_fbref_playing_time,
raw_fbref_misc). Le notebook 01 réutilise ensuite ces données au lieu de scraper FBref depuis Colab.

Utilisation (Windows, PowerShell, dans le dossier du script) :
    py -m pip install pymongo curl_cffi beautifulsoup4 lxml pandas playwright
    py -m playwright install chromium
    py fbref_local.py

Le script demande l'URI MongoDB (la même que le secret Colab MONGO_URI). Durée : environ 6 minutes.
"""
import os
import re
import sys
import time
import random
import getpass
import datetime as dt

import pandas as pd
from bs4 import BeautifulSoup, Comment
from curl_cffi import requests as creq
from pymongo import MongoClient

SEASONS = list(range(2018, 2028))        # année de fin de saison : 2027 = 2026-27 (en cours)
TABLES = {
    "standard":     ("stats",       "stats_standard"),
    "shooting":     ("shooting",    "stats_shooting"),
    "playing_time": ("playingtime", "stats_playing_time"),
    "misc":         ("misc",        "stats_misc"),
}
BASE = os.environ.get("FBREF_BASE", "https://fbref.com")
CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fbref_cache")
_last = [0.0]
_browser = {}


def slug(season):
    return f"{season - 1}-{season}"


def url_for(page, season):
    return f"{BASE}/en/comps/Big5/{slug(season)}/{page}/players/{slug(season)}-Big-5-European-Leagues-Stats"


def wait_turn():
    wait = 6 + random.random() * 3 - (time.time() - _last[0])
    if wait > 0:
        time.sleep(wait)
    _last[0] = time.time()


def browser_get(url, table_id):
    """Repli : vrai navigateur Chromium (passe la vérification anti-robots de Cloudflare)."""
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        return None
    if "page" not in _browser:
        pw = sync_playwright().start()
        browser = pw.chromium.launch(headless=False)
        _browser.update(pw=pw, browser=browser, page=browser.new_page())
    page = _browser["page"]
    page.goto(url, wait_until="domcontentloaded", timeout=120_000)
    for _ in range(45):                     # jusqu'à 90 s pour que la vérification se termine
        html = page.content()
        if table_id in html:
            return html
        time.sleep(2)
    return None


def fetch(url, table_id):
    for attempt in range(1, 4):
        wait_turn()
        try:
            r = creq.get(url, impersonate="chrome", timeout=60)
            if r.status_code == 200 and table_id in r.text:
                return r.text
            print(f"    HTTP {r.status_code}")
        except Exception as e:
            print(f"    erreur réseau : {e.__class__.__name__}")
        html = browser_get(url, table_id)
        if html:
            return html
        time.sleep(20 * attempt)
    sys.exit("FBref refuse aussi les requêtes depuis cet ordinateur. Réessayez dans 30 minutes.")


def parse(html, table_id):
    soup = BeautifulSoup(html, "lxml")
    table = soup.find("table", id=table_id)
    if table is None:
        for c in soup.find_all(string=lambda t: isinstance(t, Comment) and table_id in t):
            table = BeautifulSoup(c, "lxml").find("table", id=table_id)
            if table is not None:
                break
    if table is None:
        raise ValueError(f"Tableau {table_id} introuvable")
    rows = []
    for tr in table.find("tbody").find_all("tr"):
        if "thead" in (tr.get("class") or []):
            continue
        row = {c.get("data-stat"): c.get_text(" ", strip=True) for c in tr.find_all(["th", "td"]) if c.get("data-stat")}
        cell = tr.find(attrs={"data-stat": "player"})
        link = cell.find("a") if cell else None
        if not link:
            continue
        row["player_href"] = link.get("href")
        team = tr.find(attrs={"data-stat": "team"})
        team_link = team.find("a") if team else None
        row["team_href"] = team_link.get("href") if team_link else None
        rows.append(row)
    return pd.DataFrame(rows)


def main(uri=None):
    uri = uri or os.environ.get("MONGO_URI") or getpass.getpass("URI MongoDB (mongodb+srv://...) : ").strip()
    client = MongoClient(uri)
    db = client["football"]
    print("MongoDB :", client.admin.command("ping"))
    os.makedirs(CACHE, exist_ok=True)

    now = dt.datetime.now(dt.timezone.utc)
    for name, (page, table_id) in TABLES.items():
        frames = []
        for season in SEASONS:
            cache = os.path.join(CACHE, f"{name}_{season}.html")
            url = url_for(page, season)
            if os.path.exists(cache):
                html = open(cache, encoding="utf-8").read()
            else:
                html = fetch(url, table_id)
                open(cache, "w", encoding="utf-8").write(html)
            df = parse(html, table_id)
            df["season"], df["_source"] = season, url
            frames.append(df)
            print(f"{slug(season)}  {name:<13} {len(df):>5} lignes")
        df = pd.concat(frames, ignore_index=True)
        df = df.astype(object).where(pd.notna(df), None)
        docs = df.to_dict("records")
        for d in docs:
            d["_extracted_at"] = now
            d["_extracted_by"] = "scripts/fbref_local.py"
        coll = db[f"raw_fbref_{name}"]
        coll.drop()
        for i in range(0, len(docs), 5000):
            coll.insert_many(docs[i:i + 5000], ordered=False)
        coll.create_index([("season", 1), ("player_href", 1)])
        print(f"==> raw_fbref_{name} : {coll.count_documents({})} documents écrits dans MongoDB\n")

    if "browser" in _browser:
        _browser["browser"].close()
        _browser["pw"].stop()
    print("Terminé. Relancez maintenant le notebook 01 dans Colab : il réutilisera ces données FBref.")


if __name__ == "__main__":
    main()
