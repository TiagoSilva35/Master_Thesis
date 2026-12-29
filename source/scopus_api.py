import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path


class ScopusClient:
    """Talks to the Scopus Search API: counts and downloads the results of a search."""

    URL = "https://api.elsevier.com/content/search/scopus"
    PAGE_SIZE = 25  # results per request
    PAUSE = 0.2  # seconds between requests, to stay under the rate limit

    def __init__(self, api_key: str):
        self.api_key = api_key

    @classmethod
    def from_environment(cls, env_file: Path = Path(__file__).parent / ".env") -> "ScopusClient":
        # The key is read from source/.env (ignored by git) so it never ends up in the code.
        # A SCOPUS_API_KEY set in the terminal takes priority over the file.
        api_key = os.environ.get("SCOPUS_API_KEY") or cls._read_env_file(env_file).get("SCOPUS_API_KEY")
        if not api_key:
            raise RuntimeError(f"Put SCOPUS_API_KEY=your-key in {env_file}")
        return cls(api_key)

    @staticmethod
    def _read_env_file(path: Path) -> dict[str, str]:
        """Read lines like NAME=value from a .env file; skip blank lines and # comments."""
        values = {}
        if not path.exists():
            return values
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            name, value = line.split("=", 1)
            values[name.strip()] = value.strip().strip('"').strip("'")
        return values

    def count(self, query: str) -> int:
        """How many results the search finds, without downloading them."""
        results = self._request({"query": query, "count": 1})
        return int(results["opensearch:totalResults"])

    def search(self, query: str) -> list[dict]:
        """Download every result of the search, one page at a time."""
        papers = []
        cursor = "*"  # "*" means: start from the first page
        while True:
            results = self._request({"query": query, "count": self.PAGE_SIZE, "cursor": cursor})
            page = [entry for entry in results.get("entry", []) if "error" not in entry]
            if not page:
                break
            papers.extend(page)
            cursor = results["cursor"]["@next"]
            time.sleep(self.PAUSE)
        return papers

    def _request(self, parameters: dict) -> dict:
        """Send one request and return the "search-results" part of the answer."""
        address = self.URL + "?" + urllib.parse.urlencode(parameters)
        request = urllib.request.Request(
            address,
            headers={"X-ELS-APIKey": self.api_key, "Accept": "application/json"},
        )
        try:
            with urllib.request.urlopen(request) as response:
                return json.load(response)["search-results"]
        except urllib.error.HTTPError as error:
            if error.code == 401:
                raise RuntimeError("Scopus refused the key (are you on the university network or VPN?)") from error
            if error.code == 429:
                raise RuntimeError("Scopus weekly quota used up; wait for it to reset.") from error
            raise


if __name__ == "__main__":
    client = ScopusClient.from_environment()
    query = 'TITLE-ABS-KEY("algorithmic recourse")'
    print(query, "->", client.count(query), "results")
