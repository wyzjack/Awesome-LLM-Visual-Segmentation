"""Check that every link in README.md resolves.

Only a missing page (404 or 410) or an unknown host fails the check. Rate
limits, bot blocks and timeouts are printed as warnings.
"""

import re
import socket
import sys
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

README = Path(__file__).resolve().parent.parent / "README.md"


def check(url):
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (link check)"})
    try:
        with urllib.request.urlopen(request, timeout=30):
            return url, "ok", ""
    except urllib.error.HTTPError as error:
        return url, "broken" if error.code in (404, 410) else "warning", f"HTTP {error.code}"
    except urllib.error.URLError as error:
        return url, "broken" if isinstance(error.reason, socket.gaierror) else "warning", str(error.reason)
    except (TimeoutError, OSError) as error:
        return url, "warning", str(error)


def main():
    text = README.read_text(encoding="utf-8")
    urls = sorted(set(re.findall(r"""(?:\]\(|href=")(https?://[^)\s"]+)""", text)))
    urls = [u for u in urls if "img.shields.io" not in u]
    with ThreadPoolExecutor(8) as pool:
        results = list(pool.map(check, urls))
    for url, status, detail in results:
        if status != "ok":
            print(f"{status}: {url} ({detail})")
    broken = sum(status == "broken" for _, status, _ in results)
    print(f"{len(urls)} links checked, {broken} broken")
    sys.exit(1 if broken else 0)


if __name__ == "__main__":
    main()
