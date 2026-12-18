"""Daily update (review 4 H1, user 12-14): fetch new days, then compute their vectors, so the cold-start page only
reads. Run: run.sh update   (ingest daily, then embed every complete day; both skip what is already done)."""
import sys
from . import ingest, embed

def main():
    ingest.main(["daily"])
    sys.argv = [sys.argv[0]]; embed.main()

if __name__ == "__main__": main()
