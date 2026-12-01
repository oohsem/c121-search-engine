"""Run the Milestone 2 Boolean search entry point."""
from search import main as run_search
# Reuses the Boolean functions under the normal search names.
from search import boolean_search as search
from search import boolean_search_terms as search_terms


def main(argv=None):
    """Runs the Milestone 2 Boolean-only search."""
    return run_search(argv, boolean=True)


if __name__ == "__main__":
    main()
