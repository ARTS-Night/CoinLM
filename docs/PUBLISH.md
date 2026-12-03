# Publishing CoinLM Pages

The static site uses plain HTML, CSS, JavaScript and SVG. No dependencies or site build are required. In repository **Settings → Pages**, select **Deploy from a branch**, branch **main**, folder **/docs**, then Save. GitHub will display the actual site URL when deployment succeeds. The conventional project URL is https://arts-night.github.io/CoinLM/ (pending Pages activation). The model release workflow is separate and is not triggered by site edits.

For local preview, run `python -m http.server 8000 --directory docs` from the repository root and open http://localhost:8000/.
