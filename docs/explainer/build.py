"""Build the explainer page from template.html, attention_data.json and knockout_data.json.

Writes two files next to this script:
    page.html   the body the Artifact tool publishes (it adds the <html>/<head> skeleton itself);
    index.html  a standalone copy to open in a browser.

    python docs/explainer/build.py
"""

from pathlib import Path

HERE = Path(__file__).resolve().parent
PLACEHOLDER = "/*DATA*/null"

KNOCKOUT_PLACEHOLDER = "/*KO*/null"

template = (HERE / "template.html").read_text()
if template.count(PLACEHOLDER) != 1 or template.count(KNOCKOUT_PLACEHOLDER) != 1:
    raise SystemExit("template.html must hold exactly one of each data placeholder")
page = template.replace(PLACEHOLDER, (HERE / "attention_data.json").read_text())
page = page.replace(KNOCKOUT_PLACEHOLDER, (HERE / "knockout_data.json").read_text())
(HERE / "page.html").write_text(page)
(HERE / "index.html").write_text(
    '<!doctype html>\n<html lang="pt-BR">\n<head>\n<meta charset="utf-8">\n'
    '<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">\n'
    "</head>\n<body>\n" + page + "\n</body>\n</html>\n"
)
print("wrote page.html and index.html")
