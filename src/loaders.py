import fitz
from pathlib import Path
from bs4 import BeautifulSoup




def load_txt(filepath):
    path = Path(filepath)
    try:
        with open(path, "r", encoding="utf-8") as f:
            text = f.read()
    except UnicodeDecodeError:
        with open(path, "r", encoding="latin-1") as f:
            text = f.read()

    
    lines = text.split("\n")
    out, i, n = [], 0, len(lines)
    max_blank_gap = 2  # allow up to 2 blank lines between heading text and its underline
    while i < n:
        line = lines[i].strip()
        if line:
            j = i + 1
            blanks = 0
            while j < n and lines[j].strip() == "" and blanks < max_blank_gap:
                j += 1
                blanks += 1
            underline = lines[j].strip() if j < n else ""
            if underline and set(underline) <= {"="} and len(underline) >= 3:
                out.append("# " + line)
                i = j + 1
                continue
            elif underline and set(underline) <= {"-"} and len(underline) >= 3:
                out.append("## " + line)
                i = j + 1
                continue
        out.append(lines[i])
        i += 1
    text = "\n".join(out)

    return [
        {
            "text": text,
            "source": path.name,
            "section": None,
            "page": None,
        }
    ]




def load_md(filepath):

    path = Path(filepath)

    results = []

    current_heading = "Untitled"

    buffer = []

    with open(path, encoding="utf-8") as f:

        for line in f:

            line = line.rstrip()

            if line.startswith("#"):

                if buffer:

                    results.append({
                        "text": "\n".join(buffer),
                        "source": path.name,
                        "section": current_heading,
                        "page": None
                    })

                    buffer = []

                current_heading = line.lstrip("# ").strip()

            else:

                buffer.append(line)

        if buffer:

            results.append({
                "text": "\n".join(buffer),
                "source": path.name,
                "section": current_heading,
                "page": None
            })

    return results



def load_pdf(filepath):
    doc = fitz.open(filepath)
    results = []
    for page_num, page in enumerate(doc):
        d = page.get_text("dict")
        lines_out = []
        for block in d["blocks"]:
            if "lines" not in block:
                continue
            for line in block["lines"]:
                line_text = "".join(span["text"] for span in line["spans"]).strip()
                if not line_text:
                    continue
                max_size = max(span["size"] for span in line["spans"])
                is_bold = any(span["flags"] & 16 for span in line["spans"])
                if is_bold and max_size >= 18:
                    lines_out.append("# " + line_text)
                elif is_bold and max_size >= 14:
                    lines_out.append("## " + line_text)
                else:
                    lines_out.append(line_text)
        text = "\n".join(lines_out)
        results.append({"text": text, "source": Path(filepath).name, "section": None, "page": page_num})
    return results




def load_html(filepath):
    path = Path(filepath)
    with open(path, encoding="utf-8") as f:
        soup = BeautifulSoup(f, "html.parser")

    for level in range(1, 7):
        for tag in soup.find_all(f"h{level}"):
            tag.string = "#" * level + " " + tag.get_text(strip=True)

    body = soup.body or soup 
    text = body.get_text(separator="\n", strip=True)
    return [
        {
            "text": text,
            "source": path.name,
            "section": None,
            "page": None
        }
    ]


def load_document(filepath):
    path = Path(filepath)
    ext = path.suffix.lower()

    loaders = {
        ".txt": load_txt,
        ".md": load_md,
        ".pdf": load_pdf,
        ".html": load_html,
    }

    loader = loaders.get(ext)
    if loader is None:
        raise ValueError(f"No loader for extension: {ext}")

    return loader(filepath)