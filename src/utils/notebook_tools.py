import json


def notebook_to_markdown(path: str) -> str:
    """Flatten a Jupyter notebook's cells into one Markdown document (code fenced, markdown passed through).

    Used to feed a notebook to an LLM as either a style reference or the
    subject of summarization/metadata generation.
    """
    with open(path, "r", encoding="utf-8") as file:
        notebook = json.load(file)

    markdown_content = []
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            markdown_content.append(f'```python\n{"".join(cell["source"])}\n```')
        elif cell["cell_type"] == "markdown":
            markdown_content.append("".join(cell["source"]))
    return "\n\n".join(markdown_content)
