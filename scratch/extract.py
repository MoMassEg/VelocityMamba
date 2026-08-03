import json
import os

notebook_path = r"c:\Users\Dell\Documents\AI_projects\projects\VelocityMamba\VelocityMamba\notebook\notebook5b0d492f7e (1).ipynb"
output_path = r"c:\Users\Dell\Documents\AI_projects\projects\VelocityMamba\VelocityMamba\scratch\notebook_code.py"

os.makedirs(os.path.dirname(output_path), exist_ok=True)

with open(notebook_path, "r", encoding="utf-8") as f:
    data = json.load(f)

code_cells = []
for cell in data.get("cells", []):
    if cell.get("cell_type") == "code":
        source = cell.get("source", [])
        if isinstance(source, list):
            code_cells.append("".join(source))
        elif isinstance(source, str):
            code_cells.append(source)

with open(output_path, "w", encoding="utf-8") as f:
    f.write("\n\n# " + "="*80 + "\n# NEW CELL\n# " + "="*80 + "\n\n".join(code_cells))

print("Successfully extracted code to", output_path)
