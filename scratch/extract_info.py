import json
import re

notebook_path = r"c:\Users\Dell\Documents\AI_projects\projects\VelocityMamba\VelocityMamba\notebook\notebook5b0d492f7e (1).ipynb"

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

full_code = "\n\n".join(code_cells)

# Let's search for some patterns
print("LENGTH OF CODE:", len(full_code))

# Find lines containing class definitions
for line in full_code.split("\n"):
    if line.startswith("class ") or "class Mamba" in line or "class RWKV" in line or "Mamba2" in line or "Official" in line:
        if len(line) < 120:
            print(line)

# Let's save a clean copy of the code in scratch so we can read parts of it easily
with open(r"c:\Users\Dell\Documents\AI_projects\projects\VelocityMamba\VelocityMamba\scratch\notebook_code.py", "w", encoding="utf-8") as f:
    f.write(full_code)

print("Saved clean code.")
