# Role-Label Manual Annotation Examples

| token | expected | got | match |
|---|---|---|---|
| `foo` | DEF | DEF | ✓ |
| `MyClass` | CLASS | CLASS | ✓ |
| `range` | FOR | FOR | ✓ |
| `if` | IF | IF | ✓ |
| `os` | IMPORT | IMPORT | ✓ |
| `sqrt` | IMPORT | IMPORT | ✓ |
| `return` | RETURN | RETURN | ✓ |
| `comment` | COMMENT | COMMENT | ✓ |
| `"hello"` | STRING | STRING | ✓ |
| `"""docstring"""` | STRING | STRING | ✓ |
| `bar` | DEF | DEF | ✓ |
| `j` | FOR | FOR | ✓ |
| `method` | DEF | DEF | ✓ |
| `numpy` | IMPORT | IMPORT | ✓ |
| `True` | FOR | FOR | ✓ |
| `elif` | IF | IF | ✓ |
| `else` | IF | IF | ✓ |
| `None` | RETURN | RETURN | ✓ |
| `'world'` | STRING | STRING | ✓ |
| `end` | COMMENT | COMMENT | ✓ |