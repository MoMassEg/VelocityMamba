"""
tests/test_role_labeller.py
---------------------------
Unit tests for the syntax-role labeller in data/mbpp.py.
Covers all 9 role types: OTHER, DEF, CLASS, FOR, IF, IMPORT, STRING, COMMENT, RETURN.

Run with:  pytest tests/ -v
"""

import pytest
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from data.mbpp import tokenize_python, assign_syntax_roles, SyntaxRoleVocab

R = SyntaxRoleVocab.ROLE2ID


# ── helpers ────────────────────────────────────────────────────────────────────

def role_of(source: str, target_tok: str) -> str:
    """Return the role assigned to the first occurrence of target_tok."""
    toks = tokenize_python(source)
    roles = assign_syntax_roles(source, toks)
    for tok, rid in zip(toks, roles):
        if tok == target_tok:
            return SyntaxRoleVocab.ROLES[rid]
    raise ValueError(f"Token {target_tok!r} not found in {toks}")


def roles_for(source: str) -> dict:
    """Return {token: role_str} for all tokens."""
    toks = tokenize_python(source)
    roles = assign_syntax_roles(source, toks)
    return {tok: SyntaxRoleVocab.ROLES[rid] for tok, rid in zip(toks, roles)}


# ── Role labeller tests ────────────────────────────────────────────────────────

class TestRoleLabeller:

    def test_def_keyword(self):
        src = "def foo(x):\n    return x"
        assert role_of(src, "def") == "DEF"

    def test_function_body_tokens_labelled_def(self):
        """All tokens on the `def` line should get DEF role."""
        src = "def bubble_sort(arr):\n    pass"
        toks = tokenize_python(src)
        roles = assign_syntax_roles(src, toks)
        # 'def', 'bubble_sort', '(', 'arr', ')' are all on line 1 → DEF
        for tok, rid in zip(toks, roles):
            if tok in ("def", "bubble_sort"):
                assert SyntaxRoleVocab.ROLES[rid] == "DEF", (
                    f"Expected DEF for {tok!r}, got {SyntaxRoleVocab.ROLES[rid]}"
                )

    def test_class_keyword(self):
        src = "class Foo:\n    pass"
        assert role_of(src, "class") == "CLASS"

    def test_for_keyword(self):
        src = "for i in range(10):\n    pass"
        assert role_of(src, "for") == "FOR"

    def test_while_loop_labelled_for(self):
        src = "while x > 0:\n    x -= 1"
        toks = tokenize_python(src)
        roles = assign_syntax_roles(src, toks)
        role_map = {tok: SyntaxRoleVocab.ROLES[rid] for tok, rid in zip(toks, roles)}
        assert role_map["while"] == "FOR"

    def test_if_keyword(self):
        src = "if x > 0:\n    pass"
        assert role_of(src, "if") == "IF"

    def test_elif_keyword(self):
        src = "if x > 0:\n    pass\nelif x < 0:\n    pass"
        assert role_of(src, "elif") == "IF"

    def test_else_keyword(self):
        src = "if x:\n    pass\nelse:\n    pass"
        assert role_of(src, "else") == "IF"

    def test_import_keyword(self):
        src = "import os"
        assert role_of(src, "import") == "IMPORT"

    def test_from_import(self):
        src = "from sys import path"
        assert role_of(src, "from") == "IMPORT"

    def test_return_keyword(self):
        src = "def f(x):\n    return x"
        assert role_of(src, "return") == "RETURN"

    def test_string_literal_double(self):
        src = 'x = "hello"'
        toks = tokenize_python(src)
        roles = assign_syntax_roles(src, toks)
        role_map = {tok: SyntaxRoleVocab.ROLES[rid] for tok, rid in zip(toks, roles)}
        assert role_map['"hello"'] == "STRING"

    def test_string_literal_triple(self):
        src = '"""docstring"""'
        toks = tokenize_python(src)
        roles = assign_syntax_roles(src, toks)
        for tok, rid in zip(toks, roles):
            if tok.startswith('"""'):
                assert SyntaxRoleVocab.ROLES[rid] == "STRING"

    def test_comment(self):
        src = "# this is a comment\nx = 1"
        toks = tokenize_python(src)
        roles = assign_syntax_roles(src, toks)
        for tok, rid in zip(toks, roles):
            if tok.startswith("#"):
                assert SyntaxRoleVocab.ROLES[rid] == "COMMENT"

    def test_other_token(self):
        src = "x = 1 + 2"
        toks = tokenize_python(src)
        roles = assign_syntax_roles(src, toks)
        role_map = {tok: SyntaxRoleVocab.ROLES[rid] for tok, rid in zip(toks, roles)}
        assert role_map["x"] == "OTHER"

    def test_syntax_error_fallback(self):
        """Malformed code should fall back to keyword-only labelling, not crash."""
        src = "def foo(\n    return"
        toks = tokenize_python(src)
        roles = assign_syntax_roles(src, toks)  # must not raise
        assert len(roles) == len(toks)

    def test_blank_lines_no_crash(self):
        src = "\n\ndef foo():\n\n    pass\n\n"
        toks = tokenize_python(src)
        roles = assign_syntax_roles(src, toks)
        assert len(roles) == len(toks)

    def test_mixed_structure(self):
        src = (
            "import os\n"
            "class Foo:\n"
            "    def bar(self):\n"
            "        for i in range(10):\n"
            "            if i > 5:\n"
            "                return i\n"
        )
        toks = tokenize_python(src)
        roles = assign_syntax_roles(src, toks)
        role_map = {tok: SyntaxRoleVocab.ROLES[rid] for tok, rid in zip(toks, roles)}
        assert role_map["import"] == "IMPORT"
        assert role_map["class"]  == "CLASS"
        assert role_map["def"]    == "DEF"
        assert role_map["for"]    == "FOR"
        assert role_map["if"]     == "IF"
        assert role_map["return"] == "RETURN"

    def test_output_length_equals_token_length(self):
        src = "def foo(x, y):\n    return x + y"
        toks = tokenize_python(src)
        roles = assign_syntax_roles(src, toks)
        assert len(roles) == len(toks)

    def test_all_role_ids_valid(self):
        src = (
            "import re\n"
            "def f(x):\n"
            "    for i in x:\n"
            "        if i: return i\n"
            "# comment\n"
            'y = "s"\n'
        )
        toks = tokenize_python(src)
        roles = assign_syntax_roles(src, toks)
        valid_ids = set(range(SyntaxRoleVocab.NUM_ROLES))
        for rid in roles:
            assert rid in valid_ids, f"Invalid role id: {rid}"
