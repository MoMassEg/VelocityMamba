"""
data/humaneval.py
-----------------
Data loading pipeline and offline verified tasks for OpenAI HumanEval dataset.
"""

import ast
from typing import List, Tuple, Dict, Any

_HUMANEVAL_FALLBACK_TASKS: List[Dict[str, Any]] = [
  {
    "task_id": "HumanEval/0",
    "prompt": "from typing import List\n\ndef has_close_elements(numbers: List[float], threshold: float) -> bool:\n    \"\"\"Check if in given list of numbers, are any two numbers closer to each other than given threshold.\"\"\"\n",
    "canonical_solution": "    for idx, elem in enumerate(numbers):\n        for idx2, elem2 in enumerate(numbers):\n            if idx != idx2 and abs(elem - elem2) < threshold:\n                return True\n    return False\n",
    "entry_point": "has_close_elements",
    "tests": [
      "assert has_close_elements([1.0, 2.0, 3.0], 0.5) == False",
      "assert has_close_elements([1.0, 2.8, 3.0, 4.0, 5.0, 2.0], 0.3) == True"
    ]
  },
  {
    "task_id": "HumanEval/1",
    "prompt": "from typing import List\n\ndef separate_paren_groups(paren_string: str) -> List[str]:\n    \"\"\"Input to this function is a string containing multiple groups of nested parentheses.\"\"\"\n",
    "canonical_solution": "    result = []\n    current = []\n    depth = 0\n    for c in paren_string.replace(' ', ''):\n        if c == '(': depth += 1; current.append(c)\n        elif c == ')':\n            depth -= 1; current.append(c)\n            if depth == 0: result.append(''.join(current)); current = []\n    return result\n",
    "entry_point": "separate_paren_groups",
    "tests": [
      "assert separate_paren_groups('( ) (( ))') == ['()', '(())']"
    ]
  },
  {
    "task_id": "HumanEval/2",
    "prompt": "def truncate_number(number: float) -> float:\n    \"\"\"Return the decimal part of the number.\"\"\"\n",
    "canonical_solution": "    return round(number % 1.0, 10)\n",
    "entry_point": "truncate_number",
    "tests": [
      "assert abs(truncate_number(3.5) - 0.5) < 1e-6"
    ]
  },
  {
    "task_id": "HumanEval/3",
    "prompt": "from typing import List\n\ndef below_zero(operations: List[int]) -> bool:\n    \"\"\"Detect if balance falls below zero.\"\"\"\n",
    "canonical_solution": "    balance = 0\n    for op in operations:\n        balance += op\n        if balance < 0: return True\n    return False\n",
    "entry_point": "below_zero",
    "tests": [
      "assert below_zero([1, 2, 3]) == False",
      "assert below_zero([1, 2, -4, 5]) == True"
    ]
  },
  {
    "task_id": "HumanEval/4",
    "prompt": "from typing import List\n\ndef mean_absolute_deviation(numbers: List[float]) -> float:\n    \"\"\"Calculate Mean Absolute Deviation around the mean.\"\"\"\n",
    "canonical_solution": "    mean = sum(numbers) / len(numbers)\n    return sum(abs(x - mean) for x in numbers) / len(numbers)\n",
    "entry_point": "mean_absolute_deviation",
    "tests": [
      "assert abs(mean_absolute_deviation([1.0, 2.0, 3.0, 4.0]) - 1.0) < 1e-6"
    ]
  },
  {
    "task_id": "HumanEval/5",
    "prompt": "from typing import List\n\ndef intersperse(numbers: List[int], delimeter: int) -> List[int]:\n    \"\"\"Insert a number delimeter between every two consecutive elements of numbers.\"\"\"\n",
    "canonical_solution": "    if not numbers: return []\n    result = []\n    for n in numbers[:-1]: result.extend([n, delimeter])\n    result.append(numbers[-1])\n    return result\n",
    "entry_point": "intersperse",
    "tests": [
      "assert intersperse([], 4) == []",
      "assert intersperse([1, 2, 3], 4) == [1, 4, 2, 4, 3]"
    ]
  },
  {
    "task_id": "HumanEval/6",
    "prompt": "from typing import List\n\ndef filter_by_substring(strings: List[str], substring: str) -> List[str]:\n    \"\"\"Filter an input list of strings only for ones that contain given substring.\"\"\"\n",
    "canonical_solution": "    return [x for x in strings if substring in x]\n",
    "entry_point": "filter_by_substring",
    "tests": [
      "assert filter_by_substring(['abc', 'bacd', 'cde', 'array'], 'a') == ['abc', 'bacd', 'array']"
    ]
  },
  {
    "task_id": "HumanEval/7",
    "prompt": "from typing import List\n\ndef rolling_max(numbers: List[int]) -> List[int]:\n    \"\"\"Generate a list of rolling maximum elements.\"\"\"\n",
    "canonical_solution": "    running_max = None; result = []\n    for n in numbers:\n        if running_max is None: running_max = n\n        else: running_max = max(running_max, n)\n        result.append(running_max)\n    return result\n",
    "entry_point": "rolling_max",
    "tests": [
      "assert rolling_max([1, 2, 3, 2, 3, 4, 2]) == [1, 2, 3, 3, 3, 4, 4]"
    ]
  },
  {
    "task_id": "HumanEval/8",
    "prompt": "from typing import List, Tuple\n\ndef sum_product(numbers: List[int]) -> Tuple[int, int]:\n    \"\"\"Return a tuple of (sum, product) of all integers in the list.\"\"\"\n",
    "canonical_solution": "    sum_val = 0; prod_val = 1\n    for n in numbers: sum_val += n; prod_val *= n\n    return sum_val, prod_val\n",
    "entry_point": "sum_product",
    "tests": [
      "assert sum_product([1, 2, 3, 4]) == (10, 24)",
      "assert sum_product([]) == (0, 1)"
    ]
  },
  {
    "task_id": "HumanEval/9",
    "prompt": "def is_palindrome_he(string: str) -> bool:\n    \"\"\"Test if given string is a palindrome.\"\"\"\n",
    "canonical_solution": "    return string == string[::-1]\n",
    "entry_point": "is_palindrome_he",
    "tests": [
      "assert is_palindrome_he('radar') == True",
      "assert is_palindrome_he('hello') == False"
    ]
  },
  {
    "task_id": "HumanEval/10",
    "prompt": "def string_xor(a: str, b: str) -> str:\n    \"\"\"Perform binary XOR on two binary strings.\"\"\"\n",
    "canonical_solution": "    return ''.join('1' if x != y else '0' for x, y in zip(a, b))\n",
    "entry_point": "string_xor",
    "tests": [
      "assert string_xor('010', '110') == '100'"
    ]
  },
  {
    "task_id": "HumanEval/11",
    "prompt": "from typing import List, Optional\n\ndef longest(strings: List[str]) -> Optional[str]:\n    \"\"\"Return longest string in list.\"\"\"\n",
    "canonical_solution": "    if not strings: return None\n    return max(strings, key=len)\n",
    "entry_point": "longest",
    "tests": [
      "assert longest(['a', 'bb', 'ccc']) == 'ccc'",
      "assert longest([]) == None"
    ]
  },
  {
    "task_id": "HumanEval/12",
    "prompt": "def greatest_common_divisor(a: int, b: int) -> int:\n    \"\"\"Return greatest common divisor of a and b.\"\"\"\n",
    "canonical_solution": "    while b:\n        a, b = b, a % b\n    return a\n",
    "entry_point": "greatest_common_divisor",
    "tests": [
      "assert greatest_common_divisor(3, 5) == 1",
      "assert greatest_common_divisor(25, 15) == 5"
    ]
  },
  {
    "task_id": "HumanEval/13",
    "prompt": "from typing import List\n\ndef all_prefixes(string: str) -> List[str]:\n    \"\"\"Return list of all prefixes of the string.\"\"\"\n",
    "canonical_solution": "    return [string[:i+1] for i in range(len(string))]\n",
    "entry_point": "all_prefixes",
    "tests": [
      "assert all_prefixes('abc') == ['a', 'ab', 'abc']"
    ]
  },
  {
    "task_id": "HumanEval/14",
    "prompt": "def string_sequence(n: int) -> str:\n    \"\"\"Return space-delimited string of numbers from 0 to n inclusive.\"\"\"\n",
    "canonical_solution": "    return ' '.join(str(x) for x in range(n + 1))\n",
    "entry_point": "string_sequence",
    "tests": [
      "assert string_sequence(0) == '0'",
      "assert string_sequence(5) == '0 1 2 3 4 5'"
    ]
  },
  {
    "task_id": "HumanEval/15",
    "prompt": "def count_distinct_characters(string: str) -> int:\n    \"\"\"Count distinct characters case-insensitive.\"\"\"\n",
    "canonical_solution": "    return len(set(string.lower()))\n",
    "entry_point": "count_distinct_characters",
    "tests": [
      "assert count_distinct_characters('xyzXYZ') == 3",
      "assert count_distinct_characters('Jerry') == 4"
    ]
  },
  {
    "task_id": "HumanEval/16",
    "prompt": "def how_many_times(string: str, substring: str) -> int:\n    \"\"\"Find occurrences of substring in string including overlaps.\"\"\"\n",
    "canonical_solution": "    times = 0\n    for i in range(len(string) - len(substring) + 1):\n        if string[i:i+len(substring)] == substring: times += 1\n    return times\n",
    "entry_point": "how_many_times",
    "tests": [
      "assert how_many_times('', 'a') == 0",
      "assert how_many_times('aaa', 'a') == 3"
    ]
  },
  {
    "task_id": "HumanEval/17",
    "prompt": "from typing import List, Tuple\n\ndef find_closest_elements(numbers: List[float]) -> Tuple[float, float]:\n    \"\"\"Find pair of closest elements.\"\"\"\n",
    "canonical_solution": "    closest_pair = None; min_diff = None\n    for idx, elem in enumerate(numbers):\n        for idx2, elem2 in enumerate(numbers):\n            if idx != idx2:\n                diff = abs(elem - elem2)\n                if min_diff is None or diff < min_diff:\n                    min_diff = diff; closest_pair = tuple(sorted([elem, elem2]))\n    return closest_pair\n",
    "entry_point": "find_closest_elements",
    "tests": [
      "assert find_closest_elements([1.0, 2.0, 3.0, 4.0, 5.0, 2.2]) == (2.0, 2.2)"
    ]
  },
  {
    "task_id": "HumanEval/18",
    "prompt": "from typing import List\n\ndef rescale_to_unit(numbers: List[float]) -> List[float]:\n    \"\"\"Rescale list of numbers to [0, 1].\"\"\"\n",
    "canonical_solution": "    min_n = min(numbers); max_n = max(numbers)\n    return [(x - min_n) / (max_n - min_n) for x in numbers]\n",
    "entry_point": "rescale_to_unit",
    "tests": [
      "assert rescale_to_unit([1.0, 2.0, 3.0, 4.0, 5.0]) == [0.0, 0.25, 0.5, 0.75, 1.0]"
    ]
  },
  {
    "task_id": "HumanEval/19",
    "prompt": "from typing import List, Any\n\ndef filter_integers(values: List[Any]) -> List[int]:\n    \"\"\"Filter list for integer values.\"\"\"\n",
    "canonical_solution": "    return [x for x in values if isinstance(x, int)]\n",
    "entry_point": "filter_integers",
    "tests": [
      "assert filter_integers(['a', 3.14, 5]) == [5]"
    ]
  },
  {
    "task_id": "HumanEval/20",
    "prompt": "def strlen(string: str) -> int:\n    \"\"\"Return length of given string.\"\"\"\n",
    "canonical_solution": "    return len(string)\n",
    "entry_point": "strlen",
    "tests": [
      "assert strlen('') == 0",
      "assert strlen('abc') == 3"
    ]
  },
  {
    "task_id": "HumanEval/21",
    "prompt": "def largest_divisor(n: int) -> int:\n    \"\"\"Find largest proper divisor of n.\"\"\"\n",
    "canonical_solution": "    for i in reversed(range(1, n)):\n        if n % i == 0: return i\n",
    "entry_point": "largest_divisor",
    "tests": [
      "assert largest_divisor(15) == 5"
    ]
  },
  {
    "task_id": "HumanEval/22",
    "prompt": "from typing import List\n\ndef remove_duplicates(numbers: List[int]) -> List[int]:\n    \"\"\"Remove all elements that appear more than once.\"\"\"\n",
    "canonical_solution": "    import collections; c = collections.Counter(numbers)\n    return [x for x in numbers if c[x] == 1]\n",
    "entry_point": "remove_duplicates",
    "tests": [
      "assert remove_duplicates([1, 2, 3, 2, 4]) == [1, 3, 4]"
    ]
  },
  {
    "task_id": "HumanEval/23",
    "prompt": "def flip_case(string: str) -> str:\n    \"\"\"Flip lowercase to uppercase and uppercase to lowercase.\"\"\"\n",
    "canonical_solution": "    return string.swapcase()\n",
    "entry_point": "flip_case",
    "tests": [
      "assert flip_case('Hello!') == 'hELLO!'"
    ]
  },
  {
    "task_id": "HumanEval/24",
    "prompt": "from typing import List\n\ndef concatenate(strings: List[str]) -> str:\n    \"\"\"Concatenate list of strings.\"\"\"\n",
    "canonical_solution": "    return ''.join(strings)\n",
    "entry_point": "concatenate",
    "tests": [
      "assert concatenate([]) == ''",
      "assert concatenate(['a', 'b', 'c']) == 'abc'"
    ]
  },
  {
    "task_id": "HumanEval/25",
    "prompt": "from typing import List\n\ndef filter_by_prefix(strings: List[str], prefix: str) -> List[str]:\n    \"\"\"Filter strings that start with prefix.\"\"\"\n",
    "canonical_solution": "    return [x for x in strings if x.startswith(prefix)]\n",
    "entry_point": "filter_by_prefix",
    "tests": [
      "assert filter_by_prefix([], 'a') == []",
      "assert filter_by_prefix(['abc', 'bcd', 'cde', 'array'], 'a') == ['abc', 'array']"
    ]
  },
  {
    "task_id": "HumanEval/26",
    "prompt": "from typing import List\n\ndef get_positive(l: List[int]) -> List[int]:\n    \"\"\"Return only positive numbers.\"\"\"\n",
    "canonical_solution": "    return [e for e in l if e > 0]\n",
    "entry_point": "get_positive",
    "tests": [
      "assert get_positive([-1, 2, -4, 5, 6]) == [2, 5, 6]"
    ]
  },
  {
    "task_id": "HumanEval/27",
    "prompt": "def is_prime(n: int) -> bool:\n    \"\"\"Return true if given number is prime.\"\"\"\n",
    "canonical_solution": "    if n < 2: return False\n    for k in range(2, int(n ** 0.5) + 1):\n        if n % k == 0: return False\n    return True\n",
    "entry_point": "is_prime",
    "tests": [
      "assert is_prime(6) == False",
      "assert is_prime(101) == True"
    ]
  },
  {
    "task_id": "HumanEval/28",
    "prompt": "from typing import List\n\ndef sort_third(l: List[int]) -> List[int]:\n    \"\"\"Sort elements at indices divisible by 3.\"\"\"\n",
    "canonical_solution": "    l = list(l)\n    parts = sorted([l[i] for i in range(0, len(l), 3)])\n    for i, val in enumerate(parts): l[i * 3] = val\n    return l\n",
    "entry_point": "sort_third",
    "tests": [
      "assert sort_third([1, 2, 3]) == [1, 2, 3]",
      "assert sort_third([5, 6, 3, 4, 8, 9, 2]) == [2, 6, 3, 4, 8, 9, 5]"
    ]
  },
  {
    "task_id": "HumanEval/29",
    "prompt": "from typing import List\n\ndef unique(l: List[int]) -> List[int]:\n    \"\"\"Return sorted unique elements in list.\"\"\"\n",
    "canonical_solution": "    return sorted(list(set(l)))\n",
    "entry_point": "unique",
    "tests": [
      "assert unique([5, 3, 5, 2, 3, 3, 9, 0, 123]) == [0, 2, 3, 5, 9, 123]"
    ]
  }
]

HUMANEVAL_TASKS = _HUMANEVAL_FALLBACK_TASKS

def load_humaneval() -> Tuple[List[str], List[str], List[Dict[str, Any]]]:
    """
    Load HumanEval snippets for language modeling and task dictionaries for functional pass@1 testing.
    Falls back to offline verified tasks if HuggingFace is unavailable.
    """
    try:
        from datasets import load_dataset
        snippets = []
        task_ids = []
        tasks = []
        for name in ["openai/openai_humaneval", "openai_humaneval"]:
            try:
                ds = load_dataset(name, split="test", trust_remote_code=False)
                for row in ds:
                    tid = row.get("task_id", "")
                    prompt = row.get("prompt", "")
                    canonical = row.get("canonical_solution", "")
                    test = row.get("test", "")
                    entry = row.get("entry_point", "")
                    full_code = prompt + canonical
                    try:
                        ast.parse(full_code)
                    except SyntaxError:
                        continue
                    snippets.append(full_code.strip())
                    task_ids.append(tid)
                    tasks.append({
                        "task_id": tid, "prompt": prompt, "canonical_solution": canonical,
                        "tests": [test] if test else [], "entry_point": entry
                    })
                if len(snippets) >= 10:
                    return snippets, task_ids, tasks
            except Exception:
                pass
        raise ValueError("HumanEval dataset could not be downloaded from HuggingFace.")
    except Exception:
        snippets = [t["prompt"] + t["canonical_solution"] for t in _HUMANEVAL_FALLBACK_TASKS]
        task_ids = [t["task_id"] for t in _HUMANEVAL_FALLBACK_TASKS]
        return snippets, task_ids, _HUMANEVAL_FALLBACK_TASKS
