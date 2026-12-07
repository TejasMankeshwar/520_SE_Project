"""Shared code-extraction utilities for LANTERN."""
import re


def sanitize_code(code: str) -> str:
    """Extract fenced code block safely even when preceded by reasoning prose."""
    if not code:
        return ""
    m = re.search(r"```(?:[a-zA-Z0-9+#_-]*)[ \t]*\r?\n(.*?)```", code, re.DOTALL)
    if m:
        return m.group(1).strip()
    if "```" in code:
        parts = code.split("```")
        if len(parts) >= 2:
            block = parts[1]
            lines = block.split("\n", 1)
            if len(lines) == 2 and len(lines[0].strip()) <= 20 and " " not in lines[0].strip():
                return lines[1].strip()
            return block.strip()
    return code.strip()
