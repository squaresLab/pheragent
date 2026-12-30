from __future__ import annotations

import re

_SENSITIVE_NAME = (
    r"(?:password|passwd|secret|private[_-]?key|token|access[_-]?key|client[_-]?secret|"
    r"authorization)"
)
# Use horizontal whitespace [ \t] (never \s) so key-value matching cannot cross newlines into
# subsequent shell commands (e.g., `export MINIO_ROOT_PASSWORD\ndocker run ... -p 9000:9000`).
_KEY_VALUE_PATTERN = re.compile(
    rf"(?im)^(?P<prefix>[+-]?[ \t]*(?:export[ \t]+|-[ \t]+)?[A-Za-z0-9_.-]*{_SENSITIVE_NAME}"
    r"[A-Za-z0-9_.-]*[ \t]*[:=][ \t]*)"
    r"(?P<value>[^\n#]*)(?P<suffix>[ \t]*(?:#.*)?)$"
)
# Redact inline shell env assignments (e.g., `-e MINIO_ROOT_PASSWORD=secret`) without crossing
# whitespace or touching sed/python code strings that precede the key with punctuation.
_INLINE_ENV_PATTERN = re.compile(
    rf"(?i)(?:(?<=^)|(?<=[ \t]))"
    rf"(?P<prefix>(?:(?:-e|--env)[ \t]+)?[A-Za-z0-9_]*{_SENSITIVE_NAME}[A-Za-z0-9_]*=)"
    r"""(?P<value>\$\((?:'[^'\n]*'|"[^"\n]*"|[^()\n]|\([^()\n]*\))*\)|"[^"\n]*"|'[^'\n]*'|[^\s"'`;,]+)"""
)
_FLAG_PATTERN = re.compile(rf"(?i)(?P<prefix>--{_SENSITIVE_NAME}(?:=|[ \t]+))(?P<value>[^\s]+)")
_JSON_SECRET_PATTERN = re.compile(
    rf'(?i)(?P<prefix>"[^"\\]*{_SENSITIVE_NAME}[^"\\]*"\s*:\s*")'
    r'(?P<value>(?:\\.|[^"\\])*)"'
)
_REFERENCE_PATTERN = re.compile(
    r"^(?:\$\{[^}]+\}|\{\{[^}]+\}\}|<[^>]+>|\$[A-Za-z_][A-Za-z0-9_]*|\[REDACTED(?: [A-Z ]+)?\])$"
)
# Exempt only non-literal runtime secret generators (never arbitrary `$(echo secret)`).
_RUNTIME_GENERATOR_PATTERN = re.compile(
    r"^\$\((?:"
    r"openssl[ \t]+rand\b[^)\n]*|"
    r"uuidgen(?:\b[^)\n]*)?|"
    r"pwgen\b[^)\n]*|"
    r"(?:head|tr)\b[^)\n]*/dev/urandom[^)\n]*|"
    r"python3?[ \t]+-c[ \t]+['\"][^'\n\"]*secrets\.token_[^'\n\"]*['\"]"
    r")\)$"
)
_PRIVATE_KEY_BLOCK_PATTERN = re.compile(
    r"-----BEGIN [^-\n]*PRIVATE KEY-----.*?-----END [^-\n]*PRIVATE KEY-----",
    re.DOTALL,
)
_QUERY_SECRET_PATTERN = re.compile(rf"(?i)(?P<prefix>[?&]{_SENSITIVE_NAME}=)(?P<value>[^&\s]+)")
_BEARER_PATTERN = re.compile(r"(?i)(?P<prefix>\bBearer[ \t]+)(?P<value>[^\s]+)")
_JWT_PATTERN = re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\b")
_AWS_ACCESS_KEY_PATTERN = re.compile(r"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b")
_URL_USERINFO_PATTERN = re.compile(r"(?P<scheme>https?://)[^/\s@]+@", re.IGNORECASE)


_SENSITIVE_KEY_PATTERN = re.compile(rf"(?i){_SENSITIVE_NAME}")


def redact_field_value(key: str, value: str) -> str:
    """Redact a string field whose dict key names a secret, else redact secrets inside it."""
    if _SENSITIVE_KEY_PATTERN.search(key) and value and not _REFERENCE_PATTERN.fullmatch(value):
        return "[REDACTED]"
    return redact_secrets(value)


def redact_secrets(text: str) -> str:
    redacted = _PRIVATE_KEY_BLOCK_PATTERN.sub("[REDACTED PRIVATE KEY]", text)
    redacted = _JSON_SECRET_PATTERN.sub(_replace_json_value, redacted)
    redacted = _KEY_VALUE_PATTERN.sub(_replace_key_value, redacted)
    redacted = _INLINE_ENV_PATTERN.sub(_replace_flag, redacted)
    redacted = _FLAG_PATTERN.sub(_replace_flag, redacted)
    redacted = _QUERY_SECRET_PATTERN.sub(_replace_flag, redacted)
    redacted = _BEARER_PATTERN.sub(_replace_flag, redacted)
    redacted = _JWT_PATTERN.sub("[REDACTED JWT]", redacted)
    redacted = _URL_USERINFO_PATTERN.sub(r"\g<scheme>[REDACTED]@", redacted)
    return _AWS_ACCESS_KEY_PATTERN.sub("[REDACTED ACCESS KEY]", redacted)


_NON_SECRET_LITERALS = frozenset({"true", "false", "none", "null", "0", "1"})
# Keys ending in _file/_path/_dir hold filesystem paths (e.g. Docker *_FILE), not secret values.
_PATH_KEY_PATTERN = re.compile(r"(?i)[_-](?:file|path|dir)[ \t]*[:=][ \t]*$")
# Unquoted code expressions (e.g., `urllib.parse.quote(...)`, `os.environ['PW']`, `sys.argv[1]`)
# that transform or read runtime values rather than embedding a secret literal.
_CODE_EXPR_PATTERN = re.compile(
    r"^(?:[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)+(?:\(.*\)|\[.*\])"
    r"|[A-Za-z_][A-Za-z0-9_]*\[[^\]]+\])$"
)


def _is_non_literal(value: str) -> bool:
    return bool(
        _REFERENCE_PATTERN.fullmatch(value) or _RUNTIME_GENERATOR_PATTERN.fullmatch(value)
    )


def _is_unquoted_code_value(raw: str) -> bool:
    if not raw or raw[0] in "\"'" or raw[-1] in "\"'":
        return False
    return raw.lower() in _NON_SECRET_LITERALS or bool(_CODE_EXPR_PATTERN.fullmatch(raw))


def _replace_key_value(match: re.Match[str]) -> str:
    if _PATH_KEY_PATTERN.search(match.group("prefix")):
        return match.group(0)
    raw = match.group("value").strip()
    if _is_unquoted_code_value(raw):
        return match.group(0)
    value = raw.strip("\"'")
    if not value or _is_non_literal(value):
        return match.group(0)
    return f"{match.group('prefix')}[REDACTED]{match.group('suffix')}"


def _replace_flag(match: re.Match[str]) -> str:
    if _PATH_KEY_PATTERN.search(match.group("prefix")):
        return match.group(0)
    value = match.group("value").strip().strip("\"'")
    if _is_non_literal(value):
        return match.group(0)
    return f"{match.group('prefix')}[REDACTED]"


def _replace_json_value(match: re.Match[str]) -> str:
    if _REFERENCE_PATTERN.fullmatch(match.group("value")):
        return match.group(0)
    return f'{match.group("prefix")}[REDACTED]"'
