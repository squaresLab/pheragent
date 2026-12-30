from pheragent.deployment.redaction import redact_secrets


def test_redaction_covers_common_secret_forms() -> None:
    text = "\n".join(
        (
            "password=actual-password",
            "token=${TOKEN_REFERENCE}",
            "url=https://example.test/hook?access_key=actual-key&mode=test",
            "Authorization: Bearer bearer-value",
            "aws_access_key_id=AKIAIOSFODNN7EXAMPLE",
            "-----BEGIN PRIVATE KEY-----",
            "private-key-material",
            "-----END PRIVATE KEY-----",
        )
    )

    redacted = redact_secrets(text)

    assert "actual-password" not in redacted
    assert "actual-key" not in redacted
    assert "bearer-value" not in redacted
    assert "AKIAIOSFODNN7EXAMPLE" not in redacted
    assert "private-key-material" not in redacted
    assert "token=${TOKEN_REFERENCE}" in redacted
    assert "[REDACTED PRIVATE KEY]" in redacted


def test_redaction_removes_jwt_like_values() -> None:
    token = "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiJmaXh0dXJlIn0.signaturevalue"

    assert redact_secrets(f"value={token}") == "value=[REDACTED JWT]"


def test_redaction_removes_secret_values_in_json_model_output() -> None:
    assert redact_secrets('{"password":"private-value","token":"${TOKEN_REFERENCE}"}') == (
        '{"password":"[REDACTED]","token":"${TOKEN_REFERENCE}"}'
    )
    assert redact_secrets("https://user:password@example.org/repo.git") == (
        "https://[REDACTED]@example.org/repo.git"
    )


def test_redaction_preserves_code_editing_secret_keys_while_redacting_config_lines() -> None:
    python_edit = "p.write_text(s.replace(old, 'APP_SECRET: ' + secrets.token_hex(32), 1))"
    sed_edit = "sed -i 's/DB_PASSWORD=old/DB_PASSWORD=new/' .env"
    assert redact_secrets(python_edit) == python_edit
    assert redact_secrets(sed_edit) == sed_edit

    config = "\n".join(
        (
            "APP_SECRET=my-real-secret-123",
            "  db_password: hunter2",
            'export API_TOKEN="abc999"',
            "- CLIENT_SECRET=xyz",
        )
    )
    redacted = redact_secrets(config)
    for secret in ("my-real-secret-123", "hunter2", "abc999", "xyz"):
        assert secret not in redacted


def test_redaction_preserves_multiline_shell_and_runtime_secret_generators() -> None:
    script = "\n".join(
        (
            "MINIO_ROOT_PASSWORD=$(openssl rand -hex 32)",
            "export MINIO_ROOT_PASSWORD",
            "docker run -d --name minio -p 9000:9000 "
            '-e MINIO_ROOT_PASSWORD="$MINIO_ROOT_PASSWORD" minio:latest',
        )
    )
    assert redact_secrets(script) == script


def test_redaction_redacts_inline_env_secret_without_truncating_command() -> None:
    cmd = "docker run -d -p 9000:9000 -e MINIO_ROOT_PASSWORD=supersecret minio/minio server /data"
    assert redact_secrets(cmd) == (
        "docker run -d -p 9000:9000 -e MINIO_ROOT_PASSWORD=[REDACTED] minio/minio server /data"
    )
    assert redact_secrets("MINIO_ROOT_PASSWORD=$(echo hardcoded-secret)") == (
        "MINIO_ROOT_PASSWORD=[REDACTED]"
    )


def test_redaction_preserves_unquoted_code_expressions_and_booleans() -> None:
    snippet = "\n".join(
        (
            "password_found = False",
            "password_found = True",
            "password_count = 0",
            "ckan_password = urllib.parse.quote(value('CKAN_DB_PASSWORD'), safe='')",
            "db_password = os.environ['DB_PASSWORD']",
            "token = sys.argv[1]",
        )
    )
    assert redact_secrets(snippet) == snippet
    # Quoted or literal assignments must still be redacted.
    assert redact_secrets('password_found = "True"') == "password_found = [REDACTED]"
    assert redact_secrets("ckan_password = hunter2") == "ckan_password = [REDACTED]"
    # Path/file variables hold filesystem locations, not secret values.
    paths = "\n".join(
        (
            'password_file="$WORKSPACE/.keycloak-admin-password.$$"',
            "POSTGRES_PASSWORD_FILE=/run/secrets/db_password",
            "token_path: /var/run/secrets/token",
        )
    )
    assert redact_secrets(paths) == paths
