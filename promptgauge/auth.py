"""Bearer-token checks for the MCP server's HTTP transport (stdio needs none).

promptgauge is an OAuth 2.1 *resource server* here, as the MCP authorization spec
describes: it never issues tokens and never sees a password. A client gets a token
from your authorization server (Auth0, Okta, Keycloak, Entra ID, ...) and sends
`Authorization: Bearer <token>`; the server checks it and answers 401 with a
WWW-Authenticate header pointing at /.well-known/oauth-protected-resource when it
is missing or bad, so MCP clients can discover where to log in.

Two verifiers:

* StaticTokenVerifier: PG_MCP_TOKENS="tok1,tok2" (or a *_FILE / Docker secret).
  Simple shared secrets for a single user or a CI job. Every token has the scopes
  in PG_MCP_TOKEN_SCOPES (default "promptgauge:read").
* JWTVerifier: JWT access tokens signed by your issuer. Checks the signature
  against the issuer's JWKS, `iss`, `aud` (must be this server, so a token minted
  for another API is refused), `exp`/`nbf` with 60 s leeway, and scopes. Needs
  the optional PyJWT[crypto] dependency: pip install "promptgauge[auth]".

Auth0 setup (the tenant is an example):
    PG_OAUTH_ISSUER=https://YOUR-TENANT.us.auth0.com/
    PG_OAUTH_AUDIENCE=https://promptgauge.example.com/mcp   # the API Identifier in Auth0
Auth0 puts scopes in `scope` (space separated) and, with RBAC on, in
`permissions`; both are read.

Scopes: promptgauge:read for every read tool, promptgauge:write for run_comparison
(which also needs PG_MCP_ALLOW_WRITE=1 on the server).
"""

from __future__ import annotations

import hmac
import json
import os
import time
import urllib.request
from dataclasses import dataclass, field

from . import keys

READ_SCOPE = "promptgauge:read"
WRITE_SCOPE = "promptgauge:write"


@dataclass
class Principal:
    subject: str
    scopes: set[str] = field(default_factory=set)
    via: str = ""


class AuthError(Exception):
    """`error` follows RFC 6750: invalid_request, invalid_token or insufficient_scope."""

    def __init__(self, error: str, description: str, status: int = 401):
        self.error, self.description, self.status = error, description, status
        super().__init__(f"{error}: {description}")


class StaticTokenVerifier:
    def __init__(self, tokens: list[str], scopes: set[str] | None = None):
        self.tokens = [t for t in (t.strip() for t in tokens) if t]
        for t in self.tokens:
            keys.register_secret(t)
        self.scopes = scopes or {READ_SCOPE}

    @classmethod
    def from_env(cls) -> StaticTokenVerifier | None:
        raw = keys.get_key("PG_MCP_TOKENS")
        if not raw:
            return None
        scopes = set((os.environ.get("PG_MCP_TOKEN_SCOPES") or READ_SCOPE).split())
        return cls(raw.split(","), scopes)

    def verify(self, token: str) -> Principal:
        for i, t in enumerate(self.tokens):
            if hmac.compare_digest(token.encode(), t.encode()):
                return Principal(subject=f"static-token-{i + 1}", scopes=set(self.scopes), via="static")
        raise AuthError("invalid_token", "unknown token")


class JWTVerifier:
    """Validate JWT access tokens from an OAuth 2.1 / OIDC issuer.

    jwks may be passed directly (tests, air-gapped setups); otherwise it is fetched
    from jwks_url, or discovered from the issuer's metadata, and cached for
    cache_s seconds. An unknown `kid` triggers one refetch (key rotation)."""

    ALGORITHMS = ["RS256", "RS384", "RS512", "ES256", "ES384", "PS256"]

    def __init__(self, issuer: str, audience: str, jwks_url: str | None = None, jwks: dict | None = None,
                 algorithms: list[str] | None = None, leeway_s: int = 60, cache_s: int = 3600):
        try:
            import jwt  # noqa: F401
        except ImportError as e:  # pragma: no cover - depends on install
            raise RuntimeError('JWT validation needs PyJWT: pip install "promptgauge[auth]"') from e
        if not issuer.startswith("https://") and not issuer.startswith("http://localhost"):
            raise ValueError("the issuer must be an https:// URL")
        self.issuer, self.audience = issuer, audience
        self.jwks_url = jwks_url
        self.algorithms = algorithms or self.ALGORITHMS
        self.leeway_s, self.cache_s = leeway_s, cache_s
        self._jwks, self._fetched = jwks, time.time() if jwks else 0.0
        self._static_jwks = jwks is not None

    @classmethod
    def from_env(cls) -> JWTVerifier | None:
        issuer = os.environ.get("PG_OAUTH_ISSUER")
        if not issuer:
            return None
        audience = os.environ.get("PG_OAUTH_AUDIENCE")
        if not audience:
            raise ValueError("PG_OAUTH_AUDIENCE is required with PG_OAUTH_ISSUER (the identifier of this MCP server)")
        return cls(issuer, audience, jwks_url=os.environ.get("PG_OAUTH_JWKS_URL") or None)

    @staticmethod
    def _get_json(url: str) -> dict:
        if not url.startswith("https://") and not url.startswith("http://localhost"):
            raise AuthError("invalid_token", f"refusing non-https metadata URL {url}", 500)
        with urllib.request.urlopen(urllib.request.Request(url, headers={"Accept": "application/json"}),
                                    timeout=10) as r:
            return json.loads(r.read().decode("utf-8"))

    def discover_jwks_url(self) -> str:
        base = self.issuer.rstrip("/")
        for path in ("/.well-known/openid-configuration", "/.well-known/oauth-authorization-server"):
            try:
                meta = self._get_json(base + path)
                if meta.get("jwks_uri"):
                    return meta["jwks_uri"]
            except Exception:  # try the next metadata location
                continue
        return base + "/.well-known/jwks.json"  # Auth0's location

    def _load_jwks(self, force: bool = False) -> dict:
        if self._static_jwks and self._jwks is not None:
            return self._jwks
        if force or self._jwks is None or time.time() - self._fetched > self.cache_s:
            url = self.jwks_url or self.discover_jwks_url()
            self._jwks, self._fetched = self._get_json(url), time.time()
        assert self._jwks is not None
        return self._jwks

    def _key_for(self, kid: str | None):
        import jwt
        for force in (False, True):
            for k in self._load_jwks(force).get("keys", []):
                if kid is None or k.get("kid") == kid:
                    return jwt.PyJWK(k).key
            if self._static_jwks:
                break
        raise AuthError("invalid_token", "no matching signing key")

    def verify(self, token: str) -> Principal:
        import jwt
        try:
            header = jwt.get_unverified_header(token)
        except jwt.PyJWTError:
            raise AuthError("invalid_token", "malformed token") from None
        if header.get("alg") not in self.algorithms:
            raise AuthError("invalid_token", f"algorithm {header.get('alg')!r} not allowed")
        key = self._key_for(header.get("kid"))
        try:
            claims = jwt.decode(token, key, algorithms=self.algorithms, audience=self.audience,
                                issuer=self.issuer, leeway=self.leeway_s,
                                options={"require": ["exp", "iss", "aud"]})
        except jwt.ExpiredSignatureError:
            raise AuthError("invalid_token", "token expired") from None
        except jwt.InvalidAudienceError:
            raise AuthError("invalid_token", "token was not issued for this server (audience)") from None
        except jwt.InvalidIssuerError:
            raise AuthError("invalid_token", "wrong issuer") from None
        except jwt.PyJWTError as e:
            raise AuthError("invalid_token", type(e).__name__) from None
        scopes = set(str(claims.get("scope", "")).split())
        perms = claims.get("permissions")
        if isinstance(perms, list):
            scopes |= {str(p) for p in perms}
        return Principal(subject=str(claims.get("sub", "")), scopes=scopes, via="jwt")


class ChainVerifier:
    """Try each verifier in turn (static tokens first, then JWT)."""

    def __init__(self, verifiers: list):
        self.verifiers = [v for v in verifiers if v is not None]

    def __bool__(self) -> bool:
        return bool(self.verifiers)

    def verify(self, token: str) -> Principal:
        last: AuthError | None = None
        for v in self.verifiers:
            try:
                return v.verify(token)
            except AuthError as e:
                last = e
        raise last or AuthError("invalid_token", "no verifier configured")


def verifier_from_env() -> ChainVerifier:
    return ChainVerifier([StaticTokenVerifier.from_env(), JWTVerifier.from_env()])


def bearer_from_header(value: str | None) -> str:
    if not value:
        raise AuthError("invalid_request", "missing Authorization header")
    scheme, _, token = value.partition(" ")
    if scheme.lower() != "bearer" or not token.strip():
        raise AuthError("invalid_request", "expected 'Authorization: Bearer <token>'")
    return token.strip()


def protected_resource_metadata(resource: str) -> dict:
    """RFC 9728 document served at /.well-known/oauth-protected-resource."""
    issuers = [os.environ["PG_OAUTH_ISSUER"]] if os.environ.get("PG_OAUTH_ISSUER") else []
    return {
        "resource": resource,
        "authorization_servers": issuers,
        "scopes_supported": [READ_SCOPE, WRITE_SCOPE],
        "bearer_methods_supported": ["header"],
        "resource_name": "promptgauge MCP server",
    }


def www_authenticate(metadata_url: str, err: AuthError | None = None, scope: str | None = None) -> str:
    parts = [f'Bearer resource_metadata="{metadata_url}"']
    if err is not None and err.error != "invalid_request":
        parts.append(f'error="{err.error}"')
        parts.append('error_description="%s"' % err.description.replace('"', "'"))
    if scope:
        parts.append(f'scope="{scope}"')
    return ", ".join(parts)
