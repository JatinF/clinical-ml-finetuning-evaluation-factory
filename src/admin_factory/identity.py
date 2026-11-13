"""Synthetic bearer identities for the training factory. Not an external IdP."""

import secrets
from dataclasses import dataclass

from admin_factory.registry import RegistryError

TENANT = "SYN-TENANT-LEDGERADMIN"
KEL_ID = "SYN-USER-KEL"
VET_ID = "SYN-USER-VET"
KEL_TOKEN = "lab-kel"
VET_TOKEN = "lab-vet"


@dataclass(frozen=True)
class Actor:
    user_id: str
    role: str
    tenant_id: str
    scopes: frozenset[str]


_FIXTURES: tuple[tuple[str, Actor], ...] = (
    (KEL_TOKEN, Actor(KEL_ID, "trainer", TENANT, frozenset({"train.run", "eval.run"}))),
    (
        VET_TOKEN,
        Actor(VET_ID, "promoter", TENANT, frozenset({"registry.promote", "eval.run"})),
    ),
)


def _matches(presented: str, expected: str) -> bool:
    if len(presented) != len(expected):
        return False
    return secrets.compare_digest(presented, expected)


def require_actor(token: str | None) -> Actor:
    if token is None or token.strip() == "":
        raise RegistryError("unauthorized", "bearer token required", 401)
    for expected, actor in _FIXTURES:
        if _matches(token.strip(), expected):
            return actor
    raise RegistryError("unauthorized", "unknown token", 401)


def require_scope(actor: Actor, scope: str) -> None:
    if scope not in actor.scopes:
        raise RegistryError("forbidden", "scope not permitted", 403)
