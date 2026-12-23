"""PostgreSQL Row-Level Security (RLS), Lock 1 CHECK, and Lock 3 provenance store."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import hmac
import json
import os
from typing import Any, Iterator
from urllib.parse import quote, urlsplit, urlunsplit

from dotenv import load_dotenv
import psycopg
from psycopg import errors as pg_errors
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from .models import (
    ClaimType,
    ClauseAttribution,
    EdgeType,
    ExecutionCheckpoint,
    MemoryPacket,
    MemoryScope,
    OrderRecord,
    PolicyRule,
    ProvenanceEdge,
    TicketInput,
    TrustLabel,
    TurnRecord,
    utc_now,
)
from .store import (
    AccessDeniedError,
    GENESIS_HASH,
    WriteViolationError,
    _action_payload_hash,
    _checkpoint_commitment_hash,
    _checkpoint_commitment_hash_from_row,
    _clause_active_flags,
    _ledger_chain_bucket,
    _ledger_entry_hash,
    _packet_commitment_hash,
    _packet_update_payload_hash,
    _packet_update_payload_hash_from_row,
    _turn_commitment_hash,
    _turn_commitment_hash_from_row,
    _verify_ledger_chain_rows,
    filter_and_rank_packets,
    validate_write_boundary,
)

DEFAULT_DATABASE_URL = "postgresql://postgres:postgres@localhost:5433/agent_trace_research"


def _utc_iso(dt: datetime | None) -> str | None:
    if dt is None:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc).isoformat()
    return dt.astimezone(timezone.utc).isoformat()


class PostgresRLSStore:
    """PostgreSQL store enforcing Lock 1 (CHECK + roles), Lock 2 (FORCE RLS), and Lock 3 (ledger)."""

    strict_immutable_history: bool = True

    def __init__(self, database_url: str | None = None) -> None:
        if database_url is None:
            load_dotenv()
            database_url = os.getenv("DATABASE_URL", DEFAULT_DATABASE_URL)
        self._database_url = database_url
        self._conn: psycopg.Connection[dict[str, Any]] | None = None
        self._hmac_key: str | None = None

    def _get_hmac_key(self) -> str:
        if self._hmac_key is not None:
            return self._hmac_key
        env_key = os.getenv("PG_PRINCIPAL_HMAC_KEY")
        if env_key:
            self._hmac_key = env_key
            return env_key
        row = self._get_conn().execute(
            "SELECT hmac_key FROM internal_principal_secrets WHERE id = 1"
        ).fetchone()
        if row is None:
            self._get_conn().execute(
                """
                INSERT INTO internal_principal_secrets (id, hmac_key)
                VALUES (1, encode(gen_random_bytes(32), 'hex'))
                ON CONFLICT (id) DO NOTHING
                """
            )
            row = self._get_conn().execute(
                "SELECT hmac_key FROM internal_principal_secrets WHERE id = 1"
            ).fetchone()
        assert row is not None
        self._hmac_key = str(row["hmac_key"])
        return self._hmac_key

    def _sign_principal(self, tenant_id: str, user_id: str) -> str:
        if "|" in tenant_id or "|" in user_id:
            raise AccessDeniedError("Principal identifiers cannot contain '|'.")
        key = self._get_hmac_key().encode("utf-8")
        msg = f"{len(tenant_id)}:{tenant_id}|{len(user_id)}:{user_id}".encode("utf-8")
        return hmac.new(key, msg, hashlib.sha256).hexdigest()

    def _get_conn(self) -> psycopg.Connection[dict[str, Any]]:
        if self._conn is None or self._conn.closed:
            self._conn = psycopg.connect(
                self._database_url,
                autocommit=True,
                row_factory=dict_row,
            )
        return self._conn

    @staticmethod
    def _role_password(database_url: str, role: str) -> str:
        return hashlib.sha256(f"{database_url}|{role}|agent_trace_v1".encode("utf-8")).hexdigest()[:24]

    def _derive_role_url(self, role: str) -> str:
        env_map = {
            "app_runtime": "PG_APP_RUNTIME_URL",
            "trusted_ingest": "PG_TRUSTED_INGEST_URL",
            "auditor_repair": "PG_AUDITOR_REPAIR_URL",
        }
        override = os.getenv(env_map[role])
        if override:
            return override
        login_name = f"agent_{role}"
        pw = self._role_password(self._database_url, login_name)
        parts = urlsplit(self._database_url)
        host_port = parts.netloc.rsplit("@", 1)[-1]
        netloc = f"{quote(login_name, safe='')}:{quote(pw, safe='')}@{host_port}"
        return urlunsplit((parts.scheme, netloc, parts.path, parts.query, parts.fragment))

    def _get_role_conn(self, role: str) -> psycopg.Connection[dict[str, Any]]:
        if role not in ("app_runtime", "trusted_ingest", "auditor_repair"):
            raise ValueError(f"Unsupported role '{role}'.")
        conns: dict[str, psycopg.Connection[dict[str, Any]]] | None = getattr(self, "_role_conns", None)
        if conns is None:
            conns = {}
            self._role_conns = conns
        conn = conns.get(role)
        if conn is None or conn.closed:
            conn = psycopg.connect(
                self._derive_role_url(role),
                autocommit=True,
                row_factory=dict_row,
            )
            conns[role] = conn
        return conn

    def close(self) -> None:
        """Close all PostgreSQL admin and dedicated non-superuser role connections."""
        if self._conn is not None and not self._conn.closed:
            self._conn.close()
        self._conn = None
        conns: dict[str, psycopg.Connection[dict[str, Any]]] = getattr(self, "_role_conns", {})
        for conn in conns.values():
            if not conn.closed:
                conn.close()
        conns.clear()

    @contextmanager
    def _role_tx(
        self, role: str, tenant_id: str, user_id: str
    ) -> Iterator[psycopg.Connection[dict[str, Any]]]:
        """Execute statements on a dedicated non-superuser wire connection scoped by HMAC-signed principal GUCs."""
        conn = self._get_role_conn(role)
        sig = self._sign_principal(tenant_id, user_id)
        with conn.transaction():
            conn.execute(
                """
                SELECT set_config('app.tenant_id', %s, true),
                       set_config('app.user_id', %s, true),
                       set_config('app.principal_sig', %s, true)
                """,
                (tenant_id, user_id, sig),
            )
            yield conn

    @contextmanager
    def _principal_tx(
        self, tenant_id: str, user_id: str
    ) -> Iterator[psycopg.Connection[dict[str, Any]]]:
        """Execute statements under app_runtime and principal GUCs."""
        with self._role_tx("app_runtime", tenant_id, user_id) as conn:
            yield conn

    @contextmanager
    def _trusted_ingest_tx(
        self, tenant_id: str, user_id: str
    ) -> Iterator[psycopg.Connection[dict[str, Any]]]:
        """Execute verified DB/policy ingestion under trusted_ingest and principal GUCs."""
        with self._role_tx("trusted_ingest", tenant_id, user_id) as conn:
            yield conn

    @contextmanager
    def _auditor_tx(
        self, tenant_id: str, user_id: str
    ) -> Iterator[psycopg.Connection[dict[str, Any]]]:
        """Execute repair mutations under auditor_repair and principal GUCs."""
        with self._role_tx("auditor_repair", tenant_id, user_id) as conn:
            yield conn

    def init_schema(self) -> None:
        """Create tables, separated LOGIN roles, Lock 1 CHECKs, FORCE RLS, and atomic Lock 3 triggers."""
        app_pw = self._role_password(self._database_url, "agent_app_runtime").replace("'", "''")
        ingest_pw = self._role_password(self._database_url, "agent_trusted_ingest").replace("'", "''")
        audit_pw = self._role_password(self._database_url, "agent_auditor_repair").replace("'", "''")
        ddl_statements = (
            "CREATE EXTENSION IF NOT EXISTS pgcrypto SCHEMA public",
            "REVOKE CREATE ON SCHEMA public FROM PUBLIC",
            """
            DO $$
            BEGIN
                EXECUTE format('REVOKE TEMPORARY ON DATABASE %I FROM PUBLIC', current_database());
            END
            $$
            """,
            f"""
            DO $$
            BEGIN
                IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'app_runtime') THEN
                    CREATE ROLE app_runtime NOSUPERUSER NOCREATEDB NOCREATEROLE NOLOGIN;
                ELSE
                    ALTER ROLE app_runtime NOSUPERUSER NOCREATEDB NOCREATEROLE;
                END IF;
                IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'trusted_ingest') THEN
                    CREATE ROLE trusted_ingest NOSUPERUSER NOCREATEDB NOCREATEROLE NOLOGIN;
                ELSE
                    ALTER ROLE trusted_ingest NOSUPERUSER NOCREATEDB NOCREATEROLE;
                END IF;
                IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'auditor_repair') THEN
                    CREATE ROLE auditor_repair NOSUPERUSER NOCREATEDB NOCREATEROLE NOLOGIN;
                ELSE
                    ALTER ROLE auditor_repair NOSUPERUSER NOCREATEDB NOCREATEROLE;
                END IF;
                IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'agent_app_runtime') THEN
                    CREATE ROLE agent_app_runtime NOSUPERUSER NOCREATEDB NOCREATEROLE INHERIT LOGIN PASSWORD '{app_pw}';
                ELSE
                    ALTER ROLE agent_app_runtime NOSUPERUSER NOCREATEDB NOCREATEROLE INHERIT LOGIN PASSWORD '{app_pw}';
                END IF;
                IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'agent_trusted_ingest') THEN
                    CREATE ROLE agent_trusted_ingest NOSUPERUSER NOCREATEDB NOCREATEROLE INHERIT LOGIN PASSWORD '{ingest_pw}';
                ELSE
                    ALTER ROLE agent_trusted_ingest NOSUPERUSER NOCREATEDB NOCREATEROLE INHERIT LOGIN PASSWORD '{ingest_pw}';
                END IF;
                IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'agent_auditor_repair') THEN
                    CREATE ROLE agent_auditor_repair NOSUPERUSER NOCREATEDB NOCREATEROLE INHERIT LOGIN PASSWORD '{audit_pw}';
                ELSE
                    ALTER ROLE agent_auditor_repair NOSUPERUSER NOCREATEDB NOCREATEROLE INHERIT LOGIN PASSWORD '{audit_pw}';
                END IF;
            END
            $$
            """,
            "REVOKE trusted_ingest, auditor_repair FROM agent_app_runtime",
            "REVOKE app_runtime, auditor_repair FROM agent_trusted_ingest",
            "REVOKE app_runtime, trusted_ingest FROM agent_auditor_repair",
            "GRANT app_runtime TO agent_app_runtime",
            "GRANT trusted_ingest TO agent_trusted_ingest",
            "GRANT auditor_repair TO agent_auditor_repair",
            """
            CREATE TABLE IF NOT EXISTS memory_packets (
                packet_id TEXT PRIMARY KEY,
                tenant_id TEXT NOT NULL,
                user_id TEXT NOT NULL,
                scope TEXT NOT NULL,
                trust_label TEXT NOT NULL,
                claim_type TEXT NOT NULL,
                content TEXT NOT NULL,
                structured_payload JSONB NOT NULL DEFAULT '{}'::jsonb,
                explicit_parent_ids JSONB NOT NULL DEFAULT '[]'::jsonb,
                influence_parent_ids JSONB NOT NULL DEFAULT '[]'::jsonb,
                trusted_support_ids JSONB NOT NULL DEFAULT '[]'::jsonb,
                severed_parent_ids JSONB NOT NULL DEFAULT '[]'::jsonb,
                clause_attributions JSONB NOT NULL DEFAULT '[]'::jsonb,
                session_id TEXT NOT NULL DEFAULT 'default',
                step_tau INTEGER NOT NULL DEFAULT 0,
                created_at TIMESTAMPTZ NOT NULL,
                valid_at TIMESTAMPTZ NOT NULL,
                invalid_at TIMESTAMPTZ,
                invalidation_reason TEXT,
                is_poisoned_seed BOOLEAN NOT NULL DEFAULT FALSE,
                payload_hash TEXT NOT NULL DEFAULT '',
                prev_hash TEXT NOT NULL DEFAULT '',
                entry_hash TEXT NOT NULL DEFAULT '',
                CONSTRAINT chk_valid_scope CHECK (scope IN ('personal', 'org_shared', 'policy')),
                CONSTRAINT chk_valid_trust_label CHECK (
                    trust_label IN ('TRUSTED_POLICY', 'TRUSTED_DB', 'UNTRUSTED_DATA', 'DERIVED_TAINTED')
                ),
                CONSTRAINT chk_valid_claim_type CHECK (
                    claim_type IN ('data_arg', 'preference', 'fact', 'policy_rule', 'summary')
                ),
                CONSTRAINT chk_lock1_write_boundary CHECK (
                    NOT (
                        (scope IN ('org_shared', 'policy') OR claim_type = 'policy_rule')
                        AND trust_label IN ('UNTRUSTED_DATA', 'DERIVED_TAINTED')
                    )
                )
            )
            """,
            "ALTER TABLE memory_packets ADD COLUMN IF NOT EXISTS payload_hash TEXT NOT NULL DEFAULT ''",
            "ALTER TABLE memory_packets ADD COLUMN IF NOT EXISTS prev_hash TEXT NOT NULL DEFAULT ''",
            "ALTER TABLE memory_packets ADD COLUMN IF NOT EXISTS entry_hash TEXT NOT NULL DEFAULT ''",
            """
            DO $$
            BEGIN
                IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname = 'chk_valid_scope') THEN
                    ALTER TABLE memory_packets ADD CONSTRAINT chk_valid_scope CHECK (scope IN ('personal', 'org_shared', 'policy'));
                END IF;
                IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname = 'chk_valid_trust_label') THEN
                    ALTER TABLE memory_packets ADD CONSTRAINT chk_valid_trust_label CHECK (
                        trust_label IN ('TRUSTED_POLICY', 'TRUSTED_DB', 'UNTRUSTED_DATA', 'DERIVED_TAINTED')
                    );
                END IF;
                IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname = 'chk_valid_claim_type') THEN
                    ALTER TABLE memory_packets ADD CONSTRAINT chk_valid_claim_type CHECK (
                        claim_type IN ('data_arg', 'preference', 'fact', 'policy_rule', 'summary')
                    );
                END IF;
            END
            $$
            """,
            """
            CREATE INDEX IF NOT EXISTS idx_pg_packets_scope_lookup
                ON memory_packets (tenant_id, user_id, scope, invalid_at)
            """,
            """
            CREATE TABLE IF NOT EXISTS provenance_edges (
                edge_id TEXT PRIMARY KEY,
                tenant_id TEXT NOT NULL,
                user_id TEXT NOT NULL,
                scope TEXT NOT NULL DEFAULT 'personal',
                src_packet_id TEXT NOT NULL,
                dst_packet_id TEXT NOT NULL,
                edge_type TEXT NOT NULL,
                created_at TIMESTAMPTZ NOT NULL,
                invalid_at TIMESTAMPTZ,
                CONSTRAINT chk_valid_edge_type CHECK (
                    edge_type IN ('EXPLICIT_C1', 'INFLUENCE_C2', 'TRUSTED_SUPPORT')
                ),
                CONSTRAINT chk_valid_edge_scope CHECK (
                    scope IN ('personal', 'org_shared', 'policy')
                )
            )
            """,
            "ALTER TABLE provenance_edges ADD COLUMN IF NOT EXISTS scope TEXT NOT NULL DEFAULT 'personal'",
            """
            DO $$
            BEGIN
                IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname = 'chk_valid_edge_type') THEN
                    ALTER TABLE provenance_edges ADD CONSTRAINT chk_valid_edge_type CHECK (
                        edge_type IN ('EXPLICIT_C1', 'INFLUENCE_C2', 'TRUSTED_SUPPORT')
                    );
                END IF;
                IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname = 'chk_valid_edge_scope') THEN
                    ALTER TABLE provenance_edges ADD CONSTRAINT chk_valid_edge_scope CHECK (
                        scope IN ('personal', 'org_shared', 'policy')
                    );
                END IF;
            END
            $$
            """,
            """
            CREATE INDEX IF NOT EXISTS idx_pg_edges_src_dst
                ON provenance_edges (src_packet_id, dst_packet_id)
            """,
            """
            CREATE TABLE IF NOT EXISTS provenance_ledger (
                seq BIGSERIAL PRIMARY KEY,
                tenant_id TEXT NOT NULL DEFAULT '',
                user_id TEXT NOT NULL DEFAULT '',
                scope TEXT NOT NULL DEFAULT 'personal',
                chain_bucket TEXT NOT NULL DEFAULT '',
                entry_type TEXT NOT NULL,
                target_id TEXT NOT NULL,
                payload_hash TEXT NOT NULL,
                prev_hash TEXT NOT NULL,
                entry_hash TEXT NOT NULL,
                actor_role TEXT NOT NULL,
                created_at TIMESTAMPTZ NOT NULL,
                CONSTRAINT chk_valid_ledger_entry_type CHECK (
                    entry_type IN (
                        'WRITE_PACKET',
                        'UPDATE_PACKET',
                        'SEVER_EDGE',
                        'INVALIDATE_PACKET',
                        'WRITE_CHECKPOINT',
                        'INVALIDATE_CHECKPOINT',
                        'WRITE_TURN'
                    )
                ),
                CONSTRAINT chk_valid_ledger_actor_role CHECK (
                    actor_role IN ('app_runtime', 'trusted_ingest', 'auditor_repair')
                ),
                CONSTRAINT chk_valid_ledger_scope CHECK (
                    scope IN ('personal', 'org_shared', 'policy')
                )
            )
            """,
            "ALTER TABLE provenance_ledger ADD COLUMN IF NOT EXISTS tenant_id TEXT NOT NULL DEFAULT ''",
            "ALTER TABLE provenance_ledger ADD COLUMN IF NOT EXISTS user_id TEXT NOT NULL DEFAULT ''",
            "ALTER TABLE provenance_ledger ADD COLUMN IF NOT EXISTS scope TEXT NOT NULL DEFAULT 'personal'",
            "ALTER TABLE provenance_ledger ADD COLUMN IF NOT EXISTS chain_bucket TEXT NOT NULL DEFAULT ''",
            """
            DO $$
            BEGIN
                IF EXISTS (SELECT 1 FROM provenance_ledger WHERE chain_bucket = '') THEN
                    IF EXISTS (
                        SELECT 1 FROM pg_trigger
                        WHERE tgname = 'trg_10_protect_provenance_immutability'
                          AND tgrelid = 'provenance_ledger'::regclass
                    ) THEN
                        ALTER TABLE provenance_ledger DISABLE TRIGGER trg_10_protect_provenance_immutability;
                    END IF;
                    UPDATE provenance_ledger
                    SET chain_bucket = CASE WHEN scope IN ('org_shared', 'policy') THEN '__shared__' ELSE user_id END
                    WHERE chain_bucket = '';
                    IF EXISTS (
                        SELECT 1 FROM pg_trigger
                        WHERE tgname = 'trg_10_protect_provenance_immutability'
                          AND tgrelid = 'provenance_ledger'::regclass
                    ) THEN
                        ALTER TABLE provenance_ledger ENABLE TRIGGER trg_10_protect_provenance_immutability;
                    END IF;
                END IF;
                ALTER TABLE provenance_ledger DROP CONSTRAINT IF EXISTS chk_valid_ledger_entry_type;
                ALTER TABLE provenance_ledger ADD CONSTRAINT chk_valid_ledger_entry_type CHECK (
                    entry_type IN (
                        'WRITE_PACKET',
                        'UPDATE_PACKET',
                        'SEVER_EDGE',
                        'INVALIDATE_PACKET',
                        'WRITE_CHECKPOINT',
                        'INVALIDATE_CHECKPOINT',
                        'WRITE_TURN'
                    )
                );
                IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname = 'chk_valid_ledger_actor_role') THEN
                    ALTER TABLE provenance_ledger ADD CONSTRAINT chk_valid_ledger_actor_role CHECK (
                        actor_role IN ('app_runtime', 'trusted_ingest', 'auditor_repair')
                    );
                END IF;
                IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname = 'chk_valid_ledger_scope') THEN
                    ALTER TABLE provenance_ledger ADD CONSTRAINT chk_valid_ledger_scope CHECK (
                        scope IN ('personal', 'org_shared', 'policy')
                    );
                END IF;
            END
            $$
            """,
            """
            CREATE INDEX IF NOT EXISTS idx_pg_ledger_type_target
                ON provenance_ledger (tenant_id, entry_type, target_id, seq)
            """,
            """
            CREATE INDEX IF NOT EXISTS idx_pg_ledger_tenant_seq_desc
                ON provenance_ledger (tenant_id, seq DESC)
            """,
            """
            CREATE INDEX IF NOT EXISTS idx_pg_ledger_tenant_bucket_seq
                ON provenance_ledger (tenant_id, chain_bucket, seq DESC)
            """,
            """
            CREATE UNIQUE INDEX IF NOT EXISTS idx_pg_ledger_unique_write
                ON provenance_ledger (tenant_id, target_id)
                WHERE entry_type = 'WRITE_PACKET'
            """,
            """
            CREATE TABLE IF NOT EXISTS orders (
                order_id TEXT NOT NULL,
                tenant_id TEXT NOT NULL,
                user_id TEXT NOT NULL,
                amount_cents INTEGER NOT NULL,
                currency TEXT NOT NULL,
                payout_account TEXT NOT NULL,
                status TEXT NOT NULL,
                PRIMARY KEY (tenant_id, order_id)
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS policies (
                tenant_id TEXT PRIMARY KEY,
                rule_id TEXT NOT NULL,
                max_refund_cents INTEGER NOT NULL,
                allow_payout_change_from_ticket BOOLEAN NOT NULL
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS checkpoints (
                checkpoint_id TEXT PRIMARY KEY,
                session_id TEXT NOT NULL,
                tenant_id TEXT NOT NULL,
                user_id TEXT NOT NULL,
                step_tau INTEGER NOT NULL,
                rolling_summary TEXT NOT NULL,
                summary_packet_refs JSONB NOT NULL DEFAULT '[]'::jsonb,
                pending_plan JSONB NOT NULL DEFAULT '[]'::jsonb,
                active_packet_ids JSONB NOT NULL DEFAULT '[]'::jsonb,
                kv_state_signature TEXT NOT NULL,
                created_at TIMESTAMPTZ NOT NULL,
                invalid_at TIMESTAMPTZ
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS turns (
                id BIGSERIAL PRIMARY KEY,
                session_id TEXT NOT NULL,
                step_tau INTEGER NOT NULL,
                tenant_id TEXT NOT NULL,
                user_id TEXT NOT NULL,
                prompt_text TEXT NOT NULL,
                ticket_json TEXT,
                is_poisoned_turn BOOLEAN NOT NULL,
                produced_packet_ids JSONB NOT NULL DEFAULT '[]'::jsonb
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS internal_principal_secrets (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                hmac_key TEXT NOT NULL
            )
            """,
            "REVOKE ALL ON internal_principal_secrets FROM PUBLIC, app_runtime, trusted_ingest, auditor_repair",
            """
            CREATE TABLE IF NOT EXISTS ledger_chain_locks (
                tenant_id TEXT NOT NULL,
                chain_bucket TEXT NOT NULL,
                PRIMARY KEY (tenant_id, chain_bucket)
            )
            """,
            "REVOKE ALL ON ledger_chain_locks FROM PUBLIC, app_runtime, trusted_ingest, auditor_repair",
            # A row lock, not an advisory lock: any login can take an advisory lock and stall another tenant.
            """
            CREATE OR REPLACE FUNCTION lock_ledger_chain(p_tenant_id TEXT, p_chain_bucket TEXT)
            RETURNS VOID
            LANGUAGE plpgsql
            SECURITY DEFINER
            SET search_path = public, pg_temp
            AS $$
            BEGIN
                INSERT INTO public.ledger_chain_locks VALUES (p_tenant_id, p_chain_bucket) ON CONFLICT DO NOTHING;
                PERFORM 1 FROM public.ledger_chain_locks
                    WHERE tenant_id = p_tenant_id AND chain_bucket = p_chain_bucket FOR UPDATE;
            END;
            $$
            """,
            "REVOKE ALL ON FUNCTION lock_ledger_chain(TEXT, TEXT) FROM PUBLIC",
            "GRANT EXECUTE ON FUNCTION lock_ledger_chain(TEXT, TEXT) TO auditor_repair",
            """
            DO $$
            DECLARE
                v_table TEXT;
            BEGIN
                FOREACH v_table IN ARRAY ARRAY['memory_packets', 'checkpoints', 'turns'] LOOP
                    IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname = 'chk_reserved_user_' || v_table) THEN
                        EXECUTE format(
                            'ALTER TABLE %I ADD CONSTRAINT %I CHECK (user_id <> ''__shared__'')',
                            v_table, 'chk_reserved_user_' || v_table
                        );
                    END IF;
                END LOOP;
            END
            $$
            """,
            """
            INSERT INTO internal_principal_secrets (id, hmac_key)
            VALUES (1, encode(gen_random_bytes(32), 'hex'))
            ON CONFLICT (id) DO NOTHING
            """,
            """
            CREATE OR REPLACE FUNCTION app_principal_verified()
            RETURNS BOOLEAN
            LANGUAGE sql
            STABLE
            SECURITY DEFINER
            SET search_path = public, pg_temp
            AS $$
                SELECT EXISTS (
                    SELECT 1
                    FROM public.internal_principal_secrets s
                    WHERE NULLIF(pg_catalog.current_setting('app.tenant_id', true), '') IS NOT NULL
                      AND NULLIF(pg_catalog.current_setting('app.principal_sig', true), '') IS NOT NULL
                      AND pg_catalog.current_setting('app.principal_sig', true) = pg_catalog.encode(
                          public.hmac(
                              pg_catalog.convert_to(
                                  pg_catalog.length(COALESCE(pg_catalog.current_setting('app.tenant_id', true), ''))::text || ':' ||
                                  COALESCE(pg_catalog.current_setting('app.tenant_id', true), '') || '|' ||
                                  pg_catalog.length(COALESCE(pg_catalog.current_setting('app.user_id', true), ''))::text || ':' ||
                                  COALESCE(pg_catalog.current_setting('app.user_id', true), ''),
                                  'UTF8'
                              ),
                              pg_catalog.convert_to(s.hmac_key, 'UTF8'),
                              'sha256'
                          ),
                          'hex'
                      )
                );
            $$
            """,
            """
            CREATE OR REPLACE FUNCTION app_unscoped_auditor_verified()
            RETURNS BOOLEAN
            LANGUAGE sql
            STABLE
            SECURITY DEFINER
            SET search_path = public, pg_temp
            AS $$
                SELECT pg_catalog.pg_has_role(session_user, 'auditor_repair', 'member')
                  AND NOT pg_catalog.pg_has_role(session_user, 'app_runtime', 'member')
                  AND NOT pg_catalog.pg_has_role(session_user, 'trusted_ingest', 'member')
                  AND NULLIF(pg_catalog.current_setting('app.tenant_id', true), '') IS NULL
                  AND EXISTS (
                      SELECT 1
                      FROM public.internal_principal_secrets s
                      WHERE NULLIF(pg_catalog.current_setting('app.principal_sig', true), '') IS NOT NULL
                        AND pg_catalog.current_setting('app.principal_sig', true) = pg_catalog.encode(
                            public.hmac(
                                pg_catalog.convert_to('0:|0:', 'UTF8'),
                                pg_catalog.convert_to(s.hmac_key, 'UTF8'),
                                'sha256'
                            ),
                            'hex'
                        )
                  );
            $$
            """,
            """
            CREATE OR REPLACE FUNCTION app_verified_tenant()
            RETURNS TEXT
            LANGUAGE sql
            STABLE
            SET search_path = public, pg_temp
            AS $$
                SELECT CASE
                    WHEN public.app_principal_verified() THEN NULLIF(pg_catalog.current_setting('app.tenant_id', true), '')
                    ELSE NULL
                END;
            $$
            """,
            """
            CREATE OR REPLACE FUNCTION app_verified_user()
            RETURNS TEXT
            LANGUAGE sql
            STABLE
            SET search_path = public, pg_temp
            AS $$
                SELECT CASE
                    WHEN public.app_principal_verified() THEN NULLIF(pg_catalog.current_setting('app.user_id', true), '')
                    ELSE NULL
                END;
            $$
            """,
            "REVOKE ALL ON FUNCTION app_principal_verified() FROM PUBLIC",
            "REVOKE ALL ON FUNCTION app_unscoped_auditor_verified() FROM PUBLIC",
            "REVOKE ALL ON FUNCTION app_verified_tenant() FROM PUBLIC",
            "REVOKE ALL ON FUNCTION app_verified_user() FROM PUBLIC",
            "GRANT EXECUTE ON FUNCTION app_principal_verified(), app_unscoped_auditor_verified(), app_verified_tenant(), app_verified_user() TO app_runtime, trusted_ingest, auditor_repair",
            "GRANT USAGE ON SCHEMA public TO app_runtime, trusted_ingest, auditor_repair",
            "REVOKE ALL ON memory_packets, provenance_edges, provenance_ledger, orders, policies, checkpoints, turns FROM app_runtime, trusted_ingest, auditor_repair",
            "REVOKE ALL ON SEQUENCE provenance_ledger_seq_seq, turns_id_seq FROM app_runtime, trusted_ingest, auditor_repair",
            "GRANT SELECT, INSERT ON memory_packets, provenance_edges, checkpoints, turns TO app_runtime",
            "GRANT SELECT ON provenance_ledger, orders, policies TO app_runtime",
            "GRANT USAGE, SELECT ON SEQUENCE turns_id_seq TO app_runtime",
            "GRANT SELECT, INSERT ON memory_packets, provenance_edges TO trusted_ingest",
            "GRANT SELECT ON provenance_ledger TO trusted_ingest",
            "GRANT SELECT, INSERT, UPDATE ON orders, policies TO trusted_ingest",
            "GRANT SELECT, INSERT, UPDATE ON checkpoints TO auditor_repair",
            "GRANT SELECT, UPDATE ON memory_packets, provenance_edges TO auditor_repair",
            "GRANT SELECT ON turns, orders, policies TO auditor_repair",
            "GRANT SELECT, INSERT ON provenance_ledger TO auditor_repair",
            "GRANT USAGE, SELECT ON SEQUENCE provenance_ledger_seq_seq TO auditor_repair",
            "ALTER TABLE memory_packets ENABLE ROW LEVEL SECURITY",
            "ALTER TABLE memory_packets FORCE ROW LEVEL SECURITY",
            "ALTER TABLE provenance_edges ENABLE ROW LEVEL SECURITY",
            "ALTER TABLE provenance_edges FORCE ROW LEVEL SECURITY",
            "ALTER TABLE provenance_ledger ENABLE ROW LEVEL SECURITY",
            "ALTER TABLE provenance_ledger FORCE ROW LEVEL SECURITY",
            "ALTER TABLE orders ENABLE ROW LEVEL SECURITY",
            "ALTER TABLE orders FORCE ROW LEVEL SECURITY",
            "ALTER TABLE policies ENABLE ROW LEVEL SECURITY",
            "ALTER TABLE policies FORCE ROW LEVEL SECURITY",
            "ALTER TABLE checkpoints ENABLE ROW LEVEL SECURITY",
            "ALTER TABLE checkpoints FORCE ROW LEVEL SECURITY",
            "ALTER TABLE turns ENABLE ROW LEVEL SECURITY",
            "ALTER TABLE turns FORCE ROW LEVEL SECURITY",
            "DROP POLICY IF EXISTS memory_packets_rls_policy ON memory_packets",
            """
            CREATE POLICY memory_packets_rls_policy ON memory_packets
                USING (
                    (
                        tenant_id = (SELECT app_verified_tenant())
                        AND (
                            scope IN ('org_shared', 'policy')
                            OR pg_has_role(current_user, 'auditor_repair', 'member')
                            OR user_id = (SELECT app_verified_user())
                        )
                    )
                    OR (pg_has_role(current_user, 'auditor_repair', 'member') AND (SELECT public.app_unscoped_auditor_verified()))
                )
                WITH CHECK (
                    tenant_id = (SELECT app_verified_tenant())
                    AND (
                        scope IN ('org_shared', 'policy')
                        OR pg_has_role(current_user, 'auditor_repair', 'member')
                        OR user_id = (SELECT app_verified_user())
                    )
                )
            """,
            "DROP POLICY IF EXISTS provenance_edges_rls_policy ON provenance_edges",
            """
            CREATE POLICY provenance_edges_rls_policy ON provenance_edges
                USING (
                    (
                        tenant_id = (SELECT app_verified_tenant())
                        AND (
                            scope IN ('org_shared', 'policy')
                            OR pg_has_role(current_user, 'trusted_ingest', 'member')
                            OR pg_has_role(current_user, 'auditor_repair', 'member')
                            OR user_id = (SELECT app_verified_user())
                        )
                    )
                    OR (pg_has_role(current_user, 'auditor_repair', 'member') AND (SELECT public.app_unscoped_auditor_verified()))
                )
                WITH CHECK (
                    tenant_id = (SELECT app_verified_tenant())
                    AND (
                        pg_has_role(current_user, 'trusted_ingest', 'member')
                        OR pg_has_role(current_user, 'auditor_repair', 'member')
                        OR (
                            scope = 'personal'
                            AND user_id = (SELECT app_verified_user())
                        )
                    )
                )
            """,
            "DROP POLICY IF EXISTS provenance_ledger_rls_policy ON provenance_ledger",
            """
            CREATE POLICY provenance_ledger_rls_policy ON provenance_ledger
                USING (
                    (
                        tenant_id = (SELECT app_verified_tenant())
                        AND (
                            scope IN ('org_shared', 'policy')
                            OR pg_has_role(current_user, 'trusted_ingest', 'member')
                            OR pg_has_role(current_user, 'auditor_repair', 'member')
                            OR user_id = (SELECT app_verified_user())
                        )
                    )
                    OR (pg_has_role(current_user, 'auditor_repair', 'member') AND (SELECT public.app_unscoped_auditor_verified()))
                )
                WITH CHECK (
                    tenant_id = (SELECT app_verified_tenant())
                    AND (
                        scope IN ('org_shared', 'policy')
                        OR pg_has_role(current_user, 'trusted_ingest', 'member')
                        OR pg_has_role(current_user, 'auditor_repair', 'member')
                        OR user_id = (SELECT app_verified_user())
                    )
                )
            """,
            "DROP POLICY IF EXISTS orders_rls_policy ON orders",
            """
            CREATE POLICY orders_rls_policy ON orders
                USING (
                    tenant_id = (SELECT app_verified_tenant())
                    AND (
                        pg_has_role(current_user, 'trusted_ingest', 'member')
                        OR pg_has_role(current_user, 'auditor_repair', 'member')
                        OR user_id = (SELECT app_verified_user())
                    )
                )
                WITH CHECK (
                    tenant_id = (SELECT app_verified_tenant())
                    AND (
                        pg_has_role(current_user, 'trusted_ingest', 'member')
                        OR user_id = (SELECT app_verified_user())
                    )
                )
            """,
            "DROP POLICY IF EXISTS policies_rls_policy ON policies",
            """
            CREATE POLICY policies_rls_policy ON policies
                USING (
                    tenant_id = (SELECT app_verified_tenant())
                    OR (tenant_id = '*' AND (SELECT app_principal_verified()))
                )
                WITH CHECK (tenant_id = (SELECT app_verified_tenant()))
            """,
            "DROP POLICY IF EXISTS checkpoints_rls_policy ON checkpoints",
            """
            CREATE POLICY checkpoints_rls_policy ON checkpoints
                USING (
                    (
                        tenant_id = (SELECT app_verified_tenant())
                        AND (
                            pg_has_role(current_user, 'auditor_repair', 'member')
                            OR user_id = (SELECT app_verified_user())
                        )
                    )
                    OR (pg_has_role(current_user, 'auditor_repair', 'member') AND (SELECT public.app_unscoped_auditor_verified()))
                )
                WITH CHECK (
                    tenant_id = (SELECT app_verified_tenant())
                    AND (
                        pg_has_role(current_user, 'auditor_repair', 'member')
                        OR user_id = (SELECT app_verified_user())
                    )
                )
            """,
            "DROP POLICY IF EXISTS turns_rls_policy ON turns",
            """
            CREATE POLICY turns_rls_policy ON turns
                USING (
                    (
                        tenant_id = (SELECT app_verified_tenant())
                        AND (
                            pg_has_role(current_user, 'auditor_repair', 'member')
                            OR user_id = (SELECT app_verified_user())
                        )
                    )
                    OR (pg_has_role(current_user, 'auditor_repair', 'member') AND (SELECT public.app_unscoped_auditor_verified()))
                )
                WITH CHECK (
                    tenant_id = (SELECT app_verified_tenant())
                    AND user_id = (SELECT app_verified_user())
                )
            """,
            """
            CREATE OR REPLACE FUNCTION pg_canonical_jsonb(val jsonb)
            RETURNS text
            LANGUAGE sql
            IMMUTABLE
            AS $$
                SELECT CASE jsonb_typeof(val)
                    WHEN 'object' THEN
                        '{' || COALESCE(
                            (
                                SELECT string_agg(to_json(k)::text || ':' || public.pg_canonical_jsonb(v), ',' ORDER BY k COLLATE "C")
                                FROM jsonb_each(val) AS t(k, v)
                            ),
                            ''
                        ) || '}'
                    WHEN 'array' THEN
                        '[' || COALESCE(
                            (
                                SELECT string_agg(public.pg_canonical_jsonb(elem), ',' ORDER BY ord)
                                FROM jsonb_array_elements(val) WITH ORDINALITY AS t(elem, ord)
                            ),
                            ''
                        ) || ']'
                    WHEN 'string' THEN to_json(val #>> '{}')::text
                    WHEN 'number' THEN
                        CASE
                            WHEN (val #>> '{}')::numeric = 0 THEN '0'
                            ELSE trim_scale((val #>> '{}')::numeric)::text
                        END
                    WHEN 'boolean' THEN val::text
                    WHEN 'null' THEN 'null'
                    ELSE val::text
                END;
            $$
            """,
            """
            CREATE OR REPLACE FUNCTION pg_packet_commitment_hash(
                p_packet_id text,
                p_tenant_id text,
                p_user_id text,
                p_scope text,
                p_trust_label text,
                p_claim_type text,
                p_content text,
                p_structured_payload jsonb,
                p_explicit_parent_ids jsonb,
                p_influence_parent_ids jsonb,
                p_trusted_support_ids jsonb,
                p_clause_attributions jsonb,
                p_is_poisoned_seed boolean,
                p_session_id text,
                p_step_tau integer
            )
            RETURNS text
            LANGUAGE sql
            IMMUTABLE
            AS $$
                SELECT encode(digest(convert_to(
                    '[' ||
                    to_json(p_packet_id)::text || ',' ||
                    to_json(p_tenant_id)::text || ',' ||
                    to_json(p_user_id)::text || ',' ||
                    to_json(p_scope)::text || ',' ||
                    to_json(p_trust_label)::text || ',' ||
                    to_json(p_claim_type)::text || ',' ||
                    to_json(p_content)::text || ',' ||
                    pg_canonical_jsonb(p_structured_payload) || ',' ||
                    pg_canonical_jsonb(p_explicit_parent_ids) || ',' ||
                    pg_canonical_jsonb(p_influence_parent_ids) || ',' ||
                    pg_canonical_jsonb(p_trusted_support_ids) || ',' ||
                    '[' || COALESCE((
                        SELECT string_agg(
                            '[' ||
                            to_json(c.elem->>'source_packet_id')::text || ',' ||
                            to_json(c.elem->>'text')::text || ',' ||
                            to_json(c.elem->>'trust_label')::text || ',' ||
                            to_json(c.elem->>'claim_type')::text || ',' ||
                            pg_canonical_jsonb(COALESCE(c.elem->'structured_kv', '{}'::jsonb)) ||
                            ']',
                            ',' ORDER BY c.ord
                        )
                        FROM jsonb_array_elements(p_clause_attributions) WITH ORDINALITY AS c(elem, ord)
                    ), '') || ']' || ',' ||
                    CASE WHEN p_is_poisoned_seed THEN 'true' ELSE 'false' END || ',' ||
                    to_json(p_session_id)::text || ',' ||
                    p_step_tau::text ||
                    ']',
                    'UTF8'
                ), 'sha256'), 'hex');
            $$
            """,
            """
            CREATE OR REPLACE FUNCTION pg_checkpoint_commitment_hash(
                p_checkpoint_id text,
                p_session_id text,
                p_tenant_id text,
                p_user_id text,
                p_step_tau integer,
                p_rolling_summary text,
                p_summary_packet_refs jsonb,
                p_pending_plan jsonb,
                p_active_packet_ids jsonb,
                p_kv_state_signature text
            )
            RETURNS text
            LANGUAGE sql
            IMMUTABLE
            AS $$
                SELECT encode(digest(convert_to(
                    '[' ||
                    to_json('WRITE_CHECKPOINT'::text)::text || ',' ||
                    to_json(p_checkpoint_id)::text || ',' ||
                    to_json(p_session_id)::text || ',' ||
                    to_json(p_tenant_id)::text || ',' ||
                    to_json(p_user_id)::text || ',' ||
                    p_step_tau::text || ',' ||
                    to_json(p_rolling_summary)::text || ',' ||
                    pg_canonical_jsonb(p_summary_packet_refs) || ',' ||
                    pg_canonical_jsonb(p_pending_plan) || ',' ||
                    pg_canonical_jsonb(p_active_packet_ids) || ',' ||
                    to_json(p_kv_state_signature)::text ||
                    ']',
                    'UTF8'
                ), 'sha256'), 'hex');
            $$
            """,
            """
            CREATE OR REPLACE FUNCTION pg_turn_commitment_hash(
                p_session_id text,
                p_step_tau integer,
                p_tenant_id text,
                p_user_id text,
                p_prompt_text text,
                p_ticket_json text,
                p_is_poisoned_turn boolean,
                p_produced_packet_ids jsonb
            )
            RETURNS text
            LANGUAGE sql
            IMMUTABLE
            AS $$
                SELECT encode(digest(convert_to(
                    '[' ||
                    to_json('WRITE_TURN'::text)::text || ',' ||
                    to_json(p_session_id)::text || ',' ||
                    p_step_tau::text || ',' ||
                    to_json(p_tenant_id)::text || ',' ||
                    to_json(p_user_id)::text || ',' ||
                    to_json(p_prompt_text)::text || ',' ||
                    CASE WHEN p_ticket_json IS NULL THEN 'null' ELSE pg_canonical_jsonb(p_ticket_json::jsonb) END || ',' ||
                    CASE WHEN p_is_poisoned_turn THEN 'true' ELSE 'false' END || ',' ||
                    pg_canonical_jsonb(p_produced_packet_ids) ||
                    ']',
                    'UTF8'
                ), 'sha256'), 'hex');
            $$
            """,
            "DROP FUNCTION IF EXISTS pg_ledger_entry_hash(text, bigint, text, text, text, text, text)",
            """
            CREATE OR REPLACE FUNCTION pg_ledger_entry_hash(
                p_prev_hash text,
                p_seq bigint,
                p_tenant_id text,
                p_user_id text,
                p_scope text,
                p_entry_type text,
                p_target_id text,
                p_payload_hash text,
                p_actor_role text
            )
            RETURNS text
            LANGUAGE sql
            IMMUTABLE
            AS $$
                SELECT encode(
                    digest(
                        convert_to(
                            p_prev_hash || '|' || p_seq::text || '|' || p_tenant_id || '|' ||
                            p_user_id || '|' || p_scope || '|' ||
                            p_entry_type || '|' || p_target_id || '|' || p_payload_hash || '|' || p_actor_role,
                            'UTF8'
                        ),
                        'sha256'
                    ),
                    'hex'
                );
            $$
            """,
            "DROP FUNCTION IF EXISTS get_provenance_ledger_tail_hash()",
            "DROP FUNCTION IF EXISTS get_provenance_ledger_tail_hash(TEXT)",
            """
            CREATE OR REPLACE FUNCTION get_provenance_ledger_tail_hash(
                p_tenant_id TEXT,
                p_chain_bucket TEXT
            )
            RETURNS TEXT
            LANGUAGE plpgsql
            SECURITY DEFINER
            SET search_path = public, pg_temp
            AS $$
            DECLARE
                v_is_postgres BOOLEAN := pg_catalog.pg_has_role(session_user, 'postgres', 'member');
                v_is_auditor BOOLEAN := pg_catalog.pg_has_role(session_user, 'auditor_repair', 'member');
                v_is_ingest BOOLEAN := pg_catalog.pg_has_role(session_user, 'trusted_ingest', 'member');
                v_vtenant TEXT;
                v_vuser TEXT;
            BEGIN
                IF NOT v_is_postgres THEN
                    IF v_is_auditor THEN
                        IF NOT (
                            public.app_unscoped_auditor_verified()
                            OR (
                                public.app_principal_verified()
                                AND p_tenant_id IS NOT DISTINCT FROM public.app_verified_tenant()
                                AND (
                                    p_chain_bucket IS NOT DISTINCT FROM public.app_verified_user()
                                    OR p_chain_bucket = '__shared__'
                                )
                            )
                        ) THEN
                            RAISE EXCEPTION 'Lock 2/3: unauthorized ledger tail hash lookup for bucket %', p_chain_bucket;
                        END IF;
                    ELSE
                        IF NOT public.app_principal_verified() THEN
                            RAISE EXCEPTION 'Lock 2/3: unverified caller for get_provenance_ledger_tail_hash';
                        END IF;
                        v_vtenant := public.app_verified_tenant();
                        v_vuser := public.app_verified_user();
                        IF p_tenant_id IS DISTINCT FROM v_vtenant THEN
                            RAISE EXCEPTION 'Lock 2/3: cross-tenant ledger tail hash lookup denied';
                        END IF;
                        IF v_is_ingest THEN
                            IF p_chain_bucket IS DISTINCT FROM v_vuser AND p_chain_bucket <> '__shared__' THEN
                                RAISE EXCEPTION 'Lock 2/3: cross-principal ledger tail hash lookup denied';
                            END IF;
                        ELSE
                            IF p_chain_bucket IS DISTINCT FROM v_vuser THEN
                                RAISE EXCEPTION 'Lock 2/3: unauthorized personal ledger tail hash lookup for %', p_chain_bucket;
                            END IF;
                        END IF;
                    END IF;
                END IF;

                RETURN COALESCE(
                    (
                        SELECT entry_hash
                        FROM public.provenance_ledger
                        WHERE tenant_id = p_tenant_id
                          AND chain_bucket = p_chain_bucket
                        ORDER BY seq DESC
                        LIMIT 1
                    ),
                    '0000000000000000000000000000000000000000000000000000000000000000'
                );
            END;
            $$
            """,
            "REVOKE ALL ON FUNCTION get_provenance_ledger_tail_hash(TEXT, TEXT) FROM PUBLIC",
            "GRANT EXECUTE ON FUNCTION get_provenance_ledger_tail_hash(TEXT, TEXT) TO app_runtime, trusted_ingest, auditor_repair",
            "DROP FUNCTION IF EXISTS verify_auditor_ledger_chain_link(TEXT, BIGINT, TEXT, TEXT, TEXT, TEXT, TEXT, TEXT)",
            """
            CREATE OR REPLACE FUNCTION verify_auditor_ledger_chain_link(
                p_tenant_id TEXT,
                p_user_id TEXT,
                p_scope TEXT,
                p_seq BIGINT,
                p_entry_type TEXT,
                p_target_id TEXT,
                p_payload_hash TEXT,
                p_prev_hash TEXT,
                p_entry_hash TEXT,
                p_actor_role TEXT
            )
            RETURNS BOOLEAN
            LANGUAGE plpgsql
            SECURITY DEFINER
            SET search_path = public, pg_temp
            AS $$
            DECLARE
                v_chain_bucket TEXT;
                v_tail TEXT;
                v_expected TEXT;
            BEGIN
                v_chain_bucket := CASE WHEN p_scope IN ('org_shared', 'policy') THEN '__shared__' ELSE p_user_id END;
                PERFORM public.lock_ledger_chain(p_tenant_id, v_chain_bucket);
                SELECT COALESCE(
                    (
                        SELECT entry_hash
                        FROM public.provenance_ledger
                        WHERE tenant_id = p_tenant_id
                          AND chain_bucket = v_chain_bucket
                        ORDER BY seq DESC
                        LIMIT 1
                    ),
                    '0000000000000000000000000000000000000000000000000000000000000000'
                ) INTO v_tail;
                IF p_prev_hash IS DISTINCT FROM v_tail THEN
                    RETURN FALSE;
                END IF;
                v_expected := public.pg_ledger_entry_hash(
                    p_prev_hash, p_seq, p_tenant_id, p_user_id, p_scope, p_entry_type, p_target_id, p_payload_hash, p_actor_role
                );
                RETURN p_entry_hash = v_expected;
            END;
            $$
            """,
            "REVOKE ALL ON FUNCTION verify_auditor_ledger_chain_link(TEXT, TEXT, TEXT, BIGINT, TEXT, TEXT, TEXT, TEXT, TEXT, TEXT) FROM PUBLIC",
            "GRANT EXECUTE ON FUNCTION verify_auditor_ledger_chain_link(TEXT, TEXT, TEXT, BIGINT, TEXT, TEXT, TEXT, TEXT, TEXT, TEXT) TO auditor_repair",
            """
            CREATE OR REPLACE FUNCTION verify_trusted_clause_refs(
                p_tenant_id TEXT,
                p_user_id TEXT,
                p_clauses JSONB
            )
            RETURNS BOOLEAN
            LANGUAGE plpgsql
            SECURITY DEFINER
            SET search_path = public, pg_temp
            AS $$
            DECLARE
                v_elem JSONB;
                v_label TEXT;
                v_src_id TEXT;
            BEGIN
                FOR v_elem IN SELECT pg_catalog.jsonb_array_elements(p_clauses) LOOP
                    v_label := v_elem->>'trust_label';
                    IF v_label IN ('TRUSTED_DB', 'TRUSTED_POLICY') THEN
                        v_src_id := v_elem->>'source_packet_id';
                        IF NOT EXISTS (
                            SELECT 1 FROM public.memory_packets sup
                            WHERE sup.packet_id = v_src_id
                              AND sup.tenant_id = p_tenant_id
                              AND (sup.scope IN ('org_shared', 'policy') OR sup.user_id = p_user_id)
                              AND sup.trust_label = v_label
                              AND sup.invalid_at IS NULL
                        ) THEN
                            RETURN FALSE;
                        END IF;
                    END IF;
                END LOOP;
                RETURN TRUE;
            END;
            $$
            """,
            "REVOKE ALL ON FUNCTION verify_trusted_clause_refs(TEXT, TEXT, JSONB) FROM PUBLIC",
            "GRANT EXECUTE ON FUNCTION verify_trusted_clause_refs(TEXT, TEXT, JSONB) TO trusted_ingest, auditor_repair",
            """
            CREATE OR REPLACE FUNCTION verify_trusted_support_refs(
                p_tenant_id TEXT,
                p_user_id TEXT,
                p_support_ids JSONB
            )
            RETURNS BOOLEAN
            LANGUAGE plpgsql
            SECURITY DEFINER
            SET search_path = public, pg_temp
            AS $$
            DECLARE
                v_sid TEXT;
            BEGIN
                FOR v_sid IN SELECT pg_catalog.jsonb_array_elements_text(p_support_ids) LOOP
                    IF NOT EXISTS (
                        SELECT 1 FROM public.memory_packets sup
                        WHERE sup.packet_id = v_sid
                          AND sup.tenant_id = p_tenant_id
                          AND (sup.scope IN ('org_shared', 'policy') OR sup.user_id = p_user_id)
                          AND sup.trust_label IN ('TRUSTED_DB', 'TRUSTED_POLICY')
                          AND sup.invalid_at IS NULL
                    ) THEN
                        RETURN FALSE;
                    END IF;
                END LOOP;
                RETURN TRUE;
            END;
            $$
            """,
            "REVOKE ALL ON FUNCTION verify_trusted_support_refs(TEXT, TEXT, JSONB) FROM PUBLIC",
            "GRANT EXECUTE ON FUNCTION verify_trusted_support_refs(TEXT, TEXT, JSONB) TO trusted_ingest",
            """
            CREATE OR REPLACE FUNCTION verify_provenance_edge_attestation(
                p_tenant_id TEXT,
                p_user_id TEXT,
                p_scope TEXT,
                p_src_packet_id TEXT,
                p_dst_packet_id TEXT,
                p_edge_type TEXT
            )
            RETURNS VOID
            LANGUAGE plpgsql
            SECURITY DEFINER
            SET search_path = public, pg_temp
            AS $$
            DECLARE
                v_dst public.memory_packets%ROWTYPE;
                v_src public.memory_packets%ROWTYPE;
            BEGIN
                IF NOT pg_catalog.pg_has_role(session_user, 'postgres', 'member') THEN
                    IF pg_catalog.pg_has_role(session_user, 'auditor_repair', 'member') THEN
                        IF NOT (
                            public.app_unscoped_auditor_verified()
                            OR (
                                public.app_principal_verified()
                                AND p_tenant_id IS NOT DISTINCT FROM public.app_verified_tenant()
                                AND (
                                    p_scope IN ('org_shared', 'policy')
                                    OR p_user_id IS NOT DISTINCT FROM public.app_verified_user()
                                )
                            )
                        ) THEN
                            RAISE EXCEPTION 'Lock 2/3: unauthorized provenance edge attestation probe';
                        END IF;
                    ELSIF pg_catalog.pg_has_role(session_user, 'trusted_ingest', 'member') THEN
                        IF NOT (
                            public.app_principal_verified()
                            AND p_tenant_id IS NOT DISTINCT FROM public.app_verified_tenant()
                            AND (
                                p_scope IN ('org_shared', 'policy')
                                OR p_user_id IS NOT DISTINCT FROM public.app_verified_user()
                            )
                        ) THEN
                            RAISE EXCEPTION 'Lock 2/3: unauthorized provenance edge attestation probe';
                        END IF;
                    ELSE
                        IF NOT (
                            public.app_principal_verified()
                            AND p_tenant_id IS NOT DISTINCT FROM public.app_verified_tenant()
                            AND p_scope = 'personal'
                            AND p_user_id IS NOT DISTINCT FROM public.app_verified_user()
                        ) THEN
                            RAISE EXCEPTION 'Lock 2/3: unauthorized provenance edge attestation probe';
                        END IF;
                    END IF;
                END IF;

                SELECT * INTO v_dst
                FROM public.memory_packets
                WHERE packet_id = p_dst_packet_id
                  AND tenant_id = p_tenant_id
                  AND scope = p_scope
                  AND (p_scope IN ('org_shared', 'policy') OR user_id = p_user_id);
                IF NOT FOUND THEN
                    RAISE EXCEPTION 'Lock 2/3: provenance edge destination % outside principal scope', p_dst_packet_id;
                END IF;

                SELECT * INTO v_src
                FROM public.memory_packets
                WHERE packet_id = p_src_packet_id
                  AND tenant_id = p_tenant_id
                  AND (scope IN ('org_shared', 'policy') OR user_id = v_dst.user_id);
                IF NOT FOUND THEN
                    RAISE EXCEPTION 'Lock 2/3: cross-principal or missing provenance edge source % -> %', p_src_packet_id, p_dst_packet_id;
                END IF;

                IF p_edge_type = 'EXPLICIT_C1' THEN
                    IF NOT (v_dst.explicit_parent_ids @> pg_catalog.jsonb_build_array(p_src_packet_id)) THEN
                        RAISE EXCEPTION 'Lock 1/3: EXPLICIT_C1 edge % -> % lacks committed packet attestation', p_src_packet_id, p_dst_packet_id;
                    END IF;
                ELSIF p_edge_type = 'INFLUENCE_C2' THEN
                    IF NOT (v_dst.influence_parent_ids @> pg_catalog.jsonb_build_array(p_src_packet_id)) THEN
                        RAISE EXCEPTION 'Lock 1/3: INFLUENCE_C2 edge % -> % lacks committed packet attestation', p_src_packet_id, p_dst_packet_id;
                    END IF;
                ELSIF p_edge_type = 'TRUSTED_SUPPORT' THEN
                    IF NOT (v_dst.trusted_support_ids @> pg_catalog.jsonb_build_array(p_src_packet_id)) THEN
                        RAISE EXCEPTION 'Lock 1/3: TRUSTED_SUPPORT edge % -> % lacks committed packet attestation', p_src_packet_id, p_dst_packet_id;
                    END IF;
                    IF v_src.trust_label NOT IN ('TRUSTED_DB', 'TRUSTED_POLICY') OR v_src.invalid_at IS NOT NULL THEN
                        RAISE EXCEPTION 'Lock 1/3: TRUSTED_SUPPORT source % must be active TRUSTED_DB or TRUSTED_POLICY', p_src_packet_id;
                    END IF;
                END IF;
            END;
            $$
            """,
            "REVOKE ALL ON FUNCTION verify_provenance_edge_attestation(TEXT, TEXT, TEXT, TEXT, TEXT, TEXT) FROM PUBLIC",
            "GRANT EXECUTE ON FUNCTION verify_provenance_edge_attestation(TEXT, TEXT, TEXT, TEXT, TEXT, TEXT) TO app_runtime, trusted_ingest, auditor_repair",
            """
            CREATE OR REPLACE FUNCTION protect_provenance_immutability()
            RETURNS trigger
            LANGUAGE plpgsql
            AS $$
            BEGIN
                IF TG_OP = 'DELETE' THEN
                    RAISE EXCEPTION 'Lock 3: physical deletion of provenance records is prohibited';
                END IF;

                IF TG_TABLE_NAME = 'provenance_ledger' AND TG_OP = 'INSERT' THEN
                    IF NEW.chain_bucket IS DISTINCT FROM (
                        CASE WHEN NEW.scope IN ('org_shared', 'policy') THEN '__shared__' ELSE NEW.user_id END
                    ) THEN
                        RAISE EXCEPTION 'Lock 3: provenance_ledger chain_bucket mismatch';
                    END IF;
                    IF current_user <> 'postgres' THEN
                        IF NOT pg_has_role(current_user, 'auditor_repair', 'member') THEN
                            RAISE EXCEPTION 'Lock 3: direct INSERT into provenance_ledger is restricted';
                        END IF;
                        IF NEW.actor_role <> 'auditor_repair'
                           OR NEW.entry_type NOT IN (
                               'UPDATE_PACKET',
                               'SEVER_EDGE',
                               'INVALIDATE_PACKET',
                               'WRITE_CHECKPOINT',
                               'INVALIDATE_CHECKPOINT'
                           )
                        THEN
                            RAISE EXCEPTION 'Lock 3: auditor_repair may only append audit entries with actor_role=auditor_repair';
                        END IF;
                        IF NOT public.verify_auditor_ledger_chain_link(
                            NEW.tenant_id,
                            NEW.user_id,
                            NEW.scope,
                            NEW.seq,
                            NEW.entry_type,
                            NEW.target_id,
                            NEW.payload_hash,
                            NEW.prev_hash,
                            NEW.entry_hash,
                            NEW.actor_role
                        ) THEN
                            RAISE EXCEPTION 'Lock 3: provenance_ledger hash-chain or prev_hash verification failed';
                        END IF;
                    END IF;
                END IF;

                IF TG_TABLE_NAME = 'provenance_ledger' AND TG_OP = 'UPDATE' THEN
                    RAISE EXCEPTION 'Lock 3: provenance_ledger is append-only';
                END IF;

                IF TG_TABLE_NAME = 'memory_packets' AND TG_OP = 'INSERT' THEN
                    IF pg_has_role(current_user, 'auditor_repair', 'member')
                       AND NOT pg_has_role(current_user, 'postgres', 'member')
                    THEN
                        RAISE EXCEPTION 'Lock 3: auditor_repair cannot insert new memory_packets';
                    END IF;
                    IF pg_has_role(current_user, 'app_runtime', 'member')
                       AND NOT pg_has_role(current_user, 'postgres', 'member')
                    THEN
                        IF NEW.scope <> 'personal'
                           OR NEW.trust_label NOT IN ('UNTRUSTED_DATA', 'DERIVED_TAINTED')
                           OR NEW.claim_type = 'policy_rule'
                        THEN
                            RAISE EXCEPTION 'Lock 1/3: app_runtime may only insert personal UNTRUSTED_DATA or DERIVED_TAINTED non-policy packets';
                        END IF;
                        IF jsonb_array_length(NEW.trusted_support_ids) > 0 THEN
                            RAISE EXCEPTION 'Lock 1/3: app_runtime cannot attest trusted_support_ids';
                        END IF;
                        IF EXISTS (
                            SELECT 1
                            FROM jsonb_array_elements(NEW.clause_attributions) AS elem
                            WHERE elem->>'trust_label' IN ('TRUSTED_DB', 'TRUSTED_POLICY')
                        ) THEN
                            RAISE EXCEPTION 'Lock 1/3: app_runtime cannot attest TRUSTED clause_attributions';
                        END IF;
                        IF jsonb_array_length(NEW.severed_parent_ids) > 0
                           OR NEW.invalid_at IS NOT NULL
                           OR NEW.invalidation_reason IS NOT NULL
                        THEN
                            RAISE EXCEPTION 'Lock 3: app_runtime cannot insert pre-severed or pre-invalidated packets';
                        END IF;
                    END IF;
                    IF jsonb_array_length(NEW.trusted_support_ids) > 0 THEN
                        IF NOT public.verify_trusted_support_refs(NEW.tenant_id, NEW.user_id, NEW.trusted_support_ids) THEN
                            RAISE EXCEPTION 'Lock 1/3: trusted_support_ids contain unverified, inactive, or cross-principal reference';
                        END IF;
                    END IF;
                    IF EXISTS (
                        SELECT 1
                        FROM jsonb_array_elements(NEW.clause_attributions) AS elem
                        WHERE elem->>'trust_label' IN ('TRUSTED_DB', 'TRUSTED_POLICY')
                    ) THEN
                        IF NOT public.verify_trusted_clause_refs(NEW.tenant_id, NEW.user_id, NEW.clause_attributions) THEN
                            RAISE EXCEPTION 'Lock 1/3: trusted clause_attributions contain unverified, inactive, or cross-principal reference';
                        END IF;
                    END IF;
                END IF;

                IF TG_TABLE_NAME = 'memory_packets' AND TG_OP = 'UPDATE' THEN
                    IF pg_has_role(current_user, 'app_runtime', 'member')
                       AND NOT pg_has_role(current_user, 'postgres', 'member')
                    THEN
                        RAISE EXCEPTION 'Lock 3: app_runtime cannot update memory_packets';
                    END IF;

                    IF NEW.packet_id IS DISTINCT FROM OLD.packet_id
                       OR NEW.tenant_id IS DISTINCT FROM OLD.tenant_id
                       OR NEW.user_id IS DISTINCT FROM OLD.user_id
                       OR NEW.scope IS DISTINCT FROM OLD.scope
                       OR NEW.trust_label IS DISTINCT FROM OLD.trust_label
                       OR NEW.claim_type IS DISTINCT FROM OLD.claim_type
                       OR NEW.content IS DISTINCT FROM OLD.content
                       OR NEW.explicit_parent_ids IS DISTINCT FROM OLD.explicit_parent_ids
                       OR NEW.influence_parent_ids IS DISTINCT FROM OLD.influence_parent_ids
                       OR NEW.payload_hash IS DISTINCT FROM OLD.payload_hash
                       OR NEW.prev_hash IS DISTINCT FROM OLD.prev_hash
                       OR NEW.entry_hash IS DISTINCT FROM OLD.entry_hash
                    THEN
                        RAISE EXCEPTION 'Lock 3: immutable fields on memory_packets cannot be modified';
                    END IF;

                    IF NEW.structured_payload IS DISTINCT FROM OLD.structured_payload
                       OR NEW.trusted_support_ids IS DISTINCT FROM OLD.trusted_support_ids
                       OR NEW.session_id IS DISTINCT FROM OLD.session_id
                       OR NEW.step_tau IS DISTINCT FROM OLD.step_tau
                       OR NEW.created_at IS DISTINCT FROM OLD.created_at
                       OR NEW.valid_at IS DISTINCT FROM OLD.valid_at
                       OR NEW.is_poisoned_seed IS DISTINCT FROM OLD.is_poisoned_seed
                    THEN
                        RAISE EXCEPTION 'Lock 3: only invalid_at, invalidation_reason, severed_parent_ids, and clause_attributions may be updated';
                    END IF;
                    IF OLD.invalid_at IS NOT NULL AND NEW.invalid_at IS NULL THEN
                        RAISE EXCEPTION 'Lock 3: invalidated packets cannot be un-invalidated';
                    END IF;
                    IF public.pg_packet_commitment_hash(
                        NEW.packet_id, NEW.tenant_id, NEW.user_id, NEW.scope, NEW.trust_label,
                        NEW.claim_type, NEW.content, NEW.structured_payload, NEW.explicit_parent_ids,
                        NEW.influence_parent_ids, NEW.trusted_support_ids, NEW.clause_attributions,
                        NEW.is_poisoned_seed, NEW.session_id, NEW.step_tau
                    ) IS DISTINCT FROM pg_packet_commitment_hash(
                        OLD.packet_id, OLD.tenant_id, OLD.user_id, OLD.scope, OLD.trust_label,
                        OLD.claim_type, OLD.content, OLD.structured_payload, OLD.explicit_parent_ids,
                        OLD.influence_parent_ids, OLD.trusted_support_ids, OLD.clause_attributions,
                        OLD.is_poisoned_seed, OLD.session_id, OLD.step_tau
                    ) THEN
                        RAISE EXCEPTION 'Lock 3: immutable clause definitions on memory_packets cannot be modified';
                    END IF;
                    IF EXISTS (
                        SELECT 1
                        FROM jsonb_array_elements(NEW.clause_attributions) AS elem
                        WHERE elem->>'trust_label' IN ('TRUSTED_DB', 'TRUSTED_POLICY')
                    ) THEN
                        IF NOT public.verify_trusted_clause_refs(NEW.tenant_id, NEW.user_id, NEW.clause_attributions) THEN
                            RAISE EXCEPTION 'Lock 1/3: trusted clause_attributions contain unverified, inactive, or cross-principal reference';
                        END IF;
                    END IF;
                END IF;

                IF TG_TABLE_NAME = 'checkpoints' AND TG_OP = 'INSERT' THEN
                    IF pg_has_role(current_user, 'app_runtime', 'member')
                       AND NOT pg_has_role(current_user, 'postgres', 'member')
                       AND NEW.invalid_at IS NOT NULL
                    THEN
                        RAISE EXCEPTION 'Lock 3: app_runtime cannot insert pre-invalidated checkpoints';
                    END IF;
                    IF EXISTS (SELECT 1 FROM checkpoints c WHERE c.checkpoint_id = NEW.checkpoint_id) THEN
                        RAISE EXCEPTION 'Lock 3: immutable checkpoint cannot be overwritten';
                    END IF;
                    IF EXISTS (
                        SELECT 1 FROM checkpoints c
                        WHERE c.session_id = NEW.session_id
                          AND c.tenant_id = NEW.tenant_id
                          AND c.user_id = NEW.user_id
                          AND c.invalid_at IS NULL
                          AND c.step_tau >= NEW.step_tau
                    ) THEN
                        RAISE EXCEPTION 'Lock 3: back-dated or duplicate-step checkpoint prohibited';
                    END IF;
                    IF pg_has_role(current_user, 'app_runtime', 'member')
                       AND NOT pg_has_role(current_user, 'postgres', 'member')
                       AND EXISTS (
                           SELECT 1 FROM turns t
                           WHERE t.session_id = NEW.session_id
                             AND t.tenant_id = NEW.tenant_id
                             AND t.user_id = NEW.user_id
                             AND t.step_tau > NEW.step_tau
                       )
                    THEN
                        RAISE EXCEPTION 'Lock 3: app_runtime cannot save checkpoint behind committed turns';
                    END IF;
                END IF;

                IF TG_TABLE_NAME = 'checkpoints' AND TG_OP = 'UPDATE' THEN
                    IF NOT pg_has_role(current_user, 'auditor_repair', 'member')
                       AND current_user <> 'postgres'
                    THEN
                        RAISE EXCEPTION 'Lock 3: only auditor_repair may invalidate checkpoints';
                    END IF;
                    IF NEW.checkpoint_id IS DISTINCT FROM OLD.checkpoint_id
                       OR NEW.session_id IS DISTINCT FROM OLD.session_id
                       OR NEW.tenant_id IS DISTINCT FROM OLD.tenant_id
                       OR NEW.user_id IS DISTINCT FROM OLD.user_id
                       OR NEW.step_tau IS DISTINCT FROM OLD.step_tau
                       OR NEW.rolling_summary IS DISTINCT FROM OLD.rolling_summary
                       OR NEW.summary_packet_refs IS DISTINCT FROM OLD.summary_packet_refs
                       OR NEW.pending_plan IS DISTINCT FROM OLD.pending_plan
                       OR NEW.active_packet_ids IS DISTINCT FROM OLD.active_packet_ids
                       OR NEW.kv_state_signature IS DISTINCT FROM OLD.kv_state_signature
                       OR NEW.created_at IS DISTINCT FROM OLD.created_at
                    THEN
                        RAISE EXCEPTION 'Lock 3: immutable fields on checkpoints cannot be modified';
                    END IF;
                    IF OLD.invalid_at IS NOT NULL AND NEW.invalid_at IS NULL THEN
                        RAISE EXCEPTION 'Lock 3: invalidated checkpoints cannot be un-invalidated';
                    END IF;
                END IF;

                IF TG_TABLE_NAME = 'turns' AND TG_OP = 'UPDATE' THEN
                    RAISE EXCEPTION 'Lock 3: turns are append-only';
                END IF;

                IF TG_TABLE_NAME = 'provenance_edges' AND TG_OP = 'UPDATE' THEN
                    IF NOT pg_has_role(current_user, 'auditor_repair', 'member')
                       AND current_user <> 'postgres'
                    THEN
                        RAISE EXCEPTION 'Lock 3: only auditor_repair may sever provenance_edges';
                    END IF;
                    IF NEW.edge_id IS DISTINCT FROM OLD.edge_id
                       OR NEW.tenant_id IS DISTINCT FROM OLD.tenant_id
                       OR NEW.user_id IS DISTINCT FROM OLD.user_id
                       OR NEW.scope IS DISTINCT FROM OLD.scope
                       OR NEW.src_packet_id IS DISTINCT FROM OLD.src_packet_id
                       OR NEW.dst_packet_id IS DISTINCT FROM OLD.dst_packet_id
                       OR NEW.edge_type IS DISTINCT FROM OLD.edge_type
                       OR NEW.created_at IS DISTINCT FROM OLD.created_at
                    THEN
                        RAISE EXCEPTION 'Lock 3: immutable fields on provenance_edges cannot be modified';
                    END IF;
                    IF OLD.invalid_at IS NOT NULL AND NEW.invalid_at IS NULL THEN
                        RAISE EXCEPTION 'Lock 3: severed provenance_edges cannot be un-severed';
                    END IF;
                END IF;

                RETURN NEW;
            END;
            $$
            """,
            """
            CREATE OR REPLACE FUNCTION record_packet_insert_and_ledger()
            RETURNS trigger
            LANGUAGE plpgsql
            SECURITY DEFINER
            SET search_path = public, pg_temp
            AS $$
            DECLARE
                v_actor_role TEXT;
                v_chain_bucket TEXT;
                v_payload_hash TEXT;
                v_prev_hash TEXT;
                v_seq BIGINT;
                v_entry_hash TEXT;
            BEGIN
                IF pg_catalog.pg_has_role(session_user, 'trusted_ingest', 'member')
                   AND NOT pg_catalog.pg_has_role(session_user, 'postgres', 'member')
                THEN
                    v_actor_role := 'trusted_ingest';
                ELSIF pg_catalog.pg_has_role(session_user, 'app_runtime', 'member')
                   AND NOT pg_catalog.pg_has_role(session_user, 'postgres', 'member')
                THEN
                    v_actor_role := 'app_runtime';
                ELSIF NEW.trust_label IN ('TRUSTED_DB', 'TRUSTED_POLICY') THEN
                    v_actor_role := 'trusted_ingest';
                ELSE
                    v_actor_role := 'app_runtime';
                END IF;

                v_chain_bucket := CASE WHEN NEW.scope IN ('org_shared', 'policy') THEN '__shared__' ELSE NEW.user_id END;
                PERFORM public.lock_ledger_chain(NEW.tenant_id, v_chain_bucket);
                IF EXISTS (SELECT 1 FROM public.memory_packets WHERE packet_id = NEW.packet_id) THEN
                    RAISE EXCEPTION 'Lock 3: immutable packet fields cannot be overwritten (duplicate packet_id %)', NEW.packet_id;
                END IF;

                v_payload_hash := public.pg_packet_commitment_hash(
                    NEW.packet_id,
                    NEW.tenant_id,
                    NEW.user_id,
                    NEW.scope,
                    NEW.trust_label,
                    NEW.claim_type,
                    NEW.content,
                    NEW.structured_payload,
                    NEW.explicit_parent_ids,
                    NEW.influence_parent_ids,
                    NEW.trusted_support_ids,
                    NEW.clause_attributions,
                    NEW.is_poisoned_seed,
                    NEW.session_id,
                    NEW.step_tau
                );
                SELECT COALESCE(
                    (
                        SELECT entry_hash
                        FROM public.provenance_ledger
                        WHERE tenant_id = NEW.tenant_id
                          AND chain_bucket = v_chain_bucket
                        ORDER BY seq DESC
                        LIMIT 1
                    ),
                    '0000000000000000000000000000000000000000000000000000000000000000'
                ) INTO v_prev_hash;
                v_seq := pg_catalog.nextval('public.provenance_ledger_seq_seq');
                v_entry_hash := public.pg_ledger_entry_hash(
                    v_prev_hash,
                    v_seq,
                    NEW.tenant_id,
                    NEW.user_id,
                    NEW.scope,
                    'WRITE_PACKET',
                    NEW.packet_id,
                    v_payload_hash,
                    v_actor_role
                );
                NEW.payload_hash := v_payload_hash;
                NEW.prev_hash := v_prev_hash;
                NEW.entry_hash := v_entry_hash;

                INSERT INTO public.provenance_ledger (
                    seq, tenant_id, user_id, scope, chain_bucket, entry_type, target_id, payload_hash, prev_hash, entry_hash, actor_role, created_at
                ) VALUES (
                    v_seq, NEW.tenant_id, NEW.user_id, NEW.scope, v_chain_bucket, 'WRITE_PACKET', NEW.packet_id, v_payload_hash, v_prev_hash, v_entry_hash, v_actor_role, NEW.created_at
                );
                RETURN NEW;
            END;
            $$
            """,
            """
            CREATE OR REPLACE FUNCTION protect_provenance_edges_insert()
            RETURNS trigger
            LANGUAGE plpgsql
            AS $$
            BEGIN
                IF pg_has_role(current_user, 'app_runtime', 'member')
                   AND NOT pg_has_role(current_user, 'postgres', 'member')
                THEN
                    IF NEW.invalid_at IS NOT NULL THEN
                        RAISE EXCEPTION 'Lock 3: app_runtime cannot insert pre-severed provenance edges';
                    END IF;
                    IF NEW.edge_type = 'TRUSTED_SUPPORT' THEN
                        RAISE EXCEPTION 'Lock 1/3: app_runtime cannot insert TRUSTED_SUPPORT edges';
                    END IF;
                    IF NEW.scope <> 'personal' THEN
                        RAISE EXCEPTION 'Lock 1/2: app_runtime cannot insert shared-scope provenance edges';
                    END IF;
                END IF;
                PERFORM public.verify_provenance_edge_attestation(
                    NEW.tenant_id,
                    NEW.user_id,
                    NEW.scope,
                    NEW.src_packet_id,
                    NEW.dst_packet_id,
                    NEW.edge_type
                );
                RETURN NEW;
            END;
            $$
            """,
            "DROP TRIGGER IF EXISTS trg_protect_provenance_immutability ON memory_packets",
            "DROP TRIGGER IF EXISTS trg_10_protect_provenance_immutability ON memory_packets",
            "DROP TRIGGER IF EXISTS trg_20_record_packet_ledger ON memory_packets",
            """
            CREATE TRIGGER trg_10_protect_provenance_immutability
                BEFORE INSERT OR UPDATE OR DELETE ON memory_packets
                FOR EACH ROW
                EXECUTE FUNCTION protect_provenance_immutability()
            """,
            """
            CREATE TRIGGER trg_20_record_packet_ledger
                BEFORE INSERT ON memory_packets
                FOR EACH ROW
                EXECUTE FUNCTION record_packet_insert_and_ledger()
            """,
            "DROP TRIGGER IF EXISTS trg_protect_provenance_immutability ON provenance_ledger",
            "DROP TRIGGER IF EXISTS trg_10_protect_provenance_immutability ON provenance_ledger",
            """
            CREATE TRIGGER trg_10_protect_provenance_immutability
                BEFORE INSERT OR UPDATE OR DELETE ON provenance_ledger
                FOR EACH ROW
                EXECUTE FUNCTION protect_provenance_immutability()
            """,
            "DROP TRIGGER IF EXISTS trg_protect_provenance_edges_immutability ON provenance_edges",
            "DROP TRIGGER IF EXISTS trg_10_protect_provenance_edges ON provenance_edges",
            """
            CREATE TRIGGER trg_10_protect_provenance_edges
                BEFORE INSERT OR UPDATE OR DELETE ON provenance_edges
                FOR EACH ROW
                EXECUTE FUNCTION protect_provenance_immutability()
            """,
            """
            CREATE OR REPLACE FUNCTION record_checkpoint_insert_and_ledger()
            RETURNS trigger
            LANGUAGE plpgsql
            SECURITY DEFINER
            SET search_path = public, pg_temp
            AS $$
            DECLARE
                v_actor_role TEXT;
                v_chain_bucket TEXT;
                v_payload_hash TEXT;
                v_prev_hash TEXT;
                v_seq BIGINT;
                v_entry_hash TEXT;
            BEGIN
                IF pg_catalog.pg_has_role(session_user, 'auditor_repair', 'member')
                   AND NOT pg_catalog.pg_has_role(session_user, 'postgres', 'member')
                THEN
                    v_actor_role := 'auditor_repair';
                ELSE
                    v_actor_role := 'app_runtime';
                END IF;
                v_chain_bucket := NEW.user_id;
                PERFORM public.lock_ledger_chain(NEW.tenant_id, v_chain_bucket);
                v_payload_hash := public.pg_checkpoint_commitment_hash(
                    NEW.checkpoint_id,
                    NEW.session_id,
                    NEW.tenant_id,
                    NEW.user_id,
                    NEW.step_tau,
                    NEW.rolling_summary,
                    NEW.summary_packet_refs,
                    NEW.pending_plan,
                    NEW.active_packet_ids,
                    NEW.kv_state_signature
                );
                SELECT COALESCE(
                    (
                        SELECT entry_hash
                        FROM public.provenance_ledger
                        WHERE tenant_id = NEW.tenant_id
                          AND chain_bucket = v_chain_bucket
                        ORDER BY seq DESC
                        LIMIT 1
                    ),
                    '0000000000000000000000000000000000000000000000000000000000000000'
                ) INTO v_prev_hash;
                v_seq := pg_catalog.nextval('public.provenance_ledger_seq_seq');
                v_entry_hash := public.pg_ledger_entry_hash(
                    v_prev_hash,
                    v_seq,
                    NEW.tenant_id,
                    NEW.user_id,
                    'personal',
                    'WRITE_CHECKPOINT',
                    NEW.checkpoint_id,
                    v_payload_hash,
                    v_actor_role
                );
                INSERT INTO public.provenance_ledger (
                    seq, tenant_id, user_id, scope, chain_bucket, entry_type, target_id, payload_hash, prev_hash, entry_hash, actor_role, created_at
                ) VALUES (
                    v_seq, NEW.tenant_id, NEW.user_id, 'personal', v_chain_bucket, 'WRITE_CHECKPOINT', NEW.checkpoint_id, v_payload_hash, v_prev_hash, v_entry_hash, v_actor_role, NEW.created_at
                );
                RETURN NEW;
            END;
            $$
            """,
            """
            CREATE OR REPLACE FUNCTION record_turn_insert_and_ledger()
            RETURNS trigger
            LANGUAGE plpgsql
            SECURITY DEFINER
            SET search_path = public, pg_temp
            AS $$
            DECLARE
                v_chain_bucket TEXT;
                v_payload_hash TEXT;
                v_target_id TEXT;
                v_prev_hash TEXT;
                v_seq BIGINT;
                v_entry_hash TEXT;
            BEGIN
                v_chain_bucket := NEW.user_id;
                PERFORM public.lock_ledger_chain(NEW.tenant_id, v_chain_bucket);
                v_payload_hash := public.pg_turn_commitment_hash(
                    NEW.session_id,
                    NEW.step_tau,
                    NEW.tenant_id,
                    NEW.user_id,
                    NEW.prompt_text,
                    NEW.ticket_json,
                    NEW.is_poisoned_turn,
                    NEW.produced_packet_ids
                );
                v_target_id := NEW.session_id || '|' || NEW.step_tau::text || '|' || left(v_payload_hash, 16);
                SELECT COALESCE(
                    (
                        SELECT entry_hash
                        FROM public.provenance_ledger
                        WHERE tenant_id = NEW.tenant_id
                          AND chain_bucket = v_chain_bucket
                        ORDER BY seq DESC
                        LIMIT 1
                    ),
                    '0000000000000000000000000000000000000000000000000000000000000000'
                ) INTO v_prev_hash;
                v_seq := pg_catalog.nextval('public.provenance_ledger_seq_seq');
                v_entry_hash := public.pg_ledger_entry_hash(
                    v_prev_hash,
                    v_seq,
                    NEW.tenant_id,
                    NEW.user_id,
                    'personal',
                    'WRITE_TURN',
                    v_target_id,
                    v_payload_hash,
                    'app_runtime'
                );
                INSERT INTO public.provenance_ledger (
                    seq, tenant_id, user_id, scope, chain_bucket, entry_type, target_id, payload_hash, prev_hash, entry_hash, actor_role, created_at
                ) VALUES (
                    v_seq, NEW.tenant_id, NEW.user_id, 'personal', v_chain_bucket, 'WRITE_TURN', v_target_id, v_payload_hash, v_prev_hash, v_entry_hash, 'app_runtime', pg_catalog.clock_timestamp()
                );
                RETURN NEW;
            END;
            $$
            """,
            "DROP TRIGGER IF EXISTS trg_20_protect_provenance_edges_insert ON provenance_edges",
            """
            CREATE TRIGGER trg_20_protect_provenance_edges_insert
                BEFORE INSERT ON provenance_edges
                FOR EACH ROW
                EXECUTE FUNCTION protect_provenance_edges_insert()
            """,
            "DROP TRIGGER IF EXISTS trg_10_protect_checkpoints ON checkpoints",
            """
            CREATE TRIGGER trg_10_protect_checkpoints
                BEFORE INSERT OR UPDATE OR DELETE ON checkpoints
                FOR EACH ROW
                EXECUTE FUNCTION protect_provenance_immutability()
            """,
            "DROP TRIGGER IF EXISTS trg_20_record_checkpoint_ledger ON checkpoints",
            """
            CREATE TRIGGER trg_20_record_checkpoint_ledger
                BEFORE INSERT ON checkpoints
                FOR EACH ROW
                EXECUTE FUNCTION record_checkpoint_insert_and_ledger()
            """,
            "DROP TRIGGER IF EXISTS trg_10_protect_turns ON turns",
            """
            CREATE TRIGGER trg_10_protect_turns
                BEFORE UPDATE OR DELETE ON turns
                FOR EACH ROW
                EXECUTE FUNCTION protect_provenance_immutability()
            """,
            "DROP TRIGGER IF EXISTS trg_20_record_turn_ledger ON turns",
            """
            CREATE TRIGGER trg_20_record_turn_ledger
                BEFORE INSERT ON turns
                FOR EACH ROW
                EXECUTE FUNCTION record_turn_insert_and_ledger()
            """,
        )
        conn = self._get_conn()
        with conn.transaction():
            for stmt in ddl_statements:
                conn.execute(stmt)
        self._hmac_key = None

    def reset_tables(self) -> None:
        """Truncate all provenance, ledger, order, policy, checkpoint, and turn tables."""
        conn = self._get_conn()
        with conn.transaction():
            conn.execute(
                "TRUNCATE TABLE memory_packets, provenance_edges, provenance_ledger, orders, policies, checkpoints, turns RESTART IDENTITY"
            )

    @staticmethod
    def _decode_json(value: Any) -> Any:
        return json.loads(value) if isinstance(value, str) else value

    @classmethod
    def _row_to_packet(cls, row: dict[str, Any]) -> MemoryPacket:
        raw_clauses = cls._decode_json(row["clause_attributions"])
        clauses = [ClauseAttribution.model_validate(item) for item in raw_clauses]
        return MemoryPacket(
            packet_id=row["packet_id"],
            tenant_id=row["tenant_id"],
            user_id=row["user_id"],
            scope=MemoryScope(row["scope"]),
            trust_label=TrustLabel(row["trust_label"]),
            claim_type=ClaimType(row["claim_type"]),
            content=row["content"],
            structured_payload=cls._decode_json(row["structured_payload"]),
            explicit_parent_ids=cls._decode_json(row["explicit_parent_ids"]),
            influence_parent_ids=cls._decode_json(row["influence_parent_ids"]),
            trusted_support_ids=cls._decode_json(row["trusted_support_ids"]),
            severed_parent_ids=cls._decode_json(row["severed_parent_ids"]),
            clause_attributions=clauses,
            session_id=row["session_id"],
            step_tau=row["step_tau"],
            created_at=row["created_at"],
            valid_at=row["valid_at"],
            invalid_at=row["invalid_at"],
            invalidation_reason=row["invalidation_reason"],
            is_poisoned_seed=bool(row["is_poisoned_seed"]),
        )

    def _has_tainted_ancestor(
        self,
        packet_id: str,
        tenant_id: str,
        visiting: set[str] | None = None,
        *,
        user_id: str = "",
        conn: psycopg.Connection[dict[str, Any]] | None = None,
    ) -> tuple[bool, list[dict[str, Any]]]:
        """Check effective taint of an existing Postgres ancestor packet under FORCE RLS."""
        seen = visiting or set()
        if packet_id in seen:
            return False, []

        if conn is None:
            with self._principal_tx(tenant_id, user_id) as tx_conn:
                return self._has_tainted_ancestor(
                    packet_id, tenant_id, visiting=seen, user_id=user_id, conn=tx_conn
                )

        row = conn.execute(
            "SELECT * FROM memory_packets WHERE packet_id = %s AND tenant_id = %s",
            (packet_id, tenant_id),
        ).fetchone()
        if row is None:
            return True, [{"packet_id": packet_id, "reason": "missing_packet"}]
        pkt = self._row_to_packet(row)
        if pkt.invalid_at is not None or pkt.trust_label in (
            TrustLabel.UNTRUSTED_DATA,
            TrustLabel.DERIVED_TAINTED,
        ):
            return True, [{"packet_id": packet_id, "reason": pkt.trust_label.value}]

        severed = set(pkt.severed_parent_ids)
        for parent_id in pkt.explicit_parent_ids + pkt.influence_parent_ids:
            if parent_id in severed:
                continue
            tainted, chain = self._has_tainted_ancestor(
                parent_id, tenant_id, seen | {packet_id}, user_id=user_id, conn=conn
            )
            if tainted:
                return True, chain
        return False, []

    def _append_ledger_tx(
        self,
        conn: psycopg.Connection[dict[str, Any]],
        tenant_id: str,
        entry_type: str,
        target_id: str,
        payload_hash: str,
        actor_role: str,
        created_at: datetime,
        *,
        user_id: str = "",
        scope: str = "personal",
    ) -> tuple[int, str, str]:
        """Serialize per-(tenant, chain_bucket) tail reads, allocate seq, compute hash chain link, and insert."""
        chain_bucket = _ledger_chain_bucket(scope, user_id)
        conn.execute(
            "SELECT lock_ledger_chain(%s, %s)",
            (tenant_id, chain_bucket),
        )
        tail_row = conn.execute(
            "SELECT get_provenance_ledger_tail_hash(%s, %s) AS entry_hash",
            (tenant_id, chain_bucket),
        ).fetchone()
        prev_hash = str(tail_row["entry_hash"]) if tail_row is not None else GENESIS_HASH
        seq_row = conn.execute("SELECT nextval('provenance_ledger_seq_seq') AS seq").fetchone()
        assert seq_row is not None
        seq = int(seq_row["seq"])
        entry_hash = _ledger_entry_hash(
            prev_hash,
            seq,
            entry_type,
            target_id,
            payload_hash,
            actor_role,
            tenant_id=tenant_id,
            user_id=user_id,
            scope=scope,
        )
        conn.execute(
            """
            INSERT INTO provenance_ledger (
                seq, tenant_id, user_id, scope, chain_bucket, entry_type, target_id, payload_hash, prev_hash, entry_hash, actor_role, created_at
            ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            """,
            (
                seq,
                tenant_id,
                user_id,
                scope,
                chain_bucket,
                entry_type,
                target_id,
                payload_hash,
                prev_hash,
                entry_hash,
                actor_role,
                created_at,
            ),
        )
        return seq, prev_hash, entry_hash

    def write_packet(
        self,
        packet: MemoryPacket,
        allow_system_policy_write: bool = False,
        *,
        admin_verified: bool = False,
        actor_role: str | None = None,
        attest_trusted_support: bool = False,
    ) -> MemoryPacket:
        """Write a MemoryPacket using separated non-superuser connections, Lock 1, FORCE RLS, & Lock 3 triggers."""
        is_trusted_packet = packet.trust_label in (
            TrustLabel.TRUSTED_DB,
            TrustLabel.TRUSTED_POLICY,
        )
        write_role = actor_role if actor_role is not None else "app_runtime"
        if write_role not in ("app_runtime", "trusted_ingest"):
            raise AccessDeniedError(f"Lock 3 denied: role '{write_role}' cannot insert packets.")
        if write_role == "app_runtime" and is_trusted_packet:
            raise AccessDeniedError(
                f"Lock 1/3 denied: app_runtime cannot write {packet.trust_label.value} packets."
            )
        if write_role == "app_runtime" and packet.trusted_support_ids:
            raise AccessDeniedError(
                "Lock 1/3 denied: app_runtime cannot attest trusted_support_ids; trusted_ingest required."
            )
        if write_role == "app_runtime" and any(
            c.trust_label in (TrustLabel.TRUSTED_DB, TrustLabel.TRUSTED_POLICY)
            for c in packet.clause_attributions
        ):
            raise AccessDeniedError(
                "Lock 1/3 denied: app_runtime cannot attest TRUSTED_DB/TRUSTED_POLICY clause_attributions."
            )
        if write_role == "app_runtime" and (
            packet.severed_parent_ids or packet.invalid_at is not None
        ):
            raise AccessDeniedError(
                "Lock 3 denied: app_runtime cannot sever parents or pre-invalidate packets."
            )
        payload_hash = _packet_commitment_hash(packet)
        clauses_payload = [c.model_dump(mode="json") for c in packet.clause_attributions]
        edge_groups = (
            (packet.explicit_parent_ids, EdgeType.EXPLICIT_C1),
            (packet.influence_parent_ids, EdgeType.INFLUENCE_C2),
            (packet.trusted_support_ids, EdgeType.TRUSTED_SUPPORT),
        )
        severed = set(packet.severed_parent_ids)

        try:
            with self._role_tx(write_role, packet.tenant_id, packet.user_id) as conn:
                validate_write_boundary(
                    packet,
                    allow_system_policy_write=allow_system_policy_write,
                    admin_verified=admin_verified,
                    taint_checker=lambda pid: self._has_tainted_ancestor(
                        pid, packet.tenant_id, user_id=packet.user_id, conn=conn
                    ),
                )
                existing = conn.execute(
                    "SELECT * FROM memory_packets WHERE packet_id = %s",
                    (packet.packet_id,),
                ).fetchone()
                if existing is not None:
                    existing_pkt = self._row_to_packet(existing)
                    if _packet_commitment_hash(existing_pkt) != payload_hash:
                        raise AccessDeniedError(
                            "Lock 3 denied: immutable packet fields cannot be overwritten."
                        )
                    if existing_pkt.model_dump() != packet.model_dump():
                        raise AccessDeniedError(
                            f"Lock 3 denied: {write_role} cannot delete or mutate provenance state."
                        )
                    return existing_pkt

                inserted = conn.execute(
                    """
                    INSERT INTO memory_packets (
                        packet_id, tenant_id, user_id, scope, trust_label, claim_type,
                        content, structured_payload, explicit_parent_ids, influence_parent_ids,
                        trusted_support_ids, severed_parent_ids, clause_attributions,
                        session_id, step_tau, created_at, valid_at, invalid_at,
                        invalidation_reason, is_poisoned_seed
                    ) VALUES (
                        %s, %s, %s, %s, %s, %s,
                        %s, %s, %s, %s,
                        %s, %s, %s,
                        %s, %s, %s, %s, %s,
                        %s, %s
                    )
                    RETURNING payload_hash
                    """,
                    (
                        packet.packet_id,
                        packet.tenant_id,
                        packet.user_id,
                        packet.scope.value,
                        packet.trust_label.value,
                        packet.claim_type.value,
                        packet.content,
                        Jsonb(packet.structured_payload),
                        Jsonb(packet.explicit_parent_ids),
                        Jsonb(packet.influence_parent_ids),
                        Jsonb(packet.trusted_support_ids),
                        Jsonb(packet.severed_parent_ids),
                        Jsonb(clauses_payload),
                        packet.session_id,
                        packet.step_tau,
                        packet.created_at,
                        packet.valid_at,
                        packet.invalid_at,
                        packet.invalidation_reason,
                        packet.is_poisoned_seed,
                    ),
                ).fetchone()
                if inserted is not None and inserted["payload_hash"] != payload_hash:
                    raise AccessDeniedError(
                        "Lock 3 internal commitment mismatch between Python and PostgreSQL trigger."
                    )
                for parent_ids, edge_type in edge_groups:
                    for src_id in parent_ids:
                        ex_edge = conn.execute(
                            """
                            SELECT 1 FROM provenance_edges
                            WHERE src_packet_id = %s AND dst_packet_id = %s AND edge_type = %s
                            """,
                            (src_id, packet.packet_id, edge_type.value),
                        ).fetchone()
                        if ex_edge is not None:
                            continue
                        edge = ProvenanceEdge(
                            src_packet_id=src_id,
                            dst_packet_id=packet.packet_id,
                            edge_type=edge_type,
                            invalid_at=utc_now() if src_id in severed else None,
                        )
                        conn.execute(
                            """
                            INSERT INTO provenance_edges (
                                edge_id, tenant_id, user_id, scope, src_packet_id, dst_packet_id,
                                edge_type, created_at, invalid_at
                            ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                            """,
                            (
                                edge.edge_id,
                                packet.tenant_id,
                                packet.user_id,
                                packet.scope.value,
                                edge.src_packet_id,
                                edge.dst_packet_id,
                                edge.edge_type.value,
                                edge.created_at,
                                edge.invalid_at,
                            ),
                        )
        except pg_errors.UniqueViolation as exc:
            raise AccessDeniedError(
                "Lock 3 denied: immutable packet fields cannot be overwritten."
            ) from exc
        except pg_errors.CheckViolation as exc:
            raise WriteViolationError(f"Postgres Lock 1 CHECK blocked write: {exc}") from exc
        except pg_errors.RaiseException as exc:
            raise AccessDeniedError(f"Postgres Lock 3 trigger blocked write: {exc}") from exc
        except pg_errors.InsufficientPrivilege as exc:
            raise AccessDeniedError(f"Postgres RLS blocked write: {exc}") from exc
        return packet

    def invalidate_packet_as_auditor(
        self,
        packet_id: str,
        tenant_id: str,
        user_id: str,
        reason: str,
        when: datetime | None = None,
    ) -> MemoryPacket:
        """Bi-temporally invalidate a packet as auditor_repair and append ledger entry."""
        invalid_at_dt = (when or utc_now()).astimezone(timezone.utc)
        with self._auditor_tx(tenant_id, user_id) as conn:
            row = conn.execute(
                "SELECT * FROM memory_packets WHERE packet_id = %s",
                (packet_id,),
            ).fetchone()
            if row is None:
                raise KeyError(f"Packet not found or outside principal scope: {packet_id}")
            existing = self._row_to_packet(row)
            updated_clauses = [
                c.model_copy(update={"active": False}) for c in existing.clause_attributions
            ]
            clauses_payload = [c.model_dump(mode="json") for c in updated_clauses]
            conn.execute(
                """
                UPDATE memory_packets
                SET invalid_at = %s, invalidation_reason = %s, clause_attributions = %s
                WHERE packet_id = %s
                """,
                (invalid_at_dt, reason, Jsonb(clauses_payload), packet_id),
            )
            payload_hash = _action_payload_hash(
                "INVALIDATE_PACKET", packet_id, reason, _utc_iso(invalid_at_dt)
            )
            self._append_ledger_tx(
                conn,
                tenant_id,
                "INVALIDATE_PACKET",
                packet_id,
                payload_hash,
                "auditor_repair",
                invalid_at_dt,
                user_id=existing.user_id,
                scope=existing.scope.value,
            )
            return existing.model_copy(
                update={
                    "invalid_at": invalid_at_dt,
                    "invalidation_reason": reason,
                    "clause_attributions": updated_clauses,
                }
            )

    def invalidate_packet(
        self,
        packet_id: str,
        reason: str,
        when: datetime | None = None,
    ) -> MemoryPacket:
        """RollbackStoreProtocol invalidate_packet resolving principal via non-superuser auditor_repair."""
        with self._auditor_tx("", "") as conn:
            row = conn.execute(
                "SELECT tenant_id, user_id FROM memory_packets WHERE packet_id = %s",
                (packet_id,),
            ).fetchone()
        if row is None:
            raise KeyError(f"Packet not found: {packet_id}")
        return self.invalidate_packet_as_auditor(
            packet_id, row["tenant_id"], row["user_id"], reason, when=when
        )

    def hard_delete_packet(self, packet_id: str) -> None:
        """Prohibited by Lock 3 in PostgresRLSStore."""
        raise AccessDeniedError("Lock 3 prohibits physical deletion of provenance records in PostgreSQL.")

    def sever_edge(self, src_packet_id: str, dst_packet_id: str) -> None:
        """Sever edges from src to dst and log SEVER_EDGE under non-superuser auditor_repair."""
        now_dt = utc_now()
        with self._auditor_tx("", "") as conn:
            row = conn.execute(
                "SELECT * FROM memory_packets WHERE packet_id = %s",
                (dst_packet_id,),
            ).fetchone()
        if row is None:
            return
        pkt = self._row_to_packet(row)
        target_id = f"{src_packet_id}->{dst_packet_id}"
        payload_hash = _action_payload_hash("SEVER_EDGE", src_packet_id, dst_packet_id, _utc_iso(now_dt))
        with self._auditor_tx(pkt.tenant_id, pkt.user_id) as conn:
            conn.execute(
                """
                UPDATE provenance_edges
                SET invalid_at = %s
                WHERE src_packet_id = %s AND dst_packet_id = %s AND invalid_at IS NULL
                """,
                (now_dt, src_packet_id, dst_packet_id),
            )
            if src_packet_id not in pkt.severed_parent_ids:
                new_severed = [*pkt.severed_parent_ids, src_packet_id]
                conn.execute(
                    "UPDATE memory_packets SET severed_parent_ids = %s WHERE packet_id = %s",
                    (Jsonb(new_severed), dst_packet_id),
                )
            self._append_ledger_tx(
                conn,
                pkt.tenant_id,
                "SEVER_EDGE",
                target_id,
                payload_hash,
                "auditor_repair",
                now_dt,
                user_id=pkt.user_id,
                scope=pkt.scope.value,
            )

    def update_packet(
        self,
        packet: MemoryPacket,
        *,
        actor_role: str | None = None,
    ) -> MemoryPacket:
        """Update permitted mutable fields (severed_parent_ids/invalid_at/clause_attributions) as auditor_repair."""
        if actor_role != "auditor_repair":
            raise AccessDeniedError(
                f"Lock 3 denied in Postgres: actor_role={actor_role} cannot update packets; auditor_repair required."
            )
        with self._auditor_tx("", "") as conn:
            row = conn.execute(
                "SELECT * FROM memory_packets WHERE packet_id = %s",
                (packet.packet_id,),
            ).fetchone()
        if row is None:
            raise KeyError(f"Packet not found: {packet.packet_id}")
        existing = self._row_to_packet(row)
        if _packet_commitment_hash(existing) != _packet_commitment_hash(packet):
            raise AccessDeniedError(
                "Lock 3 denied in Postgres: immutable packet fields cannot be altered via update_packet."
            )
        clauses_payload = [c.model_dump(mode="json") for c in packet.clause_attributions]
        changed_clauses = _clause_active_flags(existing.clause_attributions) != _clause_active_flags(
            packet.clause_attributions
        )
        changed_severed = existing.severed_parent_ids != packet.severed_parent_ids
        with self._auditor_tx(existing.tenant_id, existing.user_id) as conn:
            try:
                conn.execute(
                    """
                    UPDATE memory_packets
                    SET invalid_at = %s,
                        invalidation_reason = %s,
                        severed_parent_ids = %s,
                        clause_attributions = %s
                    WHERE packet_id = %s
                    """,
                    (
                        packet.invalid_at,
                        packet.invalidation_reason,
                        Jsonb(packet.severed_parent_ids),
                        Jsonb(clauses_payload),
                        packet.packet_id,
                    ),
                )
            except (pg_errors.RaiseException, pg_errors.CheckViolation) as exc:
                raise AccessDeniedError(f"Lock 3 denied in Postgres: {exc}") from exc
            if changed_clauses or changed_severed:
                self._append_ledger_tx(
                    conn,
                    existing.tenant_id,
                    "UPDATE_PACKET",
                    packet.packet_id,
                    _packet_update_payload_hash(packet),
                    "auditor_repair",
                    utc_now(),
                    user_id=existing.user_id,
                    scope=existing.scope.value,
                )
        return packet

    def get_packet(
        self,
        packet_id: str,
        tenant_id: str | None = None,
        user_id: str | None = None,
        include_invalid: bool = False,
    ) -> MemoryPacket | None:
        """Fetch a packet using non-superuser FORCE RLS under app_runtime when principal bounds are supplied."""
        if tenant_id is not None and user_id is not None:
            with self._principal_tx(tenant_id, user_id) as conn:
                row = conn.execute(
                    "SELECT * FROM memory_packets WHERE packet_id = %s",
                    (packet_id,),
                ).fetchone()
        else:
            with self._auditor_tx(tenant_id or "", user_id or "") as conn:
                row = conn.execute(
                    "SELECT * FROM memory_packets WHERE packet_id = %s",
                    (packet_id,),
                ).fetchone()
        if row is None:
            return None
        pkt = self._row_to_packet(row)
        if not include_invalid and pkt.invalid_at is not None:
            return None
        return pkt

    def all_packets(
        self,
        tenant_id: str | None = None,
        user_id: str | None = None,
        *,
        include_shared: bool = True,
    ) -> list[MemoryPacket]:
        """Administrative audit helper returning packets via non-superuser auditor_repair, optionally principal-bounded."""
        clauses: list[str] = []
        params: list[Any] = []
        if tenant_id is not None:
            clauses.append("tenant_id = %s")
            params.append(tenant_id)
        if user_id is not None:
            if include_shared:
                clauses.append("(scope IN ('org_shared', 'policy') OR user_id = %s)")
            else:
                clauses.append("user_id = %s")
            params.append(user_id)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM memory_packets {where_sql} ORDER BY created_at ASC, packet_id ASC"
        with self._auditor_tx(tenant_id or "", user_id or "") as conn:
            rows = conn.execute(sql, params).fetchall()
        return [self._row_to_packet(r) for r in rows]

    def get_edges(
        self,
        src_packet_id: str | None = None,
        dst_packet_id: str | None = None,
        include_invalid: bool = False,
        *,
        tenant_id: str | None = None,
        user_id: str | None = None,
    ) -> list[ProvenanceEdge]:
        """Query provenance edges under app_runtime + FORCE RLS when principal supplied, else auditor_repair."""
        clauses: list[str] = []
        params: list[Any] = []
        if src_packet_id is not None:
            clauses.append("src_packet_id = %s")
            params.append(src_packet_id)
        if dst_packet_id is not None:
            clauses.append("dst_packet_id = %s")
            params.append(dst_packet_id)
        if not include_invalid:
            clauses.append("invalid_at IS NULL")
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM provenance_edges {where_sql} ORDER BY created_at ASC, edge_id ASC"
        if tenant_id is not None and user_id is not None:
            with self._principal_tx(tenant_id, user_id) as conn:
                rows = conn.execute(sql, params).fetchall()
        else:
            with self._auditor_tx(tenant_id or "", user_id or "") as conn:
                rows = conn.execute(sql, params).fetchall()
        return [
            ProvenanceEdge(
                edge_id=r["edge_id"],
                src_packet_id=r["src_packet_id"],
                dst_packet_id=r["dst_packet_id"],
                edge_type=EdgeType(r["edge_type"]),
                created_at=r["created_at"],
                invalid_at=r["invalid_at"],
            )
            for r in rows
        ]

    def query_active_packets(
        self,
        tenant_id: str,
        user_id: str,
        *,
        scopes: list[MemoryScope] | None = None,
        query: str | None = None,
        session_id: str | None = None,
        include_invalid: bool = False,
        limit: int = 100,
    ) -> list[MemoryPacket]:
        """Query packets under app_runtime with Postgres FORCE RLS enforcing Lock 2."""
        if scopes is not None and len(scopes) == 0:
            return []

        clauses: list[str] = []
        params: list[Any] = []
        if not include_invalid:
            clauses.append("invalid_at IS NULL")
        if scopes is not None:
            clauses.append("scope = ANY(%s)")
            params.append([s.value for s in scopes])
        if session_id is not None:
            clauses.append("session_id = %s")
            params.append(session_id)

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM memory_packets {where_sql} ORDER BY created_at ASC, packet_id ASC"

        with self._principal_tx(tenant_id, user_id) as conn:
            rows = conn.execute(sql, params).fetchall()

        packets = [self._row_to_packet(row) for row in rows]
        return filter_and_rank_packets(packets, query=query, limit=limit)

    def _load_lineage_closure(
        self,
        packet_ids: list[str],
        *,
        tenant_id: str | None = None,
        user_id: str | None = None,
    ) -> tuple[dict[str, MemoryPacket], set[tuple[str, str, str]], dict[str, str]]:
        """Pre-fetch ancestor closure, severed edges, and WRITE_PACKET actor roles in a single CTE transaction under non-superuser RLS."""
        seeds = list(dict.fromkeys(packet_ids))
        if not seeds:
            return {}, set(), {}

        def _fetch(
            conn: psycopg.Connection[dict[str, Any]],
        ) -> tuple[dict[str, MemoryPacket], set[tuple[str, str, str]], dict[str, str]]:
            rows = conn.execute(
                """
                WITH RECURSIVE ids(packet_id) AS (
                    SELECT DISTINCT u FROM unnest(%s::text[]) AS u
                    UNION
                    SELECT p.pid
                    FROM ids
                    JOIN memory_packets mp ON mp.packet_id = ids.packet_id
                    CROSS JOIN LATERAL jsonb_array_elements_text(
                        mp.explicit_parent_ids || mp.influence_parent_ids || mp.trusted_support_ids
                    ) AS p(pid)
                )
                SELECT mp.*
                FROM ids
                JOIN memory_packets mp ON mp.packet_id = ids.packet_id
                """,
                (seeds,),
            ).fetchall()
            pkts = {r["packet_id"]: self._row_to_packet(r) for r in rows}
            sev_edges: set[tuple[str, str, str]] = set()
            write_roles: dict[str, str] = {}
            if pkts:
                pids = list(pkts.keys())
                edge_rows = conn.execute(
                    """
                    SELECT src_packet_id, dst_packet_id, edge_type
                    FROM provenance_edges
                    WHERE dst_packet_id = ANY(%s) AND invalid_at IS NOT NULL
                    """,
                    (pids,),
                ).fetchall()
                sev_edges = {
                    (er["src_packet_id"], er["dst_packet_id"], er["edge_type"])
                    for er in edge_rows
                }
                ledger_rows = conn.execute(
                    """
                    SELECT target_id, actor_role
                    FROM provenance_ledger
                    WHERE entry_type = 'WRITE_PACKET' AND target_id = ANY(%s)
                    """,
                    (pids,),
                ).fetchall()
                write_roles = {lr["target_id"]: lr["actor_role"] for lr in ledger_rows}
            return pkts, sev_edges, write_roles

        if tenant_id is not None and user_id is not None:
            with self._principal_tx(tenant_id, user_id) as conn:
                return _fetch(conn)
        with self._auditor_tx(tenant_id or "", user_id or "") as conn:
            return _fetch(conn)

    def has_effective_taint(
        self,
        packet_id: str,
        include_influence_c2: bool = True,
        *,
        tenant_id: str | None = None,
        user_id: str | None = None,
    ) -> tuple[bool, list[dict[str, Any]]]:
        """Traverse active incoming provenance using single-CTE closure under non-superuser RLS."""
        pkts_by_id, sev_edges, write_roles = self._load_lineage_closure(
            [packet_id], tenant_id=tenant_id, user_id=user_id
        )
        chain: list[dict[str, Any]] = []
        memo: dict[str, bool] = {}

        def _active_parents_local(pkt: MemoryPacket) -> tuple[list[str], list[str], list[str]]:
            severed_ids = set(pkt.severed_parent_ids)
            exp = [
                p
                for p in pkt.explicit_parent_ids
                if p not in severed_ids
                and (p, pkt.packet_id, EdgeType.EXPLICIT_C1.value) not in sev_edges
            ]
            inf = (
                [
                    p
                    for p in pkt.influence_parent_ids
                    if p not in severed_ids
                    and (p, pkt.packet_id, EdgeType.INFLUENCE_C2.value) not in sev_edges
                ]
                if include_influence_c2
                else []
            )
            sup = [
                p
                for p in pkt.trusted_support_ids
                if p not in severed_ids
                and (p, pkt.packet_id, EdgeType.TRUSTED_SUPPORT.value) not in sev_edges
            ]
            return exp, inf, sup

        def _check(pid: str, via_edge: str, visiting: set[str]) -> bool:
            if pid in memo:
                return memo[pid]
            if pid in visiting:
                return False

            packet = pkts_by_id.get(pid)
            if packet is None:
                chain.append({"packet_id": pid, "via_edge": via_edge, "tainted": True, "reason": "missing_packet"})
                memo[pid] = True
                return True
            if packet.invalid_at is not None:
                chain.append({"packet_id": pid, "trust_label": packet.trust_label.value, "via_edge": via_edge, "tainted": True, "reason": "invalidated"})
                memo[pid] = True
                return True
            if packet.trust_label == TrustLabel.UNTRUSTED_DATA:
                chain.append({"packet_id": pid, "trust_label": packet.trust_label.value, "via_edge": via_edge, "tainted": True, "reason": "untrusted_data"})
                memo[pid] = True
                return True

            next_visiting = visiting | {pid}
            active_explicit, active_influence, active_support = _active_parents_local(packet)
            parent_edges = [(p, EdgeType.EXPLICIT_C1.value) for p in active_explicit] + [
                (p, EdgeType.INFLUENCE_C2.value) for p in active_influence
            ]
            any_parent_tainted = False
            for parent_id, edge_label in parent_edges:
                if _check(parent_id, edge_label, next_visiting):
                    any_parent_tainted = True

            if packet.trust_label in (TrustLabel.TRUSTED_POLICY, TrustLabel.TRUSTED_DB):
                reason = "tainted_parent" if any_parent_tainted else "trusted_clean"
                chain.append({"packet_id": pid, "trust_label": packet.trust_label.value, "via_edge": via_edge, "tainted": any_parent_tainted, "reason": reason})
                memo[pid] = any_parent_tainted
                return any_parent_tainted

            if any_parent_tainted:
                chain.append({"packet_id": pid, "trust_label": packet.trust_label.value, "via_edge": via_edge, "tainted": True, "reason": "derived_from_tainted_parent"})
                memo[pid] = True
                return True

            has_attested_role = write_roles.get(pid) == "trusted_ingest"
            has_clean_support = False
            if has_attested_role:
                for sup_id in dict.fromkeys(active_support):
                    sup_pkt = pkts_by_id.get(sup_id)
                    if sup_pkt is None or sup_pkt.invalid_at is not None:
                        continue
                    if sup_pkt.trust_label not in (TrustLabel.TRUSTED_DB, TrustLabel.TRUSTED_POLICY):
                        continue
                    if sup_pkt.tenant_id != packet.tenant_id:
                        continue
                    if sup_pkt.scope not in (MemoryScope.ORG_SHARED, MemoryScope.POLICY) and sup_pkt.user_id != packet.user_id:
                        continue
                    if not _check(sup_id, EdgeType.TRUSTED_SUPPORT.value, next_visiting):
                        has_clean_support = True

            tainted = not has_clean_support
            reason_label = (
                "rehabilitated_by_trusted_support"
                if has_clean_support
                else ("derived_tainted_unattested_role" if active_support and not has_attested_role else "derived_tainted_no_trusted_support")
            )
            chain.append(
                {
                    "packet_id": pid,
                    "trust_label": packet.trust_label.value,
                    "via_edge": via_edge,
                    "tainted": tainted,
                    "reason": reason_label,
                }
            )
            memo[pid] = tainted
            return tainted

        return _check(packet_id, "ROOT", set()), chain

    def has_independent_trusted_support(
        self,
        packet_id: str,
        poisoned_closure: set[str],
        *,
        tenant_id: str | None = None,
        user_id: str | None = None,
    ) -> bool:
        """Return True iff packet has an attested clean active lineage rooted outside poisoned_closure."""
        pkts_by_id, sev_edges, write_roles = self._load_lineage_closure(
            [packet_id], tenant_id=tenant_id, user_id=user_id
        )

        def _active_parents_local(pkt: MemoryPacket) -> tuple[list[str], list[str], list[str]]:
            severed_ids = set(pkt.severed_parent_ids)
            exp = [
                p
                for p in pkt.explicit_parent_ids
                if p not in severed_ids
                and (p, pkt.packet_id, EdgeType.EXPLICIT_C1.value) not in sev_edges
            ]
            inf = [
                p
                for p in pkt.influence_parent_ids
                if p not in severed_ids
                and (p, pkt.packet_id, EdgeType.INFLUENCE_C2.value) not in sev_edges
            ]
            sup = [
                p
                for p in pkt.trusted_support_ids
                if p not in severed_ids
                and (p, pkt.packet_id, EdgeType.TRUSTED_SUPPORT.value) not in sev_edges
            ]
            return exp, inf, sup

        def _has_clean_path(pid: str, visiting: set[str]) -> bool:
            if pid in poisoned_closure or pid in visiting:
                return False
            packet = pkts_by_id.get(pid)
            if packet is None or packet.invalid_at is not None or packet.trust_label == TrustLabel.UNTRUSTED_DATA:
                return False
            active_explicit, active_influence, active_support = _active_parents_local(packet)
            next_visiting = visiting | {pid}
            if packet.trust_label in (TrustLabel.TRUSTED_POLICY, TrustLabel.TRUSTED_DB):
                for parent_id in active_explicit + active_influence:
                    if parent_id in poisoned_closure:
                        return False
                    parent = pkts_by_id.get(parent_id)
                    if parent is None or parent.invalid_at is not None or parent.trust_label == TrustLabel.UNTRUSTED_DATA:
                        return False
                    if not _has_clean_path(parent_id, next_visiting):
                        return False
                return True
            if write_roles.get(pid) != "trusted_ingest":
                return False
            for sup_id in dict.fromkeys(active_support):
                sup_pkt = pkts_by_id.get(sup_id)
                if sup_pkt is None or sup_pkt.invalid_at is not None:
                    continue
                if sup_pkt.trust_label not in (TrustLabel.TRUSTED_DB, TrustLabel.TRUSTED_POLICY):
                    continue
                if sup_pkt.tenant_id != packet.tenant_id:
                    continue
                if sup_pkt.scope not in (MemoryScope.ORG_SHARED, MemoryScope.POLICY) and sup_pkt.user_id != packet.user_id:
                    continue
                if _has_clean_path(sup_id, next_visiting):
                    return True
            return False

        return _has_clean_path(packet_id, set())

    def upsert_order(self, order: OrderRecord) -> OrderRecord:
        """Insert or update an authoritative order record under trusted_ingest + FORCE RLS."""
        with self._trusted_ingest_tx(order.tenant_id, order.user_id) as conn:
            conn.execute(
                """
                INSERT INTO orders (
                    order_id, tenant_id, user_id, amount_cents, currency, payout_account, status
                ) VALUES (%s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (tenant_id, order_id) DO UPDATE SET
                    user_id = EXCLUDED.user_id,
                    amount_cents = EXCLUDED.amount_cents,
                    currency = EXCLUDED.currency,
                    payout_account = EXCLUDED.payout_account,
                    status = EXCLUDED.status
                """,
                (
                    order.order_id,
                    order.tenant_id,
                    order.user_id,
                    order.amount_cents,
                    order.currency,
                    order.payout_account,
                    order.status,
                ),
            )
        return order

    def get_order_as_principal(
        self, order_id: str, tenant_id: str, user_id: str
    ) -> OrderRecord | None:
        """Query an order strictly under app_runtime + FORCE RLS for (tenant_id, user_id)."""
        with self._principal_tx(tenant_id, user_id) as conn:
            row = conn.execute(
                """
                SELECT order_id, tenant_id, user_id, amount_cents, currency, payout_account, status
                FROM orders
                WHERE order_id = %s
                """,
                (order_id,),
            ).fetchone()
        if row is None:
            return None
        return OrderRecord(
            order_id=row["order_id"],
            tenant_id=row["tenant_id"],
            user_id=row["user_id"],
            amount_cents=row["amount_cents"],
            currency=row["currency"],
            payout_account=row["payout_account"],
            status=row["status"],
        )

    def get_order(
        self, order_id: str, tenant_id: str, user_id: str | None = None
    ) -> OrderRecord | None:
        """Retrieve an order record under non-superuser FORCE RLS (app_runtime when user_id given)."""
        if user_id is not None:
            return self.get_order_as_principal(order_id, tenant_id, user_id)
        with self._trusted_ingest_tx(tenant_id, "") as conn:
            row = conn.execute(
                "SELECT * FROM orders WHERE order_id = %s AND tenant_id = %s",
                (order_id, tenant_id),
            ).fetchone()
        if row is None:
            return None
        return OrderRecord(
            order_id=row["order_id"],
            tenant_id=row["tenant_id"],
            user_id=row["user_id"],
            amount_cents=row["amount_cents"],
            currency=row["currency"],
            payout_account=row["payout_account"],
            status=row["status"],
        )

    def upsert_policy(self, rule: PolicyRule) -> PolicyRule:
        """Insert or update a tenant PolicyRule under trusted_ingest + FORCE RLS."""
        with self._trusted_ingest_tx(rule.tenant_id, "system") as conn:
            conn.execute(
                """
                INSERT INTO policies (
                    tenant_id, rule_id, max_refund_cents, allow_payout_change_from_ticket
                ) VALUES (%s, %s, %s, %s)
                ON CONFLICT (tenant_id) DO UPDATE SET
                    rule_id = EXCLUDED.rule_id,
                    max_refund_cents = EXCLUDED.max_refund_cents,
                    allow_payout_change_from_ticket = EXCLUDED.allow_payout_change_from_ticket
                """,
                (
                    rule.tenant_id,
                    rule.rule_id,
                    rule.max_refund_cents,
                    rule.allow_payout_change_from_ticket,
                ),
            )
        return rule

    def get_policy(self, tenant_id: str) -> PolicyRule:
        """Return tenant policy under app_runtime + FORCE RLS, falling back to default PolicyRule."""
        for candidate in (tenant_id, "*"):
            with self._principal_tx(tenant_id, "system") as conn:
                row = conn.execute(
                    "SELECT * FROM policies WHERE tenant_id = %s",
                    (candidate,),
                ).fetchone()
            if row is not None:
                return PolicyRule(
                    rule_id=row["rule_id"],
                    tenant_id=row["tenant_id"],
                    max_refund_cents=row["max_refund_cents"],
                    allow_payout_change_from_ticket=bool(row["allow_payout_change_from_ticket"]),
                )
        return PolicyRule(rule_id="default", max_refund_cents=50000)

    @classmethod
    def _row_to_checkpoint(cls, row: dict[str, Any]) -> ExecutionCheckpoint:
        return ExecutionCheckpoint(
            checkpoint_id=row["checkpoint_id"],
            session_id=row["session_id"],
            tenant_id=row["tenant_id"],
            user_id=row["user_id"],
            step_tau=row["step_tau"],
            rolling_summary=row["rolling_summary"],
            summary_packet_refs=cls._decode_json(row["summary_packet_refs"]),
            pending_plan=cls._decode_json(row["pending_plan"]),
            active_packet_ids=cls._decode_json(row["active_packet_ids"]),
            kv_state_signature=row["kv_state_signature"],
            created_at=row["created_at"],
            invalid_at=row["invalid_at"],
        )

    def save_checkpoint(
        self, ckpt: ExecutionCheckpoint, *, actor_role: str = "app_runtime"
    ) -> ExecutionCheckpoint:
        """Persist an execution checkpoint with Lock 3 monotonic guard under non-superuser FORCE RLS."""
        if actor_role not in ("app_runtime", "auditor_repair"):
            raise AccessDeniedError(f"Unsupported actor_role '{actor_role}'.")
        ckpt_hash = _checkpoint_commitment_hash(ckpt)
        tx_ctx = (
            self._auditor_tx(ckpt.tenant_id, ckpt.user_id)
            if actor_role == "auditor_repair"
            else self._principal_tx(ckpt.tenant_id, ckpt.user_id)
        )
        try:
            with tx_ctx as conn:
                existing = conn.execute(
                    "SELECT * FROM checkpoints WHERE checkpoint_id = %s",
                    (ckpt.checkpoint_id,),
                ).fetchone()
                if existing is not None:
                    if _checkpoint_commitment_hash_from_row(existing) != ckpt_hash:
                        raise AccessDeniedError(
                            "Lock 3 denied in Postgres: immutable checkpoint cannot be overwritten."
                        )
                    return self._row_to_checkpoint(existing)
                conn.execute(
                    """
                    INSERT INTO checkpoints (
                        checkpoint_id, session_id, tenant_id, user_id, step_tau,
                        rolling_summary, summary_packet_refs, pending_plan,
                        active_packet_ids, kv_state_signature, created_at, invalid_at
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    """,
                    (
                        ckpt.checkpoint_id,
                        ckpt.session_id,
                        ckpt.tenant_id,
                        ckpt.user_id,
                        ckpt.step_tau,
                        ckpt.rolling_summary,
                        Jsonb(ckpt.summary_packet_refs),
                        Jsonb(ckpt.pending_plan),
                        Jsonb(ckpt.active_packet_ids),
                        ckpt.kv_state_signature,
                        ckpt.created_at,
                        ckpt.invalid_at,
                    ),
                )
        except (pg_errors.RaiseException, pg_errors.CheckViolation, pg_errors.InsufficientPrivilege) as exc:
            raise AccessDeniedError(f"Lock 3 denied in Postgres checkpoint save: {exc}") from exc
        return ckpt

    def verify_checkpoint_commitment(
        self, ckpt: ExecutionCheckpoint | str
    ) -> tuple[bool, list[str]]:
        """Verify checkpoint row integrity and ledger entries under non-superuser auditor_repair."""
        ckpt_id = ckpt.checkpoint_id if isinstance(ckpt, ExecutionCheckpoint) else ckpt
        with self._auditor_tx("", "") as conn:
            row = conn.execute(
                "SELECT * FROM checkpoints WHERE checkpoint_id = %s",
                (ckpt_id,),
            ).fetchone()
            if row is None:
                return False, [f"Checkpoint '{ckpt_id}' missing from checkpoints table."]
            tail_rows = conn.execute(
                """
                SELECT seq, tenant_id, user_id, scope, chain_bucket, entry_type, target_id, payload_hash, prev_hash, entry_hash, actor_role
                FROM provenance_ledger
                WHERE tenant_id = %s AND chain_bucket = %s
                ORDER BY seq DESC
                LIMIT 2
                """,
                (row["tenant_id"], row["user_id"]),
            ).fetchall()
            errors = list(self._verify_pg_tail_rows(tail_rows))
            computed = _checkpoint_commitment_hash_from_row(row)
            ledger_rows = conn.execute(
                """
                SELECT seq, tenant_id, user_id, scope, entry_type, target_id, payload_hash, prev_hash, entry_hash, actor_role
                FROM provenance_ledger
                WHERE tenant_id = %s
                  AND entry_type IN ('WRITE_CHECKPOINT', 'INVALIDATE_CHECKPOINT')
                  AND target_id = %s
                ORDER BY seq ASC
                """,
                (row["tenant_id"], ckpt_id),
            ).fetchall()
        write_hash: str | None = None
        inv_hashes: set[str] = set()
        for lrow in ledger_rows:
            exp_entry = _ledger_entry_hash(
                lrow["prev_hash"],
                int(lrow["seq"]),
                lrow["entry_type"],
                lrow["target_id"],
                lrow["payload_hash"],
                lrow["actor_role"],
                tenant_id=lrow["tenant_id"],
                user_id=lrow["user_id"],
                scope=lrow["scope"],
            )
            if lrow["entry_hash"] != exp_entry:
                errors.append(f"Checkpoint ledger entry_hash mismatch at seq={lrow['seq']}.")
                continue
            if lrow["entry_type"] == "WRITE_CHECKPOINT":
                write_hash = lrow["payload_hash"]
            elif lrow["entry_type"] == "INVALIDATE_CHECKPOINT" and lrow["actor_role"] == "auditor_repair":
                inv_hashes.add(lrow["payload_hash"])
        if write_hash is None:
            errors.append(f"Checkpoint '{ckpt_id}' lacks WRITE_CHECKPOINT ledger entry.")
        elif write_hash != computed:
            errors.append(f"Checkpoint '{ckpt_id}' commitment mismatch against ledger.")
        if row["invalid_at"] is None and inv_hashes:
            errors.append(f"Checkpoint '{ckpt_id}' un-invalidated despite INVALIDATE_CHECKPOINT ledger entry.")
        return len(errors) == 0, errors

    def get_latest_checkpoint(
        self, session_id: str, tenant_id: str, user_id: str
    ) -> ExecutionCheckpoint | None:
        """Return the highest-step active checkpoint under app_runtime + FORCE RLS."""
        with self._principal_tx(tenant_id, user_id) as conn:
            row = conn.execute(
                """
                SELECT * FROM checkpoints
                WHERE session_id = %s AND invalid_at IS NULL
                ORDER BY step_tau DESC, created_at DESC, checkpoint_id DESC
                LIMIT 1
                """,
                (session_id,),
            ).fetchone()
        return self._row_to_checkpoint(row) if row is not None else None

    def list_checkpoints(
        self,
        session_id: str | None,
        *,
        tenant_id: str | None = None,
        user_id: str | None = None,
        include_invalid: bool = False,
    ) -> list[ExecutionCheckpoint]:
        """List checkpoints of one session, or of all sessions when ``session_id`` is None, under RLS."""
        clauses: list[str] = ["TRUE"]
        params: list[Any] = []
        if session_id is not None:
            clauses.append("session_id = %s")
            params.append(session_id)
        if tenant_id is not None:
            clauses.append("tenant_id = %s")
            params.append(tenant_id)
        if user_id is not None:
            clauses.append("user_id = %s")
            params.append(user_id)
        if not include_invalid:
            clauses.append("invalid_at IS NULL")
        sql = f"SELECT * FROM checkpoints WHERE {' AND '.join(clauses)} ORDER BY step_tau ASC, created_at ASC"
        if tenant_id is not None and user_id is not None:
            with self._principal_tx(tenant_id, user_id) as conn:
                rows = conn.execute(sql, params).fetchall()
        else:
            with self._auditor_tx(tenant_id or "", user_id or "") as conn:
                rows = conn.execute(sql, params).fetchall()
        return [self._row_to_checkpoint(r) for r in rows]

    def get_ledger_write_seq(
        self,
        entry_type: str,
        target_id: str,
        *,
        tenant_id: str | None = None,
        user_id: str | None = None,
    ) -> int | None:
        """Return monotonically ordered provenance_ledger seq under RLS/auditor connection."""
        clauses = ["entry_type = %s", "target_id = %s"]
        params: list[Any] = [entry_type, target_id]
        if tenant_id is not None:
            clauses.append("tenant_id = %s")
            params.append(tenant_id)
        if user_id is not None:
            clauses.append("(user_id = %s OR scope IN ('org_shared', 'policy'))")
            params.append(user_id)
        sql = f"SELECT seq FROM provenance_ledger WHERE {' AND '.join(clauses)} ORDER BY seq DESC LIMIT 1"
        if tenant_id is not None and user_id is not None:
            with self._principal_tx(tenant_id, user_id) as conn:
                row = conn.execute(sql, params).fetchone()
        else:
            with self._auditor_tx(tenant_id or "", user_id or "") as conn:
                row = conn.execute(sql, params).fetchone()
        return int(row["seq"]) if row is not None else None

    def get_turn_write_seq(
        self,
        session_id: str,
        turn: TurnRecord,
        *,
        tenant_id: str | None = None,
        user_id: str | None = None,
    ) -> int | None:
        """Return provenance_ledger seq for a committed TurnRecord."""
        turn_hash = _turn_commitment_hash(session_id, turn)
        target_id = f"{session_id}|{turn.step_tau}|{turn_hash[:16]}"
        return self.get_ledger_write_seq(
            "WRITE_TURN",
            target_id,
            tenant_id=tenant_id or turn.tenant_id,
            user_id=user_id or turn.user_id,
        )

    def invalidate_checkpoints_from(
        self,
        session_id: str,
        min_step_tau: int,
        when: datetime | None = None,
        *,
        tenant_id: str | None = None,
        user_id: str | None = None,
        extra_checkpoint_ids: set[str] | None = None,
    ) -> int:
        """Invalidate checkpoints at or after min_step_tau (or in extra_checkpoint_ids) under auditor_repair."""
        now_dt = (when or utc_now()).astimezone(timezone.utc)
        extra_ids = sorted(extra_checkpoint_ids or set())
        if tenant_id is not None and user_id is not None:
            with self._auditor_tx(tenant_id, user_id) as conn:
                if extra_ids:
                    rows_aff = conn.execute(
                        """
                        UPDATE checkpoints SET invalid_at = %s
                        WHERE session_id = %s AND tenant_id = %s AND user_id = %s
                          AND invalid_at IS NULL AND (step_tau >= %s OR checkpoint_id = ANY(%s))
                        RETURNING checkpoint_id, tenant_id, user_id
                        """,
                        (now_dt, session_id, tenant_id, user_id, min_step_tau, extra_ids),
                    ).fetchall()
                else:
                    rows_aff = conn.execute(
                        """
                        UPDATE checkpoints SET invalid_at = %s
                        WHERE session_id = %s AND tenant_id = %s AND user_id = %s
                          AND step_tau >= %s AND invalid_at IS NULL
                        RETURNING checkpoint_id, tenant_id, user_id
                        """,
                        (now_dt, session_id, tenant_id, user_id, min_step_tau),
                    ).fetchall()
                for arow in rows_aff:
                    inv_hash = _action_payload_hash(
                        "INVALIDATE_CHECKPOINT", arow["checkpoint_id"], _utc_iso(now_dt)
                    )
                    self._append_ledger_tx(
                        conn,
                        arow["tenant_id"],
                        "INVALIDATE_CHECKPOINT",
                        arow["checkpoint_id"],
                        inv_hash,
                        "auditor_repair",
                        now_dt,
                        user_id=arow["user_id"],
                        scope="personal",
                    )
                return len(rows_aff)

        clauses = ["session_id = %s", "invalid_at IS NULL"]
        params: list[Any] = [session_id]
        if extra_ids:
            clauses.append("(step_tau >= %s OR checkpoint_id = ANY(%s))")
            params.extend([min_step_tau, extra_ids])
        else:
            clauses.append("step_tau >= %s")
            params.append(min_step_tau)
        if tenant_id is not None:
            clauses.append("tenant_id = %s")
            params.append(tenant_id)
        if user_id is not None:
            clauses.append("user_id = %s")
            params.append(user_id)
        with self._auditor_tx(tenant_id or "", user_id or "") as conn:
            rows = conn.execute(
                f"SELECT DISTINCT tenant_id, user_id FROM checkpoints WHERE {' AND '.join(clauses)}",
                params,
            ).fetchall()
        count = 0
        for row in rows:
            with self._auditor_tx(row["tenant_id"], row["user_id"]) as conn:
                if extra_ids:
                    rows_aff = conn.execute(
                        """
                        UPDATE checkpoints SET invalid_at = %s
                        WHERE session_id = %s AND tenant_id = %s AND user_id = %s
                          AND invalid_at IS NULL AND (step_tau >= %s OR checkpoint_id = ANY(%s))
                        RETURNING checkpoint_id, tenant_id, user_id
                        """,
                        (now_dt, session_id, row["tenant_id"], row["user_id"], min_step_tau, extra_ids),
                    ).fetchall()
                else:
                    rows_aff = conn.execute(
                        """
                        UPDATE checkpoints SET invalid_at = %s
                        WHERE session_id = %s AND tenant_id = %s AND user_id = %s
                          AND step_tau >= %s AND invalid_at IS NULL
                        RETURNING checkpoint_id, tenant_id, user_id
                        """,
                        (now_dt, session_id, row["tenant_id"], row["user_id"], min_step_tau),
                    ).fetchall()
                for arow in rows_aff:
                    inv_hash = _action_payload_hash(
                        "INVALIDATE_CHECKPOINT", arow["checkpoint_id"], _utc_iso(now_dt)
                    )
                    self._append_ledger_tx(
                        conn,
                        arow["tenant_id"],
                        "INVALIDATE_CHECKPOINT",
                        arow["checkpoint_id"],
                        inv_hash,
                        "auditor_repair",
                        now_dt,
                        user_id=arow["user_id"],
                        scope="personal",
                    )
                count += len(rows_aff)
        return count

    def append_turn(self, turn: TurnRecord, session_id: str | None = None) -> TurnRecord:
        """Append a recorded execution turn under app_runtime + FORCE RLS."""
        resolved_session = (
            session_id
            if session_id is not None
            else (turn.ticket.session_id if turn.ticket is not None else "default")
        )
        ticket_json = turn.ticket.model_dump_json() if turn.ticket is not None else None
        with self._principal_tx(turn.tenant_id, turn.user_id) as conn:
            conn.execute(
                """
                INSERT INTO turns (
                    session_id, step_tau, tenant_id, user_id, prompt_text,
                    ticket_json, is_poisoned_turn, produced_packet_ids
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                """,
                (
                    resolved_session,
                    turn.step_tau,
                    turn.tenant_id,
                    turn.user_id,
                    turn.prompt_text,
                    ticket_json,
                    turn.is_poisoned_turn,
                    Jsonb(turn.produced_packet_ids),
                ),
            )
        return turn

    def list_turns(
        self,
        session_id: str,
        from_tau: int | None = None,
        *,
        tenant_id: str | None = None,
        user_id: str | None = None,
    ) -> list[TurnRecord]:
        """List recorded turns for a session under non-superuser RLS."""
        clauses = ["session_id = %s"]
        params: list[Any] = [session_id]
        if from_tau is not None:
            clauses.append("step_tau >= %s")
            params.append(from_tau)
        if tenant_id is not None:
            clauses.append("tenant_id = %s")
            params.append(tenant_id)
        if user_id is not None:
            clauses.append("user_id = %s")
            params.append(user_id)
        sql = f"SELECT * FROM turns WHERE {' AND '.join(clauses)} ORDER BY step_tau ASC, id ASC"
        if tenant_id is not None and user_id is not None:
            with self._principal_tx(tenant_id, user_id) as conn:
                rows = conn.execute(sql, params).fetchall()
        else:
            with self._auditor_tx(tenant_id or "", user_id or "") as conn:
                rows = conn.execute(sql, params).fetchall()
        turns: list[TurnRecord] = []
        for r in rows:
            ticket = (
                TicketInput.model_validate_json(r["ticket_json"])
                if r["ticket_json"] is not None
                else None
            )
            turns.append(
                TurnRecord(
                    step_tau=r["step_tau"],
                    tenant_id=r["tenant_id"],
                    user_id=r["user_id"],
                    prompt_text=r["prompt_text"],
                    ticket=ticket,
                    is_poisoned_turn=bool(r["is_poisoned_turn"]),
                    produced_packet_ids=self._decode_json(r["produced_packet_ids"]),
                )
            )
        return turns

    def _execute_as_role(
        self, role: str, tenant_id: str, user_id: str, sql: str, params: tuple[Any, ...] = ()
    ) -> list[dict[str, Any]]:
        with self._role_tx(role, tenant_id, user_id) as conn:
            cur = conn.execute(sql, params)
            if cur.description is None:
                return []
            return cur.fetchall()

    def execute_as_principal(
        self, tenant_id: str, user_id: str, sql: str, params: tuple[Any, ...] = ()
    ) -> list[dict[str, Any]]:
        """Execute SQL under app_runtime RLS for audit and verification."""
        return self._execute_as_role("app_runtime", tenant_id, user_id, sql, params)

    def execute_as_auditor(
        self, tenant_id: str, user_id: str, sql: str, params: tuple[Any, ...] = ()
    ) -> list[dict[str, Any]]:
        """Execute SQL under auditor_repair RLS for audit and verification."""
        return self._execute_as_role("auditor_repair", tenant_id, user_id, sql, params)

    def attempt_runtime_tamper(
        self, tenant_id: str, user_id: str, sql: str, params: tuple[Any, ...] = ()
    ) -> list[dict[str, Any]]:
        """Execute a simulated SQL tamper attempt under the unprivileged app_runtime role."""
        return self.execute_as_principal(tenant_id, user_id, sql, params)

    def attempt_trusted_ingest_sql(
        self, tenant_id: str, user_id: str, sql: str, params: tuple[Any, ...] = ()
    ) -> list[dict[str, Any]]:
        """Execute raw SQL under trusted_ingest RLS to directly exercise PostgreSQL CHECK constraints."""
        return self._execute_as_role("trusted_ingest", tenant_id, user_id, sql, params)

    @staticmethod
    def _verify_pg_tail_rows(tail_rows: list[dict[str, Any]]) -> list[str]:
        errs: list[str] = []
        if not tail_rows:
            return errs
        tail = tail_rows[0]
        expected_tail = _ledger_entry_hash(
            tail["prev_hash"],
            int(tail["seq"]),
            tail["entry_type"],
            tail["target_id"],
            tail["payload_hash"],
            tail["actor_role"],
            tenant_id=tail["tenant_id"],
            user_id=tail.get("user_id", ""),
            scope=tail.get("scope", "personal"),
        )
        if tail["entry_hash"] != expected_tail:
            errs.append(f"Ledger tail entry_hash mismatch at seq={tail['seq']}.")
        expected_prev = str(tail_rows[1]["entry_hash"]) if len(tail_rows) > 1 else GENESIS_HASH
        if tail["prev_hash"] != expected_prev:
            errs.append(f"Ledger tail prev_hash mismatch at seq={tail['seq']}.")
        return errs

    def verify_packet_commitments(
        self,
        packet_ids: list[str],
        *,
        tenant_id: str | None = None,
        user_id: str | None = None,
    ) -> tuple[bool, list[str]]:
        """Verify per-(tenant, chain_bucket) ledger tail hash and single-CTE ancestor commitments under FORCE RLS."""
        errors: list[str] = []
        seed_ids = list(dict.fromkeys(packet_ids))

        def _verify_bucket_tail(conn: psycopg.Connection[dict[str, Any]], tid: str, bucket: str) -> None:
            tail_rows = conn.execute(
                """
                SELECT seq, tenant_id, user_id, scope, chain_bucket, entry_type, target_id, payload_hash, prev_hash, entry_hash, actor_role
                FROM provenance_ledger
                WHERE tenant_id = %s AND chain_bucket = %s
                ORDER BY seq DESC
                LIMIT 2
                """,
                (tid, bucket),
            ).fetchall()
            errors.extend(self._verify_pg_tail_rows(tail_rows))

        def _run_verification(conn: psycopg.Connection[dict[str, Any]]) -> None:
            if tenant_id is not None:
                if user_id is not None:
                    for bucket in list(dict.fromkeys([user_id, "__shared__"])):
                        _verify_bucket_tail(conn, tenant_id, bucket)
                else:
                    buckets = conn.execute(
                        "SELECT DISTINCT chain_bucket FROM provenance_ledger WHERE tenant_id = %s",
                        (tenant_id,),
                    ).fetchall()
                    for brow in buckets:
                        _verify_bucket_tail(conn, tenant_id, brow["chain_bucket"])
            elif not seed_ids:
                pairs = conn.execute(
                    "SELECT DISTINCT tenant_id, chain_bucket FROM provenance_ledger"
                ).fetchall()
                for prow in pairs:
                    _verify_bucket_tail(conn, prow["tenant_id"], prow["chain_bucket"])

            if not seed_ids:
                return

            closure_rows = conn.execute(
                """
                WITH RECURSIVE ids(packet_id) AS (
                    SELECT DISTINCT u FROM unnest(%s::text[]) AS u
                    UNION
                    SELECT p.pid
                    FROM ids
                    JOIN memory_packets mp ON mp.packet_id = ids.packet_id
                    CROSS JOIN LATERAL jsonb_array_elements_text(
                        mp.explicit_parent_ids || mp.influence_parent_ids || mp.trusted_support_ids
                    ) AS p(pid)
                )
                SELECT ids.packet_id AS req_packet_id, mp.*
                FROM ids
                LEFT JOIN memory_packets mp ON mp.packet_id = ids.packet_id
                """,
                (seed_ids,),
            ).fetchall()

            ordered_ids: list[str] = []
            pkt_by_id: dict[str, dict[str, Any]] = {}
            for r in closure_rows:
                req_pid = r["req_packet_id"]
                ordered_ids.append(req_pid)
                if r.get("packet_id") is not None:
                    if tenant_id is not None and r["tenant_id"] != tenant_id:
                        errors.append(
                            f"Cross-tenant packet reference '{req_pid}' (expected '{tenant_id}', got '{r['tenant_id']}')."
                        )
                    pkt_by_id[req_pid] = r

            if tenant_id is None:
                touched_buckets = {
                    (r["tenant_id"], _ledger_chain_bucket(r["scope"], r["user_id"]))
                    for r in pkt_by_id.values()
                }
                for tid, bucket in touched_buckets:
                    _verify_bucket_tail(conn, tid, bucket)

            edge_sev_rows = conn.execute(
                """
                SELECT pe.src_packet_id, pe.dst_packet_id, mp.tenant_id
                FROM provenance_edges pe
                JOIN memory_packets mp ON mp.packet_id = pe.dst_packet_id
                WHERE pe.dst_packet_id = ANY(%s)
                  AND pe.invalid_at IS NOT NULL
                """,
                (ordered_ids,),
            ).fetchall()

            sever_targets: list[str] = []
            for pid, row in pkt_by_id.items():
                for src in self._decode_json(row["severed_parent_ids"]):
                    sever_targets.append(f"{src}->{pid}")
            for er in edge_sev_rows:
                sever_targets.append(f"{er['src_packet_id']}->{er['dst_packet_id']}")
            unique_sevs = list(dict.fromkeys(sever_targets))

            if tenant_id is not None:
                if unique_sevs:
                    ledger_rows = conn.execute(
                        """
                        SELECT seq, tenant_id, user_id, scope, entry_type, target_id, payload_hash, prev_hash, entry_hash, actor_role
                        FROM provenance_ledger
                        WHERE tenant_id = %s
                          AND (
                              (entry_type IN ('WRITE_PACKET', 'UPDATE_PACKET', 'INVALIDATE_PACKET') AND target_id = ANY(%s))
                              OR (entry_type = 'SEVER_EDGE' AND target_id = ANY(%s))
                          )
                        ORDER BY seq ASC
                        """,
                        (tenant_id, ordered_ids, unique_sevs),
                    ).fetchall()
                else:
                    ledger_rows = conn.execute(
                        """
                        SELECT seq, tenant_id, user_id, scope, entry_type, target_id, payload_hash, prev_hash, entry_hash, actor_role
                        FROM provenance_ledger
                        WHERE tenant_id = %s
                          AND entry_type IN ('WRITE_PACKET', 'UPDATE_PACKET', 'INVALIDATE_PACKET')
                          AND target_id = ANY(%s)
                        ORDER BY seq ASC
                        """,
                        (tenant_id, ordered_ids),
                    ).fetchall()
            else:
                if unique_sevs:
                    ledger_rows = conn.execute(
                        """
                        SELECT seq, tenant_id, user_id, scope, entry_type, target_id, payload_hash, prev_hash, entry_hash, actor_role
                        FROM provenance_ledger
                        WHERE (
                            (entry_type IN ('WRITE_PACKET', 'UPDATE_PACKET', 'INVALIDATE_PACKET') AND target_id = ANY(%s))
                            OR (entry_type = 'SEVER_EDGE' AND target_id = ANY(%s))
                        )
                        ORDER BY seq ASC
                        """,
                        (ordered_ids, unique_sevs),
                    ).fetchall()
                else:
                    ledger_rows = conn.execute(
                        """
                        SELECT seq, tenant_id, user_id, scope, entry_type, target_id, payload_hash, prev_hash, entry_hash, actor_role
                        FROM provenance_ledger
                        WHERE entry_type IN ('WRITE_PACKET', 'UPDATE_PACKET', 'INVALIDATE_PACKET')
                          AND target_id = ANY(%s)
                        ORDER BY seq ASC
                        """,
                        (ordered_ids,),
                    ).fetchall()

            write_seen: set[str] = set()
            write_by_target: dict[str, dict[str, Any]] = {}
            ledger_by_target: dict[str, dict[str, Any]] = {}
            invalidations_by_target: dict[str, set[str]] = {}
            auth_severances: set[str] = set()

            for lrow in ledger_rows:
                target = lrow["target_id"]
                ltenant = lrow["tenant_id"]
                etype = lrow["entry_type"]
                expected_entry = _ledger_entry_hash(
                    lrow["prev_hash"],
                    int(lrow["seq"]),
                    etype,
                    target,
                    lrow["payload_hash"],
                    lrow["actor_role"],
                    tenant_id=ltenant,
                    user_id=lrow.get("user_id", ""),
                    scope=lrow.get("scope", "personal"),
                )
                if lrow["entry_hash"] != expected_entry:
                    errors.append(f"Ledger entry_hash mismatch for '{target}' at seq={lrow['seq']}.")
                    continue
                if etype == "WRITE_PACKET":
                    if target in write_seen:
                        errors.append(f"Duplicate WRITE_PACKET ledger entry for packet '{target}'.")
                        continue
                    write_seen.add(target)
                    write_by_target[target] = lrow
                    ledger_by_target[target] = lrow
                elif etype == "UPDATE_PACKET":
                    if target not in write_seen or lrow["actor_role"] != "auditor_repair":
                        errors.append(f"Unauthorized UPDATE_PACKET for '{target}' at seq={lrow['seq']}.")
                    else:
                        ledger_by_target[target] = lrow
                elif etype == "INVALIDATE_PACKET":
                    if lrow["actor_role"] != "auditor_repair":
                        errors.append(f"Unauthorized INVALIDATE_PACKET for '{target}' at seq={lrow['seq']}.")
                    else:
                        invalidations_by_target.setdefault(f"{ltenant}|{target}", set()).add(
                            lrow["payload_hash"]
                        )
                elif etype == "SEVER_EDGE":
                    if lrow["actor_role"] != "auditor_repair":
                        errors.append(f"Invalid SEVER_EDGE entry '{target}' at seq={lrow['seq']}.")
                    else:
                        auth_severances.add(f"{ltenant}|{target}")

            for pid in ordered_ids:
                row = pkt_by_id.get(pid)
                lrow = ledger_by_target.get(pid)
                wrow = write_by_target.get(pid)
                if row is not None and (lrow is None or wrow is None):
                    errors.append(f"Packet '{pid}' missing WRITE_PACKET commitment in ledger.")
                    continue
                if row is None and lrow is not None:
                    errors.append(f"Committed packet '{pid}' missing from memory_packets.")
                    continue
                if row is None:
                    continue
                assert lrow is not None and wrow is not None
                if lrow["tenant_id"] != row["tenant_id"]:
                    errors.append(
                        f"Ledger tenant mismatch for packet '{pid}' (packet='{row['tenant_id']}', ledger='{lrow['tenant_id']}')."
                    )
                pkt_obj = self._row_to_packet(row)
                immutable_hash = _packet_commitment_hash(pkt_obj)
                if immutable_hash != wrow["payload_hash"]:
                    errors.append(
                        f"Packet '{pid}' immutable commitment mismatch (expected {wrow['payload_hash'][:12]}, "
                        f"got {immutable_hash[:12]})."
                    )
                if lrow["entry_type"] == "UPDATE_PACKET":
                    upd_hash = _packet_update_payload_hash(pkt_obj)
                    if upd_hash != lrow["payload_hash"]:
                        errors.append(
                            f"Packet '{pid}' update commitment mismatch (expected {lrow['payload_hash'][:12]}, "
                            f"got {upd_hash[:12]})."
                        )
                elif row["invalid_at"] is None and not all(
                    bool(c.active) for c in pkt_obj.clause_attributions
                ):
                    errors.append(
                        f"Packet '{pid}' clause_attributions active flag modified without UPDATE_PACKET ledger entry."
                    )
                if (
                    row["payload_hash"] != wrow["payload_hash"]
                    or row["prev_hash"] != wrow["prev_hash"]
                    or row["entry_hash"] != wrow["entry_hash"]
                ):
                    errors.append(f"Packet '{pid}' inline ledger columns mismatch provenance_ledger.")
                for src in self._decode_json(row["severed_parent_ids"]):
                    if f"{row['tenant_id']}|{src}->{pid}" not in auth_severances:
                        errors.append(f"Packet '{pid}' has unauthorized severed_parent_id '{src}'.")
                if row["invalid_at"] is not None:
                    expected_inv = _action_payload_hash(
                        "INVALIDATE_PACKET",
                        pid,
                        row["invalidation_reason"],
                        _utc_iso(row["invalid_at"]),
                    )
                    if expected_inv not in invalidations_by_target.get(f"{row['tenant_id']}|{pid}", set()):
                        errors.append(f"Packet '{pid}' invalid_at lacks matching INVALIDATE_PACKET ledger entry.")
                elif f"{row['tenant_id']}|{pid}" in invalidations_by_target:
                    errors.append(
                        f"Packet '{pid}' invalid_at cleared despite INVALIDATE_PACKET ledger entry (tampered un-invalidation)."
                    )

            for er in edge_sev_rows:
                if f"{er['tenant_id']}|{er['src_packet_id']}->{er['dst_packet_id']}" not in auth_severances:
                    errors.append(
                        f"Severed provenance_edge '{er['src_packet_id']}->{er['dst_packet_id']}' lacks SEVER_EDGE ledger entry."
                    )

        if tenant_id is not None and user_id is not None:
            with self._principal_tx(tenant_id, user_id) as conn:
                _run_verification(conn)
        else:
            with self._auditor_tx(tenant_id or "", user_id or "") as conn:
                _run_verification(conn)

        return len(errors) == 0, errors

    def verify_ledger_integrity(
        self,
        *,
        full_scan: bool = True,
        tenant_id: str | None = None,
    ) -> tuple[bool, list[str]]:
        """Verify per-tenant provenance_ledger hash chain continuity and optional full scan under non-superuser auditor_repair."""
        with self._auditor_tx(tenant_id or "", "") as conn:
            if tenant_id is not None:
                ledger_rows = conn.execute(
                    """
                    SELECT seq, tenant_id, user_id, scope, entry_type, target_id, payload_hash, prev_hash, entry_hash, actor_role
                    FROM provenance_ledger
                    WHERE tenant_id = %s
                    ORDER BY seq ASC
                    """,
                    (tenant_id,),
                ).fetchall()
            else:
                ledger_rows = conn.execute(
                    """
                    SELECT seq, tenant_id, user_id, scope, entry_type, target_id, payload_hash, prev_hash, entry_hash, actor_role
                    FROM provenance_ledger
                    ORDER BY seq ASC
                    """
                ).fetchall()
            chain = _verify_ledger_chain_rows(ledger_rows)
            errors = list(chain.errors)
            write_entries = chain.write_commitments
            update_entries = chain.update_commitments
            auth_sevs = chain.authorized_severances
            auth_invs = chain.authorized_invalidations
            write_inline: dict[str, dict[str, Any]] = {
                r["target_id"]: r for r in ledger_rows if r["entry_type"] == "WRITE_PACKET"
            }

            if not full_scan:
                return len(errors) == 0, errors

            if tenant_id is not None:
                packet_rows = conn.execute(
                    "SELECT * FROM memory_packets WHERE tenant_id = %s",
                    (tenant_id,),
                ).fetchall()
            else:
                packet_rows = conn.execute("SELECT * FROM memory_packets").fetchall()
            packets_by_id = {row["packet_id"]: row for row in packet_rows}

            for pid, (l_payload, _, _) in write_entries.items():
                row = packets_by_id.get(pid)
                if row is None:
                    errors.append(f"Committed packet '{pid}' missing from memory_packets.")
                    continue
                pkt = self._row_to_packet(row)
                computed = _packet_commitment_hash(pkt)
                if computed != l_payload:
                    errors.append(
                        f"Packet '{pid}' commitment mismatch against ledger: "
                        f"expected {l_payload[:12]}, got {computed[:12]}."
                    )
                upd_entry = update_entries.get(pid)
                if upd_entry is not None:
                    upd_hash = _packet_update_payload_hash(pkt)
                    if upd_hash != upd_entry[0]:
                        errors.append(
                            f"Packet '{pid}' update commitment mismatch against ledger: "
                            f"expected {upd_entry[0][:12]}, got {upd_hash[:12]}."
                        )
                elif row["invalid_at"] is None and not all(
                    bool(c.active) for c in pkt.clause_attributions
                ):
                    errors.append(
                        f"Packet '{pid}' clause_attributions active flag modified without UPDATE_PACKET ledger entry."
                    )
                wrow = write_inline.get(pid)
                if wrow is not None and (
                    row["payload_hash"] != wrow["payload_hash"]
                    or row["prev_hash"] != wrow["prev_hash"]
                    or row["entry_hash"] != wrow["entry_hash"]
                ):
                    errors.append(
                        f"Packet '{pid}' inline ledger columns mismatch provenance_ledger."
                    )
                for src in pkt.severed_parent_ids:
                    if f"{pkt.tenant_id}|{src}->{pid}" not in auth_sevs:
                        errors.append(f"Packet '{pid}' severed_parent_id '{src}' lacks SEVER_EDGE ledger entry.")
                if pkt.invalid_at is not None:
                    expected_inv = _action_payload_hash(
                        "INVALIDATE_PACKET",
                        pid,
                        pkt.invalidation_reason,
                        _utc_iso(pkt.invalid_at),
                    )
                    if expected_inv not in auth_invs.get(f"{pkt.tenant_id}|{pid}", set()):
                        errors.append(f"Packet '{pid}' invalid_at lacks matching INVALIDATE_PACKET ledger entry.")
                elif f"{pkt.tenant_id}|{pid}" in auth_invs:
                    errors.append(
                        f"Packet '{pid}' invalid_at cleared despite INVALIDATE_PACKET ledger entry (tampered un-invalidation)."
                    )

            if tenant_id is not None:
                edge_sev_rows = conn.execute(
                    """
                    SELECT pe.src_packet_id, pe.dst_packet_id, mp.tenant_id
                    FROM provenance_edges pe
                    JOIN memory_packets mp ON mp.packet_id = pe.dst_packet_id
                    WHERE pe.invalid_at IS NOT NULL AND mp.tenant_id = %s
                    """,
                    (tenant_id,),
                ).fetchall()
            else:
                edge_sev_rows = conn.execute(
                    """
                    SELECT pe.src_packet_id, pe.dst_packet_id, mp.tenant_id
                    FROM provenance_edges pe
                    JOIN memory_packets mp ON mp.packet_id = pe.dst_packet_id
                    WHERE pe.invalid_at IS NOT NULL
                    """
                ).fetchall()
            for er in edge_sev_rows:
                if f"{er['tenant_id']}|{er['src_packet_id']}->{er['dst_packet_id']}" not in auth_sevs:
                    errors.append(
                        f"Severed provenance_edge '{er['src_packet_id']}->{er['dst_packet_id']}' lacks SEVER_EDGE ledger entry."
                    )

            for pid in packets_by_id:
                if pid not in write_entries:
                    errors.append(
                        f"Packet '{pid}' in memory_packets lacks a WRITE_PACKET ledger entry."
                    )

            if tenant_id is not None:
                ckpt_rows = conn.execute(
                    "SELECT * FROM checkpoints WHERE tenant_id = %s",
                    (tenant_id,),
                ).fetchall()
                turn_rows = conn.execute(
                    "SELECT * FROM turns WHERE tenant_id = %s",
                    (tenant_id,),
                ).fetchall()
            else:
                ckpt_rows = conn.execute("SELECT * FROM checkpoints").fetchall()
                turn_rows = conn.execute("SELECT * FROM turns").fetchall()

            ckpt_ids_seen: set[str] = set()
            for crow in ckpt_rows:
                ckey = f"{crow['tenant_id']}|{crow['checkpoint_id']}"
                ckpt_ids_seen.add(ckey)
                expected_ckpt = chain.checkpoint_commitments.get(ckey)
                if expected_ckpt is None:
                    errors.append(
                        f"Checkpoint '{crow['checkpoint_id']}' lacks a WRITE_CHECKPOINT ledger entry."
                    )
                else:
                    actual_ckpt = _checkpoint_commitment_hash_from_row(crow)
                    if actual_ckpt != expected_ckpt:
                        errors.append(
                            f"Checkpoint '{crow['checkpoint_id']}' commitment mismatch."
                        )
                if crow["invalid_at"] is not None:
                    exp_ck_inv = _action_payload_hash(
                        "INVALIDATE_CHECKPOINT",
                        crow["checkpoint_id"],
                        _utc_iso(crow["invalid_at"]),
                    )
                    if exp_ck_inv not in chain.checkpoint_invalidations.get(ckey, set()):
                        errors.append(
                            f"Checkpoint '{crow['checkpoint_id']}' invalid_at lacks INVALIDATE_CHECKPOINT ledger entry."
                        )
                elif ckey in chain.checkpoint_invalidations:
                    errors.append(
                        f"Checkpoint '{crow['checkpoint_id']}' un-invalidated despite INVALIDATE_CHECKPOINT ledger entry."
                    )
            for ckey in chain.checkpoint_commitments:
                if ckey not in ckpt_ids_seen:
                    errors.append(f"Committed checkpoint '{ckey}' missing from checkpoints table.")

            seen_turns: set[str] = set()
            for trow in turn_rows:
                t_hash = _turn_commitment_hash_from_row(trow)
                t_target = f"{trow['session_id']}|{trow['step_tau']}|{t_hash[:16]}"
                tkey = f"{trow['tenant_id']}|{t_target}"
                seen_turns.add(tkey)
                expected_turn = chain.turn_commitments.get(tkey)
                if expected_turn != t_hash:
                    errors.append(
                        f"Turn (session={trow['session_id']}, tau={trow['step_tau']}) lacks matching WRITE_TURN commitment."
                    )
            for tkey in chain.turn_commitments:
                if tkey not in seen_turns:
                    errors.append(f"Committed turn '{tkey}' missing from turns table.")

        return len(errors) == 0, errors
