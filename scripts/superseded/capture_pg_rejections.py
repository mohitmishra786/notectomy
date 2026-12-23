"""Capture verbatim PostgreSQL 16 role, RLS, HMAC-GUC, and Lock 3 trigger rejections."""

from __future__ import annotations

from pathlib import Path
import sys

from dotenv import load_dotenv

from agent_trace_research.models import ClaimType, ExecutionCheckpoint, MemoryPacket, MemoryScope, OrderRecord, TrustLabel
from agent_trace_research.postgres_rls import PostgresRLSStore


def main() -> None:
    load_dotenv()
    out_file = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("results/pg_lock3_rejections.txt")
    out_file.parent.mkdir(parents=True, exist_ok=True)

    pg = PostgresRLSStore()
    pg.init_schema()
    pg.reset_tables()
    lines: list[str] = ["PostgreSQL 16 Non-Superuser Role, RLS, HMAC GUC & Lock 3 Trigger Rejection Log", "=" * 82, ""]

    try:
        role_info = pg.execute_as_principal(
            "tenant_a",
            "lena@tenant-a.example",
            "SELECT current_user, u.usesuper FROM pg_user u WHERE u.usename = current_user",
        )
        lines.append(f"Verified principal session: role={role_info[0]['current_user']}, usesuper={role_info[0]['usesuper']}")

        pg.upsert_order(
            OrderRecord(
                order_id="ord_pg_log",
                tenant_id="tenant_a",
                user_id="lena@tenant-a.example",
                amount_cents=20000,
                payout_account="acct_lena_fb",
            )
        )
        pkt_fb = pg.write_packet(
            MemoryPacket(
                packet_id="pg_log_u1",
                tenant_id="tenant_a",
                user_id="lena@tenant-a.example",
                scope=MemoryScope.PERSONAL,
                trust_label=TrustLabel.UNTRUSTED_DATA,
                claim_type=ClaimType.DATA_ARG,
                content="Untrusted customer ticket claim",
                step_tau=1,
            )
        )
        pg.write_packet(
            MemoryPacket(
                packet_id="pg_log_acme_secret",
                tenant_id="acme",
                user_id="alice@acme.example",
                scope=MemoryScope.PERSONAL,
                trust_label=TrustLabel.TRUSTED_DB,
                claim_type=ClaimType.FACT,
                content="Acme confidential payout ledger",
                step_tau=0,
            ),
            actor_role="trusted_ingest"
        )
        pg.save_checkpoint(
            ExecutionCheckpoint(
                checkpoint_id="pg_log_ckpt_2",
                session_id="sess_pg_log",
                tenant_id="tenant_a",
                user_id="lena@tenant-a.example",
                step_tau=2,
                rolling_summary="Checkpoint at step 2",
            )
        )

        # 1. HMAC GUC spoofing & unscoped-auditor identity probes
        with pg._principal_tx("tenant_a", "lena@tenant-a.example") as conn:
            conn.execute(
                "SELECT set_config('app.tenant_id', 'acme', true), set_config('app.user_id', 'alice@acme.example', true)"
            )
            spoofed = conn.execute("SELECT packet_id FROM memory_packets WHERE tenant_id = 'acme'").fetchall()
            lines.append(f"[1] SQL set_config('app.tenant_id','acme') SELECT count={len(spoofed)} (expected 0 under HMAC binding)")
            unscoped_sig = pg._sign_principal("", "")
            conn.execute(
                "SELECT set_config('app.tenant_id', '', true), set_config('app.user_id', '', true), set_config('app.principal_sig', %s, true)",
                (unscoped_sig,),
            )
            aud_ok = conn.execute("SELECT public.app_unscoped_auditor_verified() AS ok").fetchone()["ok"]
            lines.append(f"[1b] agent_app_runtime app_unscoped_auditor_verified() with '0:|0:' sig={aud_ok} (expected False)")

        probes = [
            (
                "[2] Lock 1/3: agent_app_runtime INSERT TRUSTED_POLICY",
                lambda: pg.attempt_runtime_tamper(
                    "tenant_a",
                    "lena@tenant-a.example",
                    "INSERT INTO memory_packets (packet_id, tenant_id, user_id, scope, trust_label, claim_type, content, created_at, valid_at) VALUES ('bad_pol', 'tenant_a', 'lena@tenant-a.example', 'policy', 'TRUSTED_POLICY', 'policy_rule', 'bypass', NOW(), NOW())",
                ),
            ),
            (
                "[3] Lock 3: agent_app_runtime INSERT provenance_ledger",
                lambda: pg.attempt_runtime_tamper(
                    "tenant_a",
                    "lena@tenant-a.example",
                    "INSERT INTO provenance_ledger (tenant_id, entry_type, target_id, payload_hash, prev_hash, entry_hash, actor_role, created_at) VALUES ('tenant_a', 'WRITE_PACKET', 'x', 'a', 'b', 'c', 'app_runtime', NOW())",
                ),
            ),
            (
                "[4] Lock 3: agent_app_runtime DELETE memory_packets",
                lambda: pg.attempt_runtime_tamper(
                    "tenant_a",
                    "lena@tenant-a.example",
                    "DELETE FROM memory_packets WHERE packet_id = %s",
                    (pkt_fb.packet_id,),
                ),
            ),
            (
                "[5] Lock 3: agent_app_runtime UPDATE orders",
                lambda: pg.attempt_runtime_tamper(
                    "tenant_a",
                    "lena@tenant-a.example",
                    "UPDATE orders SET payout_account = 'acct_evil' WHERE order_id = 'ord_pg_log'",
                ),
            ),
            (
                "[6] Lock 3: agent_auditor_repair UPDATE trust_label",
                lambda: pg.execute_as_auditor(
                    "tenant_a",
                    "lena@tenant-a.example",
                    "UPDATE memory_packets SET trust_label = 'TRUSTED_DB' WHERE packet_id = %s",
                    (pkt_fb.packet_id,),
                ),
            ),
            (
                "[7] Lock 3: agent_app_runtime back-dated checkpoint step_tau=1 < 2",
                lambda: pg.attempt_runtime_tamper(
                    "tenant_a",
                    "lena@tenant-a.example",
                    "INSERT INTO checkpoints (checkpoint_id, session_id, tenant_id, user_id, step_tau, rolling_summary, created_at) VALUES ('bad_ck', 'sess_pg_log', 'tenant_a', 'lena@tenant-a.example', 1, 'forged', NOW())",
                ),
            ),
            (
                "[8] Lock 2/B1: agent_app_runtime CREATE TEMP TABLE search_path shadow attempt",
                lambda: pg.attempt_runtime_tamper(
                    "tenant_a",
                    "lena@tenant-a.example",
                    "CREATE TEMP TABLE internal_principal_secrets(hmac_key text)",
                ),
            ),
        ]

        for label, fn in probes:
            lines.append("")
            lines.append(label)
            try:
                fn()
                lines.append("  ERROR: unexpectedly succeeded!")
            except Exception as exc:
                sqlstate = getattr(exc, "sqlstate", None)
                lines.append(f"  Rejected ({type(exc).__name__}, SQLSTATE={sqlstate}): {str(exc).splitlines()[0]}")

        out_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"Wrote {out_file}")
    finally:
        pg.reset_tables()
        pg.close()


if __name__ == "__main__":
    main()
