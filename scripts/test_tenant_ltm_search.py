#!/usr/bin/env python3
"""
test_tenant_ltm_search.py
────────────────────────────────
Test script for the tenant LTM search endpoint.

Demonstrates a real-world scenario where:
1. A tenant is created/configured
2. Some memories are populated via chat
3. The LTM search endpoint is queried

Usage:
    python test_tenant_ltm_search.py
    python test_tenant_ltm_search.py --tenant-id my-client
    python test_tenant_ltm_search.py --base-url http://localhost:8010
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import requests


BASE_URL = "http://localhost:8010"
DEFAULT_TENANT_ID = "test-client"


def setup_test_tenant(tenant_id: str) -> bool:
    """
    Create a test tenant directory with config and system prompt.
    Returns True if tenant was created or already exists.
    """
    tenant_dir = Path("tenants") / tenant_id

    if tenant_dir.exists():
        print(f"[INFO] Tenant '{tenant_id}' already exists at {tenant_dir}")
        return True

    # Create tenant directory
    tenant_dir.mkdir(parents=True, exist_ok=True)

    # Write tenant.yaml
    tenant_yaml = f"""name: "{tenant_id}"
system_prompt_path: "system-prompt.md"
persist_dir: null
"""
    (tenant_dir / "tenant.yaml").write_text(tenant_yaml)

    # Write system prompt
    system_prompt = f"""You are the assistant for {tenant_id}.
You help users manage their information and remember important details.
Always be helpful, concise, and accurate.
When the user asks you to remember something, acknowledge it clearly.
"""
    (tenant_dir / "system-prompt.md").write_text(system_prompt)

    print(f"[INFO] Created test tenant '{tenant_id}' at {tenant_dir}")
    return True


def check_server_health(base_url: str) -> bool:
    """Check if the API server is running."""
    try:
        resp = requests.get(f"{base_url}/health", timeout=5)
        return resp.status_code == 200
    except requests.exceptions.RequestException:
        return False


def populate_ltm_via_chat(base_url: str, tenant_id: str, memories: list[str]) -> None:
    """
    Populate LTM by sending chat messages that will be stored.
    Uses explicit 'remember' commands to force persistence.
    """
    print(f"\n[INFO] Populating LTM for tenant '{tenant_id}'...")

    for i, memory_text in enumerate(memories):
        message = f"Remember this: {memory_text}"

        resp = requests.post(
            f"{base_url}/api/v1/tenant/chat",
            headers={
                "Content-Type": "application/json",
                "X-Agemem-Tenant-ID": tenant_id,
            },
            json={"message": message},
            timeout=60,
        )

        if resp.status_code != 200:
            print(f"[WARN] Failed to send message {i+1}: {resp.status_code} - {resp.text}")
            continue

        data = resp.json()
        print(f"  [{i+1}] Stored: '{memory_text[:50]}...' -> Response: '{data['response'][:50]}...'")
        time.sleep(0.5)  # Small delay to avoid overwhelming


def search_ltm(base_url: str, tenant_id: str, query: str, top_k: int = 5) -> dict:
    """
    Search the tenant's LTM using the new endpoint.
    Returns the full response JSON.
    """
    print(f"\n[INFO] Searching LTM for tenant '{tenant_id}' with query: '{query}'")

    resp = requests.post(
        f"{base_url}/api/v1/tenant/chat/memory/search",
        headers={
            "Content-Type": "application/json",
            "X-Agemem-Tenant-ID": tenant_id,
        },
        json={
            "query": query,
            "top_k": top_k,
            "expand_query": False,
        },
        timeout=30,
    )

    if resp.status_code != 200:
        print(f"[ERROR] Search failed: {resp.status_code} - {resp.text}")
        return {"error": resp.text, "status_code": resp.status_code}

    data = resp.json()
    print(f"  Found {data['total']} results (search_type: {data['search_type']})")

    for i, result in enumerate(data["results"]):
        print(f"\n  Result {i+1}:")
        print(f"    ID: {result['entry_id']}")
        print(f"    Score: {result['learning_score']:.3f}")
        print(f"    Content: {result['content'][:100]}...")
        print(f"    Turn: {result['source_turn']}")

    return data


def list_all_ltm(base_url: str, tenant_id: str) -> dict:
    """
    List all LTM entries for the tenant.
    """
    print(f"\n[INFO] Listing all LTM for tenant '{tenant_id}'")

    resp = requests.get(
        f"{base_url}/api/v1/tenant/chat/memory",
        headers={
            "X-Agemem-Tenant-ID": tenant_id,
        },
        timeout=30,
    )

    if resp.status_code != 200:
        print(f"[ERROR] List failed: {resp.status_code} - {resp.text}")
        return {"error": resp.text, "status_code": resp.status_code}

    data = resp.json()
    print(f"  Total entries: {data['total']}")

    return data


def check_status(base_url: str, tenant_id: str) -> dict:
    """Check tenant session status."""
    resp = requests.get(
        f"{base_url}/api/v1/tenant/chat/status",
        headers={"X-Agemem-Tenant-ID": tenant_id},
        timeout=10,
    )

    if resp.status_code != 200:
        return {"error": resp.text}

    return resp.json()


def cleanup_tenant(tenant_id: str) -> None:
    """
    Optionally wipe tenant data after testing.
    """
    tenant_dir = Path("tenants") / tenant_id
    persist_dir = Path("agent_memory/tenants") / tenant_id

    print(f"\n[INFO] Cleanup:")

    # Wipe LTM via API
    resp = requests.post(
        f"{BASE_URL}/api/v1/tenant/chat/forget",
        headers={"X-Agemem-Tenant-ID": tenant_id},
        timeout=10,
    )
    print(f"  LTM wiped: {resp.json()}")

    # Optionally remove tenant directory
    if tenant_dir.exists() and tenant_id.startswith("test-"):
        # Only clean up test tenants
        import shutil
        shutil.rmtree(tenant_dir)
        print(f"  Removed tenant directory: {tenant_dir}")


def main():
    parser = argparse.ArgumentParser(description="Test tenant LTM search endpoint")
    parser.add_argument(
        "--base-url",
        default=BASE_URL,
        help=f"API base URL (default: {BASE_URL})",
    )
    parser.add_argument(
        "--tenant-id",
        default=DEFAULT_TENANT_ID,
        help=f"Tenant ID to test (default: {DEFAULT_TENANT_ID})",
    )
    parser.add_argument(
        "--setup",
        action="store_true",
        help="Only create tenant directory, don't run tests",
    )
    parser.add_argument(
        "--cleanup",
        action="store_true",
        help="Clean up tenant data after testing",
    )
    parser.add_argument(
        "--populate-only",
        action="store_true",
        help="Only populate LTM, don't search",
    )
    parser.add_argument(
        "--query",
        default=None,
        help="Custom search query (if provided, skip population)",
    )

    args = parser.parse_args()

    # Step 1: Check server health
    print("=" * 60)
    print("Tenant LTM Search Test")
    print("=" * 60)

    if not args.setup:
        print(f"\n[CHECK] Server health at {args.base_url}...")
        if not check_server_health(args.base_url):
            print("[ERROR] Server is not running. Start it with: ./start_server.sh")
            sys.exit(1)
        print("[OK] Server is healthy")

    # Step 2: Setup test tenant
    setup_test_tenant(args.tenant_id)

    if args.setup:
        print("\n[DONE] Tenant directory created. Run without --setup to test.")
        return

    # Step 3: Check tenant status
    status = check_status(args.base_url, args.tenant_id)
    print(f"\n[STATUS] Tenant session: active={status.get('active', False)}")
    if status.get("active"):
        print(f"  STM tokens: {status.get('stm_tokens', 0)}")
        print(f"  LTM entries: {status.get('ltm_entries', 0)}")

    # Step 4: Populate LTM or search
    test_memories = [
        "The refund policy allows returns within 30 days for unused items.",
        "Customer John Smith prefers email communication over phone calls.",
        "Our main office is located at 123 Business Street, Suite 400.",
        "The quarterly report deadline is March 15th each year.",
        "Support hours are Monday-Friday 9am-5pm EST.",
        "Premium customers get priority support with 2-hour response time.",
        "The product catalog contains 250 items across 12 categories.",
        "Annual subscription cost is $999 for enterprise tier.",
    ]

    if args.query:
        # Direct search mode (skip population)
        search_ltm(args.base_url, args.tenant_id, args.query)
    elif args.populate_only:
        # Only populate mode
        populate_ltm_via_chat(args.base_url, args.tenant_id, test_memories)
    else:
        # Full test: populate then search
        populate_ltm_via_chat(args.base_url, args.tenant_id, test_memories)

        # Give LTM a moment to settle
        time.sleep(1)

        # Run multiple searches
        print("\n" + "=" * 60)
        print("Search Tests")
        print("=" * 60)

        search_queries = [
            "refund policy",
            "customer preferences",
            "office location",
            "support hours",
            "pricing",
        ]

        for query in search_queries:
            search_ltm(args.base_url, args.tenant_id, query, top_k=3)
            time.sleep(0.3)

        # List all entries
        list_all_ltm(args.base_url, args.tenant_id)

    # Cleanup if requested
    if args.cleanup:
        cleanup_tenant(args.tenant_id)

    print("\n" + "=" * 60)
    print("[DONE] Test completed successfully")
    print("=" * 60)


if __name__ == "__main__":
    main()