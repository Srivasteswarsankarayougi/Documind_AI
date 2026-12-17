"""Multi-document comparison and isolation tests."""

from unittest.mock import patch

from fastapi.testclient import TestClient

from tests.conftest import (
    deterministic_embed_texts,
    make_pdf_bytes,
    register_and_login,
)


def test_multi_document_comparison_and_export(client: TestClient) -> None:
    headers = register_and_login(client, "compuser", "comp@example.com")
    other_user = register_and_login(client, "othercomp", "othercomp@example.com")

    pdf_v1 = make_pdf_bytes(
        [
            "Remote work is permitted two days per week with manager approval.\n"
            "Travel expenses must be submitted within 14 days.\n"
            "Legacy VPN client is mandatory for all engineers."
        ]
    )
    pdf_v2 = make_pdf_bytes(
        [
            "Remote work is permitted three days per week with manager approval.\n"
            "Travel expenses must be submitted within 14 days.\n"
            "Zero-trust SSO authentication is required for all staff."
        ]
    )

    with patch(
        "backend.services.document_service.embed_texts",
        side_effect=deterministic_embed_texts,
    ):
        r1 = client.post(
            "/api/documents/upload?sync=true",
            headers=headers,
            files={"files": ("policy_2025.pdf", pdf_v1, "application/pdf")},
        )
        r2 = client.post(
            "/api/documents/upload?sync=true",
            headers=headers,
            files={"files": ("policy_2026.pdf", pdf_v2, "application/pdf")},
        )
    doc1_id = r1.json()[0]["id"]
    doc2_id = r2.json()[0]["id"]

    with patch(
        "backend.services.comparison_service.generate_json",
        return_value={
            "executive_summary": "Policy 2026 increases remote work to 3 days/week and replaces Legacy VPN with Zero-trust SSO.",
            "ai_implications": ["Employees gain 1 extra remote day.", "IT must retire Legacy VPN."],
        },
    ):
        comp_resp = client.post(
            "/api/comparison",
            headers=headers,
            json={
                "document_ids": [doc1_id, doc2_id],
                "comparison_title": "Policy 2025 vs 2026",
                "question": "What are the major changes between these two policies?",
            },
        )

    assert comp_resp.status_code == 201, comp_resp.text
    data = comp_resp.json()
    assert data["comparison_title"] == "Policy 2025 vs 2026"
    assert len(data["modified_clauses"]) >= 1
    assert data["modified_clauses"][0]["page_number"] == 1
    assert "3 days/week" in data["executive_summary"]

    comp_id = data["id"]
    # Other user cannot access comparison
    assert client.get(f"/api/comparison/{comp_id}", headers=other_user).status_code == 403

    # Export comparison DOCX
    exp = client.get(f"/api/comparison/{comp_id}/export?format=docx", headers=headers)
    assert exp.status_code == 200
    assert exp.content[:2] == b"PK"


def test_identical_added_removed_and_unrelated_documents_comparison(client: TestClient) -> None:
    """Verify identical, added/removed-only, and completely unrelated-domain document comparisons."""
    headers = register_and_login(client, "compuser2", "comp2@example.com")

    py_pdf = make_pdf_bytes(
        [
            "PYTHON PROGRAMMING\n"
            "Tuples are ordered and unchangeable collections written with round brackets.\n"
            "Lists support append, extend, insert, and remove methods for sequence manipulation."
        ]
    )
    py_pdf_copy = make_pdf_bytes(
        [
            "PYTHON PROGRAMMING\n"
            "Tuples are ordered and unchangeable collections written with round brackets.\n"
            "Lists support append, extend, insert, and remove methods for sequence manipulation."
        ]
    )
    py_pdf_extended = make_pdf_bytes(
        [
            "PYTHON PROGRAMMING\n"
            "Tuples are ordered and unchangeable collections written with round brackets.\n"
            "Dictionaries store key-value pairs using curly braces and hashable keys."
        ]
    )
    hack_pdf = make_pdf_bytes(
        [
            "ETHICAL HACKING WITH KALI LINUX\n"
            "Nmap network scanning discovers open TCP ports and vulnerable services.\n"
            "Metasploit payloads establish reverse shells during authorized penetration testing."
        ]
    )

    with patch("backend.services.document_service.embed_texts", side_effect=deterministic_embed_texts):
        ids = []
        for fname, content in [
            ("python_a.pdf", py_pdf),
            ("python_b.pdf", py_pdf_copy),
            ("python_ext.pdf", py_pdf_extended),
            ("ethical_hacking.pdf", hack_pdf),
        ]:
            r = client.post(
                "/api/documents/upload?sync=true",
                headers=headers,
                files={"files": (fname, content, "application/pdf")},
            )
            assert r.status_code == 201
            ids.append(r.json()[0]["id"])

    id_py_a, id_py_b, id_py_ext, id_hack = ids

    # 1. Identical documents
    r_same = client.post(
        "/api/comparison",
        headers=headers,
        json={"document_ids": [id_py_a, id_py_b]},
    )
    assert r_same.status_code == 201
    d_same = r_same.json()
    assert d_same["added_clauses"] == []
    assert d_same["removed_clauses"] == []
    assert d_same["modified_clauses"] == []
    assert d_same["unrelated_clauses"] == []
    assert d_same["documents_unrelated"] is False

    # 2. Added / removed sections (no false modified match between Lists and Dictionaries)
    with patch(
        "backend.services.comparison_service.generate_json",
        return_value={"executive_summary": "Lists replaced by Dictionaries.", "ai_implications": []},
    ):
        r_add_rem = client.post(
            "/api/comparison",
            headers=headers,
            json={"document_ids": [id_py_a, id_py_ext]},
        )
    assert r_add_rem.status_code == 201
    d_add_rem = r_add_rem.json()
    assert d_add_rem["modified_clauses"] == []
    assert len(d_add_rem["removed_clauses"]) == 1
    assert len(d_add_rem["added_clauses"]) == 1
    assert d_add_rem["documents_unrelated"] is False

    # 3. Completely unrelated documents (Python Programming vs Ethical Hacking)
    with patch(
        "backend.services.comparison_service.generate_json",
        return_value={
            "executive_summary": "These documents cover different subject domains: Python programming vs Ethical Hacking.",
            "ai_implications": ["No overlapping clauses exist."],
        },
    ):
        r_unrel = client.post(
            "/api/comparison",
            headers=headers,
            json={"document_ids": [id_py_a, id_hack]},
        )
    assert r_unrel.status_code == 201, r_unrel.text
    d_unrel = r_unrel.json()
    assert d_unrel["documents_unrelated"] is True
    assert d_unrel["modified_clauses"] == []
    assert d_unrel["added_clauses"] == []
    assert d_unrel["removed_clauses"] == []
    assert len(d_unrel["unrelated_clauses"]) >= 4
    assert "different subject domains" in d_unrel["executive_summary"].lower()


def test_dpdp_rule_matching_hindi_ocr_and_reversed_direction(client: TestClient) -> None:
    """Verify rule-aware matching, Hindi OCR normalization, and explicit Original->Updated direction."""
    from backend.services.comparison_service import _normalize_ocr_text

    # 5. Hindi OCR text with zero-width & broken Devanagari virama/matra spacing
    noisy_hindi = "[भाग II—खण् ड 3(i)] भारत का रािपत्र : असाधारण 3\nव्यक्ति\u200bगत डेटा खण्\u0020ड नियम\u0020\u093e 2025"
    cleaned_hindi = _normalize_ocr_text(noisy_hindi)
    assert "\u200b" not in cleaned_hindi
    assert "खण् ड 3(i)" not in cleaned_hindi
    assert "व्यक्तिगत" in cleaned_hindi
    assert "खण्ड" in cleaned_hindi

    headers = register_and_login(client, "dpdpuser", "dpdp@example.com")

    draft_pdf = make_pdf_bytes(
        [
            "DRAFT RULES\n"
            "1. Short title and commencement.—(1) These rules may be called the Digital Personal Data Protection Rules, 2025.\n"
            "2. Definitions.—Unless the context otherwise requires, Act means DPDP Act, 2023.\n"
            "22. Legacy Transitional Clause.—Old transitional requirement removed in final rules."
        ]
    )
    final_pdf = make_pdf_bytes(
        [
            "FINAL RULES\n"
            "1. Short title and commencement.—(1) These rules may be called the Digital Personal Data Protection Rules, 2025.\n"
            "2. Definitions.—(1) In these rules, Act means the DPDP Act, 2023 and user account means online account.\n"
            "23. Calling for information.—Central Government may require Data Fiduciary to furnish information."
        ]
    )

    with patch("backend.services.document_service.embed_texts", side_effect=deterministic_embed_texts):
        r_draft = client.post(
            "/api/documents/upload?sync=true",
            headers=headers,
            files={"files": ("dpdp_draft_jan2025.pdf", draft_pdf, "application/pdf")},
        )
        r_final = client.post(
            "/api/documents/upload?sync=true",
            headers=headers,
            files={"files": ("dpdp_final_nov2025.pdf", final_pdf, "application/pdf")},
        )
    draft_id = r_draft.json()[0]["id"]
    final_id = r_final.json()[0]["id"]

    # Forward direction: Draft (Original) -> Final (Updated)
    with patch(
        "backend.services.comparison_service.generate_json",
        return_value={"executive_summary": "Rule 2 modified, Rule 22 removed, Rule 23 added.", "ai_implications": []},
    ):
        fwd = client.post(
            "/api/comparison",
            headers=headers,
            json={"document_ids": [draft_id, final_id]},
        )
    assert fwd.status_code == 201, fwd.text
    dfwd = fwd.json()
    assert dfwd["document_names"] == ["dpdp_draft_jan2025.pdf", "dpdp_final_nov2025.pdf"]
    assert [m["rule_number"] for m in dfwd["modified_clauses"]] == ["Rule 2"]
    assert dfwd["modified_clauses"][0]["confidence"] == "high (exact rule match)"
    assert [a["rule_number"] for a in dfwd["added_clauses"]] == ["Rule 23"]
    assert [r["rule_number"] for r in dfwd["removed_clauses"]] == ["Rule 22"]
    assert dfwd["raw_metadata"]["total_unchanged"] >= 1

    # 6. Reversed selection: Final (Original) -> Draft (Updated) flips Added/Removed cleanly
    with patch(
        "backend.services.comparison_service.generate_json",
        return_value={"executive_summary": "Reversed direction.", "ai_implications": []},
    ):
        rev = client.post(
            "/api/comparison",
            headers=headers,
            json={"document_ids": [final_id, draft_id]},
        )
    assert rev.status_code == 201, rev.text
    drev = rev.json()
    assert drev["document_names"] == ["dpdp_final_nov2025.pdf", "dpdp_draft_jan2025.pdf"]
    assert [a["rule_number"] for a in drev["added_clauses"]] == ["Rule 22"]
    assert [r["rule_number"] for r in drev["removed_clauses"]] == ["Rule 23"]


def test_renumbered_rules_false_rule_numbers_punctuation_and_substantive_changes(
    client: TestClient,
) -> None:
    """Verify renumbered identical rules, same-number different-subject non-matching, punctuation-only unchanged, and substantive diffs."""
    headers = register_and_login(client, "dpdp_acc", "dpdp_acc@example.com")

    orig_pdf = make_pdf_bytes(
        [
            "11. Verifiable consent for child.— A Data Fiduciary shall obtain verifiable parental consent.\n"
            "14. Processing of personal data outside India.— Transfer is subject to Central Government conditions.\n"
            "15. Research, archiving or statistical purposes.— Exemption applies only when standards are met.\n"
            "16. Breach intimation.— Data Fiduciary shall notify the Board within 72 hours.\n"
            "17. Formatting rule.— Data Fiduciary — shall keep records , in order."
        ]
    )
    upd_pdf = make_pdf_bytes(
        [
            "12. Verifiable consent for child.— A Data Fiduciary shall obtain verifiable parental consent.\n"
            "14. Rights of Data Principals.— A Data Principal may request access and erasure.\n"
            "15. Transfer of personal data outside India.— Transfer is subject to Central Government restrictions.\n"
            "16. Breach intimation.— Data Fiduciary shall notify the Board within 48 hours.\n"
            "17. Formatting rule.— Data Fiduciary - shall keep records, in order."
        ]
    )

    with patch("backend.services.document_service.embed_texts", side_effect=deterministic_embed_texts):
        r1 = client.post(
            "/api/documents/upload?sync=true",
            headers=headers,
            files={"files": ("draft_acc.pdf", orig_pdf, "application/pdf")},
        )
        r2 = client.post(
            "/api/documents/upload?sync=true",
            headers=headers,
            files={"files": ("final_acc.pdf", upd_pdf, "application/pdf")},
        )
    id1, id2 = r1.json()[0]["id"], r2.json()[0]["id"]

    with patch(
        "backend.services.comparison_service.generate_json",
        return_value={"executive_summary": "Verified rule changes.", "ai_implications": []},
    ):
        resp = client.post(
            "/api/comparison",
            headers=headers,
            json={"document_ids": [id1, id2]},
        )
    assert resp.status_code == 201, resp.text
    data = resp.json()

    mod_rules = [m["rule_number"] for m in data["modified_clauses"]]
    # 1) Rule 11 -> Rule 12 (renumbered identical) and Rule 17 (punctuation/dash-only) must be UNCHANGED, NOT Modified
    assert all("11" not in (r or "") and "12" not in (r or "") for r in mod_rules)
    assert "Rule 17" not in mod_rules
    assert data["raw_metadata"]["total_unchanged"] >= 2

    # 2) Draft Rule 14 must NOT match Final Rule 14 (Rights of Data Principals); Draft Rule 15 must NOT match Final Rule 15
    for m in data["modified_clauses"]:
        if "14" in (m.get("rule_number") or ""):
            assert "Rights of Data Principals" not in m["text"]
            assert "Research, archiving" not in m["text"]

    # 3) Rule 16 (72 hours -> 48 hours) MUST remain Modified with concise change_summary
    r16 = [m for m in data["modified_clauses"] if m.get("rule_number") == "Rule 16"]
    assert len(r16) == 1
    assert "72" in (r16[0].get("change_summary") or "") and "48" in (r16[0].get("change_summary") or "")

    # 4) Final Rule 14 (Rights of Data Principals) and Draft Rule 15 (Research...) must be Added / Removed respectively
    assert any("Rights of Data Principals" in a["text"] for a in data["added_clauses"])
    assert any("Research, archiving" in r["text"] for r in data["removed_clauses"])


def test_table_rows_ocr_normalization_shall_vs_may_and_accounting_invariant(
    client: TestClient,
) -> None:
    """Phase 9: Table row matching (reordered/inserted/deleted/threshold/different-subject), OCR hyphenation, shall vs may, and count invariant."""
    from backend.database.connection import SessionLocal
    from backend.database.models import Document, DocumentChunk
    from backend.services.comparison_service import (
        _canonical_legal_text,
        _compute_text_diffs,
        _extract_provisions_with_pages,
    )

    # Normalization checks: harmless formatting -> equal; substantive legal changes -> NOT equal
    assert _canonical_legal_text("shall—") == _canonical_legal_text("shall —")
    assert _canonical_legal_text("namely:—") == _canonical_legal_text("namely: —")
    assert _canonical_legal_text("e- commerce entity") == _canonical_legal_text("e-commerce entity")
    assert _canonical_legal_text("Data Fiduciary shall notify.") != _canonical_legal_text("Data Fiduciary may notify.")
    assert _canonical_legal_text("Data Fiduciary shall not disclose.") != _canonical_legal_text("Data Fiduciary shall disclose.")
    assert _canonical_legal_text("Except for research, rule applies.") != _canonical_legal_text("Rule applies.")

    headers = register_and_login(client, "tbl_user", "tbl@example.com")
    base_pdf_a = make_pdf_bytes(["Placeholder A page 1.", "Placeholder A page 2."])
    base_pdf_b = make_pdf_bytes(["Placeholder B page 1.", "Placeholder B page 2."])
    with patch("backend.services.document_service.embed_texts", side_effect=deterministic_embed_texts):
        r1 = client.post("/api/documents/upload?sync=true", headers=headers, files={"files": ("sched_a.pdf", base_pdf_a, "application/pdf")})
        r2 = client.post("/api/documents/upload?sync=true", headers=headers, files={"files": ("sched_b.pdf", base_pdf_b, "application/pdf")})
    id1, id2 = r1.json()[0]["id"], r2.json()[0]["id"]

    db = SessionLocal()
    try:
        db.query(DocumentChunk).filter(DocumentChunk.document_id.in_([id1, id2])).delete(synchronize_session=False)
        # Cross-page provision (starts on page 1, continues on page 2) + Schedule tables
        db.add(DocumentChunk(
            document_id=id1, chunk_index=0, page_number=1,
            chunk_text="3. Notice.—The Data Fiduciary shall give notice stating\n",
        ))
        db.add(DocumentChunk(
            document_id=id1, chunk_index=1, page_number=2,
            chunk_text="(a) itemised personal data and (b) withdrawal link.\n"
                       "[TABLE 1 - Page 2]\n"
                       "| Class | Purpose | Time period |\n"
                       "| --- | --- | --- |\n"
                       "| Online gaming intermediary | All purposes | 3 years |\n"
                       "| E-commerce entity | Account maintenance | 3 years |\n"
                       "| Deleted legacy entity | Legacy archive | 1 year |",
        ))
        db.add(DocumentChunk(
            document_id=id2, chunk_index=0, page_number=1,
            chunk_text="3. Notice.—The Data Fiduciary shall give notice stating\n"
                       "(a) itemised personal data and (b) withdrawal link.\n"
                       "[TABLE 1 - Page 1]\n"
                       "| Class | Purpose | Time period |\n"
                       "| --- | --- | --- |\n"
                       "| E-commerce entity | Account maintenance | 5 years |\n"
                       "| Allied healthcare professional | Treatment support | 2 years |\n"
                       "| Online gaming intermediary | All purposes | 3 years |",
        ))
        db.commit()

        d1 = db.query(Document).filter(Document.id == id1).first()
        d2 = db.query(Document).filter(Document.id == id2).first()
        p1 = _extract_provisions_with_pages(db, id1)
        p2 = _extract_provisions_with_pages(db, id2)

        # Cross-page Rule 3 must be reconstructed as 1 complete provision (Unchanged!)
        added, removed, modified, uncertain, unchanged = _compute_text_diffs(d1, d2, p1, p2)
        assert unchanged >= 2  # Rule 3 (cross-page!) + Online gaming intermediary (reordered!)
        # E-commerce entity (3 years -> 5 years) must be Modified
        assert any("E-commerce entity" in m.text and "5 years" in m.text for m in modified)
        # Allied healthcare professional must NOT match Online gaming or Deleted legacy entity
        assert any("Allied healthcare professional" in a.text for a in added)
        assert any("Deleted legacy entity" in r.text for r in removed)
        for m in modified:
            assert not ("Online gaming" in m.text and "Allied healthcare" in m.text)
    finally:
        db.close()

    with patch(
        "backend.services.comparison_service.generate_json",
        return_value={"executive_summary": "E-commerce threshold changed from 3 years to 5 years.", "ai_implications": []},
    ):
        comp_resp = client.post("/api/comparison", headers=headers, json={"document_ids": [id1, id2]})
    assert comp_resp.status_code == 201, comp_resp.text
    meta = comp_resp.json()["raw_metadata"]
    assert meta["total_compared_provisions"] == (
        meta["total_unchanged"]
        + meta["total_modified"]
        + meta["total_added"]
        + meta["total_removed"]
        + meta["total_uncertain"]
        + meta["total_unrelated"]
    )


def test_determinism_gazette_ids_rule1_rule2_rule5_and_truncated_uncertain(
    client: TestClient,
) -> None:
    """Verify deterministic repeats, Gazette ID exclusion, Rule 1/2/5 changes, truncated->Uncertain, and summary validation."""
    from backend.database.connection import SessionLocal
    from backend.database.models import Document, DocumentChunk
    from backend.services.comparison_service import _compute_text_diffs, _validate_summary_rule_references

    headers = register_and_login(client, "det_user", "det@example.com")

    draft_pdf = make_pdf_bytes(
        [
            "G.S.R. 02(E). Draft notification published on 3rd January, 2025.\n"
            "1. Short title and commencement.— (1) These rules may be called DPDP Rules, 2025.\n"
            "(2) Rules 3 to 15 shall come into force on notified date.\n"
            "2. Definitions.— Unless context otherwise requires, Act means DPDP Act, 2023.\n"
            "5. Processing by State.— State may process personal data under Second Schedule standards."
        ]
    )
    final_pdf = make_pdf_bytes(
        [
            "G.S.R. 846(E). S.O. 123(E). Final notification dated 13th November, 2025.\n"
            "1. Short title and commencement.— (1) These rules may be called DPDP Rules, 2025.\n"
            "(2) Rule 4 shall come into force one year after publication and\n"
            "Rules 3, 5 to 16 eighteen months after publication.\n"
            "2. Definitions.— (1) In these rules, 'user account' means online account and\n"
            "'techno-legal measures' means rules 20 and 22.\n"
            "5. Processing by State.— State and its instrumentalities may process personal data\n"
            "subject to Second Schedule standards and retention limits."
        ]
    )

    with patch("backend.services.document_service.embed_texts", side_effect=deterministic_embed_texts):
        r1 = client.post("/api/documents/upload?sync=true", headers=headers, files={"files": ("dpdp_d.pdf", draft_pdf, "application/pdf")})
        r2 = client.post("/api/documents/upload?sync=true", headers=headers, files={"files": ("dpdp_f.pdf", final_pdf, "application/pdf")})
    id1, id2 = r1.json()[0]["id"], r2.json()[0]["id"]

    mock_summary = {
        "executive_summary": "Rule 1 updated commencement timelines, Rule 2 added user account, Rule 5 updated State processing, and Rule 846(E) was published.",
        "ai_implications": ["Rule 99 is not in diffs."],
    }

    with patch("backend.services.comparison_service.generate_json", return_value=mock_summary):
        c1 = client.post("/api/comparison", headers=headers, json={"document_ids": [id1, id2]})
        c2 = client.post("/api/comparison", headers=headers, json={"document_ids": [id1, id2]})

    assert c1.status_code == 201 and c2.status_code == 201
    d1, d2 = c1.json(), c2.json()

    # 1) Repeated comparison produces identical counts and classifications
    assert d1["raw_metadata"] == d2["raw_metadata"]
    assert d1["modified_clauses"] == d2["modified_clauses"]

    # 2) Gazette IDs (846(E), 123(E), 02(E)) are NEVER reported as rule_number, and Rule 846(E) / Rule 99 are sanitized in summary
    all_entries = d1["modified_clauses"] + d1["added_clauses"] + d1["removed_clauses"] + d1["uncertain_clauses"]
    assert all("846" not in (e.get("rule_number") or "") and "123" not in (e.get("rule_number") or "") for e in all_entries)
    assert "Rule 846(E)" not in d1["executive_summary"]
    assert "Notification 846(E)" in d1["executive_summary"]
    assert "Rule 99" not in d1["ai_implications"][0]

    # 3) Rule 1 commencement, Rule 2 definitions, and Rule 5 changes are detected
    mod_rules = {m["rule_number"]: m for m in d1["modified_clauses"]}
    assert "Rule 1" in mod_rules and "eighteen months" in mod_rules["Rule 1"]["text"]
    assert "Rule 2" in mod_rules and "user account" in mod_rules["Rule 2"]["text"]
    assert "Rule 5" in mod_rules and "retention limits" in mod_rules["Rule 5"]["text"]

    # 4) Truncated provisions become Uncertain instead of Modified
    db = SessionLocal()
    try:
        doc_a = db.query(Document).filter(Document.id == id1).first()
        doc_b = db.query(Document).filter(Document.id == id2).first()
        p_trunc_a = [(1, "6. Security safeguards.— Data Fiduciary shall protect...", "Rule 6")]
        p_trunc_b = [(1, "6. Security safeguards.— Data Fiduciary shall implement reasonable security safeguards.", "Rule 6")]
        _add, _rem, mod_t, unc_t, _unc_cnt = _compute_text_diffs(doc_a, doc_b, p_trunc_a, p_trunc_b)
        assert mod_t == []
        assert len(unc_t) == 1
        assert "truncated" in (unc_t[0].confidence or "")
    finally:
        db.close()

    assert "Rule 1" in _validate_summary_rule_references("Rule 1 changed.", {"Rule 1"})


def test_fourth_schedule_no_cross_row_contamination_and_export_consistency(
    client: TestClient,
) -> None:
    """Verify continuation table rows never leak header/adjacent cell text and DOCX/PDF exports match UI counts."""
    import io
    from docx import Document as DocxDocument
    from backend.services.comparison_service import _extract_markdown_table_rows

    corrupted_schedule_table = (
        "[TABLE 1 - Page 37]\n"
        "| 3. | A Data Fiduciary who is an educational institution. | recommended by such allied healthcare professional for the child. |\n"
        "| --- | --- | --- |\n"
        "| 3. | For the creation of a user account for communicating by email. | Processing is restricted to creating such email account. |\n"
        "| 4. | For the determination of real-time location of a child. | Processing is restricted to tracking real-time location. |"
    )
    rows = _extract_markdown_table_rows(corrupted_schedule_table, pno=37, schedule_ctx="FOURTH SCHEDULE")
    assert len(rows) == 3
    email_row = [r for r in rows if "email" in r[1]][0]
    location_row = [r for r in rows if "real-time location" in r[1]][0]
    assert "allied healthcare" not in email_row[1]
    assert "allied healthcare" not in location_row[1]

    # Verify DOCX and PDF exports include Summary Counts & rule_number consistent with API response
    headers = register_and_login(client, "exp_user", "exp@example.com")
    p1 = make_pdf_bytes(["1. Short title.— Original rule text."])
    p2 = make_pdf_bytes(["1. Short title.— Updated rule text."])
    with patch("backend.services.document_service.embed_texts", side_effect=deterministic_embed_texts):
        r1 = client.post("/api/documents/upload?sync=true", headers=headers, files={"files": ("exp_a.pdf", p1, "application/pdf")})
        r2 = client.post("/api/documents/upload?sync=true", headers=headers, files={"files": ("exp_b.pdf", p2, "application/pdf")})
    with patch(
        "backend.services.comparison_service.generate_json",
        return_value={"executive_summary": "Rule 1 updated.", "ai_implications": []},
    ):
        comp = client.post("/api/comparison", headers=headers, json={"document_ids": [r1.json()[0]["id"], r2.json()[0]["id"]]})
    assert comp.status_code == 201
    comp_id = comp.json()["id"]

    docx_resp = client.get(f"/api/comparison/{comp_id}/export?format=docx", headers=headers)
    assert docx_resp.status_code == 200
    doc = DocxDocument(io.BytesIO(docx_resp.content))
    full_docx_text = "\n".join(p.text for p in doc.paragraphs)
    assert "Summary Counts" in full_docx_text
    assert "Total Compared Provisions: 1" in full_docx_text
    assert "Rule 1" in full_docx_text

    pdf_resp = client.get(f"/api/comparison/{comp_id}/export?format=pdf", headers=headers)
    assert pdf_resp.status_code == 200
    assert pdf_resp.content[:4] == b"%PDF"
