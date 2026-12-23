import pytest
from fastapi.testclient import TestClient
from fastapi import HTTPException

from thermal_audit_client.app import app, normalize_server_url, report_form_data
from thermal_audit_client.pairing import pair_by_name


def test_pair_by_filename_ignores_extension_and_case():
    pairs = pair_by_name(["Roof_A.JPG", "roof_b.png"], ["roof_b.tif", "roof_a.TIFF"])

    assert pairs == [("Roof_A.JPG", "roof_a.TIFF"), ("roof_b.png", "roof_b.tif")]


@pytest.mark.parametrize(
    ("rgb", "ir"),
    [(["a.jpg"], ["b.tif"]), (["a.jpg", "a.png"], ["a.tif"]), (["a.jpg"], ["a.tif", "b.tif"])],
)
def test_pairing_rejects_unmatched_or_duplicate_names(rgb, ir):
    with pytest.raises(ValueError):
        pair_by_name(rgb, ir)


def test_pairing_rejects_empty_inputs():
    with pytest.raises(ValueError):
        pair_by_name([], [])


@pytest.mark.parametrize("value", ["", "localhost:8000", "ftp://host", "https://user:pass@host"])
def test_server_url_rejects_invalid_values(value):
    with pytest.raises(HTTPException):
        normalize_server_url(value)


def test_report_form_data_is_mapping_and_preserves_repeated_sample_ids():
    data = report_form_data("model.pt", [("Roof.JPG", "Roof.tif"), ("Wall.JPG", "Wall.tif")])

    assert data == {"weight_id": "model.pt", "sample_ids": ["Roof", "Wall"]}


def test_client_serves_page_and_rejects_unmatched_pairs_without_forwarding():
    with TestClient(app) as client:
        assert client.get("/").status_code == 200
        response = client.post(
            "/api/report",
            data={"server_url": "https://example.org", "weight_id": "model.pt"},
            files=[("rgb_files", ("roof.jpg", b"rgb", "image/jpeg")),
                   ("ir_files", ("other.tif", b"ir", "image/tiff"))],
        )

    assert response.status_code == 400
    assert "пари" in response.json()["detail"]
