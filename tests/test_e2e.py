"""Browser tests of the dashboard (Playwright). Run with:

    pytest -m e2e                              # bundled Chromium
    pytest -m e2e --browser-channel chrome     # installed Google Chrome
"""

import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

pytestmark = pytest.mark.e2e
APP = Path(__file__).resolve().parents[1] / "src" / "thermosim" / "app" / "main.py"


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="module")
def server():
    port = _free_port()
    proc = subprocess.Popen(
        [sys.executable, "-m", "streamlit", "run", str(APP), "--server.port", str(port), "--server.headless", "true"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    url = f"http://127.0.0.1:{port}"
    for _ in range(120):
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=1):
                break
        except OSError:
            time.sleep(0.5)
    yield url
    proc.terminate()
    proc.wait(timeout=20)


def _open(page, url, section=None):
    page.goto(url)
    page.get_by_text("wall pressure").wait_for(timeout=120_000)
    if section:
        page.get_by_test_id("stSidebar").get_by_text(section, exact=True).click()


def test_gas_3d_view_renders_and_plays(page, server):
    _open(page, server)
    gl = page.locator(".js-plotly-plot .gl-container canvas").first
    gl.wait_for(timeout=60_000)
    assert gl.bounding_box()["width"] > 200
    label = page.locator(".slider-label").first
    assert label.text_content().strip() == "t = 0.0"
    page.locator(".updatemenu-button", has_text="Play").first.click()
    page.wait_for_timeout(2500)
    assert label.text_content().strip() != "t = 0.0"  # the animation advanced


def test_md_section_shows_3d_atoms_and_energy_metric(page, server):
    _open(page, server, "Molecular dynamics")
    page.get_by_text("neighbour rebuilds").wait_for(timeout=120_000)
    page.locator(".js-plotly-plot .gl-container canvas").first.wait_for(timeout=60_000)
    assert page.get_by_text("atoms in a periodic").count() >= 1


def test_heat_section_has_isosurface_and_small_error(page, server):
    _open(page, server, "Heat equation")
    page.get_by_text("Isosurfaces at t").wait_for(timeout=120_000)
    metric = page.get_by_test_id("stMetric").filter(has_text="relative L2 error").first
    value = float(metric.get_by_test_id("stMetricValue").inner_text())
    assert value < 0.01


def test_ising_section_switches_between_3d_and_2d(page, server):
    _open(page, server, "Ising model")
    page.get_by_text("minority spins shown as cubes").wait_for(timeout=120_000)
    page.get_by_text("2-D", exact=True).first.click()
    page.get_by_text("Onsager e").wait_for(timeout=120_000)


def test_reversal_button(page, server):
    _open(page, server, "Irreversibility")
    page.get_by_role("button", name="Run reversal").click()
    page.get_by_text("ideal return error / spacing").wait_for(timeout=120_000)
