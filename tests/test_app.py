"""Streamlit AppTest: the dashboard renders, every tab runs the solvers, and widgets react."""

from pathlib import Path

import pytest

st_testing = pytest.importorskip("streamlit.testing.v1")
AppTest = st_testing.AppTest

APP = str(Path(__file__).resolve().parents[1] / "src" / "thermosim" / "app" / "main.py")


SECTIONS = ["Ideal gas & entropy", "Molecular dynamics", "Heat equation", "Ising model", "Brownian & Gillespie", "Irreversibility", "Benchmarks"]


def open_section(name):
    at = AppTest.from_file(APP, default_timeout=180)
    at.run()
    if name != SECTIONS[0]:
        at.sidebar.radio(key="page").set_value(name).run()
    assert not at.exception
    return at


@pytest.fixture(scope="module")
def app():
    return open_section(SECTIONS[0])


@pytest.mark.parametrize("name", SECTIONS)
def test_every_section_renders_without_exceptions(name):
    at = open_section(name)
    assert at.title[0].value == "thermosim"


def test_gas_metrics_show_thermodynamic_entropy(app):
    labels = [m.label for m in app.metric]
    assert "ΔS thermodynamic / k_B" in labels
    val = next(m.value for m in app.metric if m.label == "ΔS thermodynamic / k_B")
    assert float(val) == pytest.approx(500 * 0.6931, rel=1e-3)


def test_heat_error_metric_small():
    app = open_section("Heat equation")
    val = next(m.value for m in app.metric if m.label == "relative L2 error of T − 300 K")
    assert float(val) < 0.01


def test_heat_unstable_warning_appears():
    at = open_section("Heat equation")
    at.slider(key="heat_r").set_value(0.55).run()
    assert not at.exception
    assert any("unstable" in w.value for w in at.warning)


@pytest.mark.parametrize(
    "name,trace,radio",
    [
        ("Ideal gas & entropy", '"scatter3d"', "gas_dim"),
        ("Molecular dynamics", '"scatter3d"', "md_dim"),
        ("Heat equation", '"isosurface"', None),
        ("Ising model", '"scatter3d"', "ising_dim"),
        ("Brownian & Gillespie", '"scatter3d"', None),
    ],
)
def test_default_views_are_3d(name, trace, radio):
    at = open_section(name)
    specs = " ".join(c.proto.spec for c in at.get("plotly_chart"))
    assert trace in specs
    if radio:
        assert next(r.value for r in at.radio if r.key == radio) == "3-D"


def test_ising_3d_low_temperature_is_ordered():
    at = open_section("Ising model")
    at.slider(key="ising_T").set_value(3.5).run()
    assert not at.exception
    m = next(x.value for x in at.metric if x.label == "⟨|m|⟩")
    assert float(m.split("±")[0]) > 0.85  # 3-D Ising at T = 0.78 T_c: |m| ~ 0.88


def test_ising_2d_option_shows_onsager():
    at = open_section("Ising model")
    at.radio(key="ising_dim").set_value("2-D").run()
    at.slider(key="ising_T").set_value(1.5).run()
    assert not at.exception
    m = next(x.value for x in at.metric if x.label == "⟨|m|⟩")
    assert float(m.split("±")[0]) > 0.95
    assert any(x.label == "Onsager e" for x in at.metric)


def test_gas_2d_option_runs():
    at = open_section("Ideal gas & entropy")
    at.radio(key="gas_dim").set_value("2-D").run()
    assert not at.exception
    assert any(s.key == "gas_snap" for s in at.select_slider)


def test_md_thermostat_toggle():
    at = open_section("Molecular dynamics")
    at.toggle(key="md_nh").set_value(True).run()
    assert not at.exception
    labels = [m.label for m in at.metric]
    assert "max |ΔH'|/|H'|" in labels


def test_reversal_button_runs():
    at = open_section("Irreversibility")
    at.select_slider(key="rev_n").set_value(32)
    at.slider(key="rev_frac").set_value(0.1)
    at.button(key="rev_run").click().run()
    assert not at.exception
    vals = {m.label: float(m.value) for m in at.metric if "return error" in m.label}
    assert vals["ideal return error / spacing"] < 1e-8
