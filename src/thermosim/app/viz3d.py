"""Plotly helpers for rotatable, zoomable 3-D views (drag to rotate, scroll to zoom)."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go


def box_edges(box) -> go.Scatter3d:
    """Wireframe of the box [0, Lx] x [0, Ly] x [0, Lz]."""
    lx, ly, lz = box
    corners = np.array([[x, y, z] for x in (0, lx) for y in (0, ly) for z in (0, lz)])
    xs, ys, zs = [], [], []
    for i in range(8):
        for j in range(i + 1, 8):
            if np.count_nonzero(corners[i] != corners[j]) == 1:
                for a, b in ((xs, 0), (ys, 1), (zs, 2)):
                    a += [corners[i, b], corners[j, b], None]
    return go.Scatter3d(x=xs, y=ys, z=zs, mode="lines", line=dict(color="#5c6670", width=2), hoverinfo="skip", showlegend=False)


def partition_plane(box, x0: float, opacity: float = 0.12) -> go.Mesh3d:
    """The (removed) partition at x = x0, drawn as a translucent plane."""
    _, ly, lz = box
    return go.Mesh3d(x=[x0] * 4, y=[0, ly, ly, 0], z=[0, 0, lz, lz], i=[0, 0], j=[1, 2], k=[2, 3], color="#888", opacity=opacity, hoverinfo="skip", showlegend=False)


def scene(box, aspect: str = "data") -> dict:
    return dict(
        xaxis=dict(range=[0, box[0]], title="x", backgroundcolor="#f7f8fa"),
        yaxis=dict(range=[0, box[1]], title="y", backgroundcolor="#f7f8fa"),
        zaxis=dict(range=[0, box[2]], title="z", backgroundcolor="#f7f8fa"),
        aspectmode=aspect,
        camera=dict(eye=dict(x=1.5, y=-1.6, z=0.9)),
    )


def particle_trace(x: np.ndarray, color, size: float = 3.0, name: str = "particles", colorscale=None, cmin=None, cmax=None) -> go.Scatter3d:
    marker = dict(size=size, color=color, opacity=0.9, line=dict(width=0))
    if colorscale is not None:
        marker.update(colorscale=colorscale, cmin=cmin, cmax=cmax)
    return go.Scatter3d(x=x[:, 0], y=x[:, 1], z=x[:, 2], mode="markers", marker=marker, name=name, hoverinfo="skip")


def animated_particles(frames: list[np.ndarray], times: list[float], box, colour_fn, size: float = 3.0, extra=None, height: int = 520, title: str = "") -> go.Figure:
    """A Scatter3d animation with play/pause buttons and a time slider.

    ``colour_fn(x)`` returns per-particle colours for one frame.
    """
    extra = list(extra or [])
    fig = go.Figure(data=[particle_trace(frames[0], colour_fn(frames[0]), size), box_edges(box), *extra])
    fig.frames = [
        go.Frame(data=[particle_trace(f, colour_fn(f), size)], traces=[0], name=f"{t:.2f}") for f, t in zip(frames, times, strict=False)
    ]
    steps = [dict(method="animate", label=f"{t:.1f}", args=[[f"{t:.2f}"], dict(mode="immediate", frame=dict(duration=0, redraw=True), transition=dict(duration=0))]) for t in times]
    fig.update_layout(
        height=height,
        margin=dict(l=0, r=0, t=40, b=0),
        title=title,
        scene=scene(box),
        showlegend=False,
        updatemenus=[
            dict(
                type="buttons",
                x=0.02,
                y=0.02,
                xanchor="left",
                yanchor="bottom",
                direction="left",
                showactive=False,
                bgcolor="#2a6fdb",
                bordercolor="#2a6fdb",
                font=dict(color="#ffffff"),
                buttons=[
                    dict(label="▶ Play", method="animate", args=[None, dict(frame=dict(duration=120, redraw=True), fromcurrent=True, transition=dict(duration=0))]),
                    dict(label="❚❚ Pause", method="animate", args=[[None], dict(frame=dict(duration=0, redraw=False), mode="immediate")]),
                ],
            )
        ],
        sliders=[dict(active=0, steps=steps, x=0.2, len=0.78, y=0.0, bgcolor="#9aa4b2", activebgcolor="#2a6fdb", currentvalue=dict(prefix="t = "))],
    )
    return fig


def isosurface(values: np.ndarray, lengths, vmin: float, vmax: float, surfaces: int = 5, title: str = "") -> go.Figure:
    """Nested translucent isosurfaces of a scalar field on a node grid."""
    n = values.shape
    axes = [np.linspace(0, length, k) for k, length in zip(n, lengths, strict=True)]
    gx, gy, gz = np.meshgrid(*axes, indexing="ij")
    fig = go.Figure(
        go.Isosurface(
            x=gx.ravel(), y=gy.ravel(), z=gz.ravel(), value=values.ravel(),
            isomin=vmin + 0.08 * (vmax - vmin), isomax=vmax, surface_count=surfaces, opacity=0.35,
            colorscale="Inferno", cmin=vmin, cmax=vmax, caps=dict(x_show=False, y_show=False, z_show=False),
            colorbar=dict(title="T (K)", len=0.7),
        )
    )
    fig.add_trace(box_edges(lengths))
    fig.update_layout(height=480, margin=dict(l=0, r=0, t=40, b=0), title=title, scene=scene(lengths, "cube"))
    return fig


def spins_3d(lattice: np.ndarray, title: str = "") -> go.Figure:
    """Minority spins of a cubic Ising lattice as cubes, so domains stand out."""
    minority = -1 if lattice.sum() >= 0 else 1
    idx = np.argwhere(lattice == minority) + 0.5
    lsize = lattice.shape[0]
    size = max(2.0, 90.0 / lsize)
    fig = go.Figure(
        go.Scatter3d(
            x=idx[:, 0], y=idx[:, 1], z=idx[:, 2], mode="markers",
            marker=dict(symbol="square", size=size, color=idx[:, 2], colorscale="Viridis", opacity=0.55, line=dict(width=0)),
            hoverinfo="skip",
        )
    )
    fig.add_trace(box_edges((lsize, lsize, lsize)))
    fig.update_layout(height=460, margin=dict(l=0, r=0, t=40, b=0), title=title, scene=scene((lsize, lsize, lsize), "cube"), showlegend=False)
    return fig
