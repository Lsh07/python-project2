"""Matplotlib visualizations for the Iris classifier project."""

import numpy as np
import matplotlib as mpl

# Figures are printed about half their natural width in the report, so the
# default 10 pt labels would come out too small to read on paper.
mpl.rcParams.update({
    "font.size": 15,
    "axes.titlesize": 15,
    "axes.labelsize": 14,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "legend.fontsize": 11,
    "legend.title_fontsize": 11,
})


def plot_regions(ax, xx, yy, region, X, y):
    """Show predicted regions and the observed three Iris species."""
    ax.contourf(xx, yy, region, levels=[-0.5, 0.5, 1.5, 2.5],
                cmap="viridis", alpha=0.28, antialiased=True)
    points = ax.scatter(X[:, 0], X[:, 1], c=y, cmap="viridis", vmin=0,
                        vmax=2, edgecolors="black", linewidths=0.45, s=30)
    ax.set(xlabel="Petal length (cm)", ylabel="Petal width (cm)",
           xlim=(xx.min(), xx.max()), ylim=(yy.min(), yy.max()))
    ax.grid(alpha=0.18)
    handles, _ = points.legend_elements()
    ax.legend(handles, ["setosa", "versicolor", "virginica"],
              title="Observed species", loc="upper left", fontsize=8)


def plot_probabilities(axes, xx, yy, probabilities, class_names):
    """Draw one consistently scaled class probability map per species."""
    for i, ax in enumerate(axes):
        image = ax.pcolormesh(xx, yy, probabilities[:, :, i], shading="auto",
                              cmap="viridis", vmin=0, vmax=1)
        ax.set_title(class_names[i].capitalize())
        ax.set(xlabel="Petal length (cm)", ylabel="Petal width (cm)")
        ax.set_xlim(xx.min(), xx.max())
        ax.set_ylim(yy.min(), yy.max())
        ax.grid(alpha=0.15)
        ax.figure.colorbar(image, ax=ax, label="Predicted probability", ticks=np.linspace(0, 1, 6))


def _binary_colors(y):
    return np.where(np.asarray(y) == 2, "#d95f02", "#1b9e77")


def _label_3d(ax):
    ax.set_xlabel("Sepal width (cm)", labelpad=8)
    ax.set_ylabel("Petal length (cm)", labelpad=8)
    ax.set_zlabel("Petal width (cm)", labelpad=8)


def plot_boundary_3d(ax, model, X, y):
    """Show observed binary samples and the linear P(virginica)=0.5 plane."""
    X = np.asarray(X)
    ax.scatter(X[:, 0], X[:, 1], X[:, 2], c=_binary_colors(y), s=28,
               edgecolors="black", linewidths=0.35, alpha=0.85)
    coef = np.asarray(model.coef_[0])
    intercept = float(model.intercept_[0])
    x = np.linspace(X[:, 0].min(), X[:, 0].max(), 24)
    yv = np.linspace(X[:, 1].min(), X[:, 1].max(), 24)
    xx, yy = np.meshgrid(x, yv)
    if abs(coef[2]) > 1e-10:
        zz = -(intercept + coef[0] * xx + coef[1] * yy) / coef[2]
        ax.plot_surface(xx, yy, zz, color="#7570b3", alpha=0.32,
                        linewidth=0, antialiased=True)
        # The plane leaves the petal-width range of the data by a wide margin
        # (-0.4 to 3.6 cm). Letting it set the z axis would squash the flowers
        # into a thin band, so fix the axis to the observed range instead and
        # let the axes box clip the surface.
        ax.set_zlim(X[:, 2].min() - 0.15, X[:, 2].max() + 0.15)
    else:
        # A near-vertical plane is parameterized using the strongest feature axis.
        ax.text2D(0.03, 0.96, "Boundary is nearly vertical in this view",
                  transform=ax.transAxes, fontsize=8)
    ax.set_title("Logistic boundary: P(virginica) = 0.5")
    _label_3d(ax)
    ax.scatter([], [], [], color="#1b9e77", label="versicolor (class 1)")
    ax.scatter([], [], [], color="#d95f02", label="virginica (class 2)")
    ax.legend(loc="upper left", fontsize=8)


def plot_probability_3d(ax, model, X, y):
    """Color a regular 3D probe grid by P(virginica), with fixed 0–1 scale."""
    X = np.asarray(X)
    ranges = [np.linspace(X[:, i].min(), X[:, i].max(), 13) for i in range(3)]
    grid = np.stack(np.meshgrid(*ranges, indexing="ij"), axis=-1).reshape(-1, 3)
    probability = model.predict_proba(grid)[:, list(model.classes_).index(2)]
    sc = ax.scatter(grid[:, 0], grid[:, 1], grid[:, 2], c=probability,
                    cmap="coolwarm", vmin=0, vmax=1, s=16, alpha=0.36,
                    depthshade=False)
    ax.scatter(X[:, 0], X[:, 1], X[:, 2], c=_binary_colors(y), s=17,
               edgecolors="black", linewidths=0.25, alpha=0.8)
    ax.set_title("Model probability across feature space")
    _label_3d(ax)
    ax.figure.colorbar(sc, ax=ax, shrink=0.68, pad=0.12,
                       label="P(virginica)", ticks=np.linspace(0, 1, 6))


def draw_frame(ax, state, grid, shape, X, y):
    """Optional saved-state hook; the extension script plots accuracy history."""
    raise NotImplementedError("The accuracy-history extension does not use draw_frame")
