import marimo

app = marimo.App()


@app.cell
def _():
    import matplotlib.pyplot as plt
    import numpy as np

    import terrain_localization

    return np, plt, terrain_localization


@app.cell
def _(terrain_localization):
    terrain_localization.__name__
    return


@app.cell
def _(np, plt):
    x = np.linspace(0, 2 * np.pi, 100)
    fig, ax = plt.subplots()
    ax.plot(x, np.sin(x))
    ax.set_title("hello")
    fig
    return


if __name__ == "__main__":
    app.run()
