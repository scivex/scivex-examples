"""Visualization — Line, Scatter, and Bar Charts with pyscivex."""
import math
import pyscivex as sv


def main():
    print("=== Visualization with pyscivex ===\n")

    output_path = "/tmp/scivex_example_plot.svg"

    # --- Line Plot: sin(x) and cos(x) ---
    print("--- Line Plot: sin(x) and cos(x) ---")
    n_points = 100
    xs = [i * 2 * math.pi / n_points for i in range(n_points)]
    sin_ys = [math.sin(x) for x in xs]
    cos_ys = [math.cos(x) for x in xs]

    fig1 = sv.Figure()
    fig1.title("Trigonometric Functions")
    fig1.x_label("x")
    fig1.y_label("y")
    fig1.line_plot(xs, sin_ys)
    svg1 = fig1.to_svg()
    print(f"Sin/Cos plot SVG: {len(svg1)} chars")

    # --- Scatter Plot ---
    print("--- Scatter Plot ---")
    rng = sv.random.Rng(42)
    scatter_x = rng.uniform([30]).tolist()
    scatter_y = rng.uniform([30]).tolist()

    fig2 = sv.Figure()
    fig2.title("Random Scatter")
    fig2.scatter_plot(scatter_x, scatter_y)
    svg2 = fig2.to_svg()
    print(f"Scatter plot SVG: {len(svg2)} chars")

    # --- Bar Chart ---
    print("--- Bar Chart: Language Scores ---")
    languages = ["Rust", "Python", "C++", "Java", "Go"]
    scores = [9.2, 8.8, 7.5, 6.9, 7.8]

    fig3 = sv.Figure()
    fig3.title("Language Scores")
    fig3.bar_plot(languages, scores)
    svg3 = fig3.to_svg()
    print(f"Bar chart SVG: {len(svg3)} chars")

    # --- Histogram ---
    print("--- Histogram ---")
    hist_data = rng.uniform([200]).tolist()
    fig4 = sv.Figure()
    fig4.title("Uniform Distribution Histogram")
    fig4.histogram(hist_data, 20)
    svg4 = fig4.to_svg()
    print(f"Histogram SVG: {len(svg4)} chars")

    # --- Save one plot ---
    print(f"\n--- Saving to {output_path} ---")
    fig1.save_svg(output_path)
    print(f"Figure saved to: {output_path}")
    print("Done.")


if __name__ == "__main__":
    main()
